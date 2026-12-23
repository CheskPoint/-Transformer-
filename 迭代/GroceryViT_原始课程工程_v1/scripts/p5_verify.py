"""Independent reconstruction from logits and locked settings, including denominators."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import log_loss
from scripts.p5_lock import LOCK, ROOT, AUDIT, read, digest, validation


def distribution(z, t):
    x = np.exp((z-z.max(axis=1,keepdims=True))/t)
    return x/x.sum(axis=1,keepdims=True)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-12,equal_nan=True)


def main():
    assert __debug__
    log = Path('records/p5/infer.log').read_text(encoding='utf8')
    commit,sha = log.splitlines()[0].split()[1:]
    assert sha==digest(LOCK)
    subprocess.run(['git','diff','--exit-code',commit,'--','configs','src','scripts/p5_infer.py',
                    'scripts/p5_lock.py','results/p5/search.csv'],check=True)
    lock = read(LOCK)
    parent = np.array(read(AUDIT/'labels.json')['fine_to_coarse'])
    assert parent.tolist()==lock['parent'] and lock['search_sha256']==digest(ROOT/'search.csv')
    manifest = pd.read_csv(AUDIT/'manifest.csv')
    keys = ['split','model','seed']
    def table(name,extra):
        return pd.read_csv(ROOT/(name+'.csv')).set_index(keys+extra).sort_index()
    stats = table('classification',['stage','level'])
    cal = table('calibration',['stage','level'])
    routes = table('strategies',['strategy'])
    grid = pd.read_csv(ROOT/'search.csv')
    assert len(grid)==4665 and grid.selected.sum()==75
    assert len(stats)==len(cal)==120 and len(routes)==150
    for run in lock['runs']:
        m,s = run['model'],run['seed']
        tag = f'{m}_{s}'
        assert digest(ROOT/f'test/{tag}.npy') in log
        for split,n in [('val',296),('test',2485)]:
            key = (split,m,s)
            folder = ROOT/split
            frame = pd.read_csv(folder/(tag+'.csv'))
            ref = manifest[manifest.split==split].reset_index(drop=True)
            assert len(frame)==n and frame.sample_id.equals(ref.sample_id) and frame.sample_id.is_unique
            assert frame.path.equals(ref.relative_path)
            close(frame[['true_f','true_c']],ref[['fine_idx','coarse_idx']])
            z = (np.load(folder/(tag+'.npy')).astype(float) if split=='test'
                 else validation(Path(run['directory']))[1])
            with np.load(folder/(tag+'.npz')) as probs:
                for stage,(tf,tc) in [('raw',(1,1)),('scaled',run['temperature'])]:
                    fine = distribution(z[:,:81],tf)
                    coarse = (distribution(z[:,81:],tc) if m in ('M3','M4') else
                              np.stack([fine[:,parent==k].sum(1) for k in range(43)],axis=1))
                    for level,p in [('fine',fine),('coarse',coarse)]:
                        short = level[0]
                        y = frame['true_'+short].to_numpy()
                        pred,conf = p.argmax(1),p.max(1)
                        close(p,probs[stage+'_'+level])
                        close(p.sum(1),1)
                        close(pred,frame[stage+'_'+short])
                        close(conf,frame[stage+'_p'+short])
                        size = p.shape[1]
                        cm = np.zeros((size,size),int)
                        np.add.at(cm,(y,pred),1)
                        close(cm,np.loadtxt(folder/f'{tag}_{stage}_{level}.csv',delimiter=','))
                        support,counts = cm.sum(1),cm.sum(0)
                        active = support>0
                        pr = cm.diagonal()/counts.clip(1)
                        rec = cm.diagonal()/support.clip(1)
                        f1 = 2*cm.diagonal()/(support+counts).clip(1)
                        loc = key+(stage,level)
                        close(stats.loc[loc].to_numpy(),[cm.trace()/n,pr[active].mean(),rec[active].mean(),
                                                        f1[active].mean(),f1@support/n])
                        bins = np.digitize(conf,np.arange(1,15)/15)
                        ece = np.abs(np.bincount(bins,weights=(pred==y)-conf)).sum()/n
                        brier = (1+(p*p).sum(1)-2*p[np.arange(n),y]).mean()
                        close(cal.loc[loc].to_numpy(),[log_loss(y,p,labels=np.arange(size)),ece,brier])
                    f,c = fine.argmax(1),coarse.argmax(1)
                    same = parent[f]==c
                    close(same,frame[stage+'_consistent'])
                    for strategy,ch in run['choices'].items():
                        if (strategy=='S4')!=(stage=='scaled'):
                            continue
                        accept = coarse.max(1)>=(ch['tc'] or 0)
                        specific = accept & (fine.max(1)>=(ch['tf'] or 0))
                        if strategy in ['S3','S4']:
                            specific &= same
                        if strategy=='S1':
                            accept = specific
                        fallback = accept & ~specific
                        close(frame[strategy+'_fine'],np.where(specific,f,-1))
                        close(frame[strategy+'_coarse'],np.where(specific,parent[f],np.where(fallback,c,-1)))
                        assert (frame[strategy+'_type']==np.where(specific,'fine',np.where(fallback,'coarse','reject'))).all()
                        a,b = specific.sum(),fallback.sum()
                        u,v = (specific & (f==frame.true_f)).sum(),(fallback & (c==frame.true_c)).sum()
                        err = a+b-u-v
                        row = routes.loc[key+(strategy,)]
                        close(row.to_numpy(),[a,b,n-a-b,u,v,a/n,b/n,1-(a+b)/n,(a+b)/n,
                              u/a if a else np.nan,v/b if b else np.nan,err/n,
                              err/(a+b) if a+b else np.nan,same.mean(),(u+v)/n])
                        close(row.fine_rate+row.coarse_rate+row.reject_rate,1)
                        if split=='val':
                            match = grid[(grid.model==m)&(grid.seed==s)&(grid.strategy==strategy)&grid.selected]
                            close(match[row.index].values[0],row.to_numpy())
        print(tag,'OK')
    sources = pd.read_csv(ROOT/'figures/sources.csv')
    assert len(sources)==18
    for row in sources.itertuples():
        assert list(ROOT.glob(row.source))
        with Image.open(ROOT/'figures'/row.figure) as im:
            im.verify()
    cases = pd.read_csv(ROOT/'cases/index.csv')
    truth = manifest.set_index('sample_id')
    for r in cases.itertuples():
        assert digest(ROOT/'cases'/r.image)==truth.loc[r.sample_id,'sha256']
    print('Verified 4440 validation + 37275 test rows, 120 matrices, 150 route groups,',
          len(sources),'plots,',len(cases),'case records')


if __name__=='__main__':
    main()
