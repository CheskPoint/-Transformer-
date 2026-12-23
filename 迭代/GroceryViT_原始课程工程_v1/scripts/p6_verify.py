"""Verify P6 against source logits without using the decision or metrics implementation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from scripts.p6_metrics import NAMES,REF,Y,PARENT,KINDS,RUNS,records,tag,read_chunks
from scripts.p6_check import OUT,TEST,CFG,digest,check,read


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-11,equal_nan=True)


def prob(x,t):
    p = np.exp((x-x.max(axis=1,keepdims=True))/t)
    return p/p.sum(axis=1,keepdims=True)


def table(name,extra):
    df = pd.read_csv(OUT/(name+'.csv'))
    result = df.set_index(['model','seed','condition']+extra).sort_index()
    assert result.index.is_unique
    return result


def verify_predictions():
    logs = ''.join((Path('records/p6')/(name+'.log')).read_text(encoding='utf8') for name in ['stop','formal'])
    chunks = list((OUT/'chunks').glob('*/*.npz'))
    assert len(chunks)==120
    signature = ''.join(digest(Path(p)) for p in [CFG,'src/p6_images.py','scripts/p6_run.py'])
    for chunk in chunks:
        assert digest(chunk) in logs
        with np.load(chunk) as data:
            assert data['signature'].item()==signature
    pairs = table('confusions',['level','truth','prediction'])
    cl = table('classification',['level'])
    classes = table('classes',['level','idx'])
    routes = table('strategies',['strategy'])
    changes = table('changes',['level'])
    transitions = table('transitions',[])
    assert len(cl)==210 and len(routes)==525 and len(classes)==13020
    assert len(REF)==2485 and np.array_equal(PARENT[Y[:,0]],Y[:,1])
    for kind in KINDS:
        if kind!='Clean':
            all_z = read_chunks(kind)
        for run in RUNS:
            key = (run['model'],run['seed'],kind)
            path = records(kind,tag(run))
            frame = pd.read_csv(path)
            clean = pd.read_csv(records('Clean',tag(run)))
            assert frame.sample_id.equals(REF.sample_id) and frame.path.equals(REF.relative_path)
            close(frame[['true_f','true_c']],Y)
            z = (np.load(path.with_suffix('.npy')) if kind=='Clean' else all_z[tag(run)]).astype(float)
            assert np.isfinite(z).all() and z.shape==(2485,124 if key[0] in ['M3','M4'] else 81)
            with np.load(path.with_suffix('.npz')) as saved:
                for stage,(tf,tc) in [('raw',(1,1)),('scaled',run['temperature'])]:
                    p = prob(z[:,:81],tf)
                    q = (prob(z[:,81:],tc) if z.shape[1]>81 else
                         np.stack([p[:,PARENT==i].sum(1) for i in range(43)],axis=1))
                    f,c = p.argmax(1),q.argmax(1)
                    pf,pc = p.max(1),q.max(1)
                    same = PARENT[f]==c
                    for col,x in zip(['f','c','pf','pc','consistent'],[f,c,pf,pc,same]):
                        close(frame[stage+'_'+col],x)
                    for j,(level,probs,pred) in enumerate([('fine',p,f),('coarse',q,c)]):
                        close(saved[stage+'_'+level],probs)
                        close(probs.sum(1),1)
                        if stage!='raw':
                            continue
                        y = Y[:,j]
                        k = probs.shape[1]
                        cm = np.bincount(k*y+pred,minlength=k*k).reshape(k,k)
                        expected = {(NAMES[level][a],NAMES[level][b]):int(cm[a,b])
                                    for a,b in zip(*np.nonzero(cm)) if a!=b}
                        assert expected==pairs.loc[key+(level,)]['n'].to_dict()
                        n,cnt = cm.sum(1),cm.sum(0)
                        assert n.min()>0 and cm.sum()==2485
                        pr,rec = cm.diagonal()/cnt.clip(1),cm.diagonal()/n
                        f1 = 2*cm.diagonal()/(n+cnt)
                        row = key+(level,)
                        close(classes.loc[row][['precision','recall','f1','support']],np.column_stack((pr,rec,f1,n)))
                        close(cl.loc[row][['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']],
                              [cm.trace()/2485,pr.mean(),rec.mean(),f1.mean(),f1@n/2485])
                        base = clean['raw_'+level[0]].to_numpy()==y
                        hit = pred==y
                        close(changes.loc[row],[(base&~hit).sum(),(~base&hit).sum(),(base&hit).sum(),(~base&~hit).sum()])
                    for s,cut in run['choices'].items():
                        if (s=='S4')!=(stage=='scaled'):
                            continue
                        fine = pf>=(cut['tf'] or 0.)
                        if s in ('S0','S1'):
                            coarse = np.zeros(len(fine),bool)
                        else:
                            fine &= pc>=cut['tc']
                            if s in ('S3','S4'):
                                fine &= same
                            coarse = ~fine & (pc>=cut['tc'])
                        reject = ~(fine|coarse)
                        assert (frame[s+'_type']==np.select([fine,coarse],['fine','coarse'],'reject')).all()
                        close(frame[s+'_fine'],np.where(fine,f,-1))
                        close(frame[s+'_coarse'],np.select([fine,coarse],[PARENT[f],c],-1))
                        good_f,good_c = fine&(f==Y[:,0]),coarse&(c==Y[:,1])
                        a,b,r,u,v = [x.sum() for x in (fine,coarse,reject,good_f,good_c)]
                        errors = a+b-u-v
                        assert a+b+r==2485
                        row = routes.loc[key+(s,)]
                        close(row,[a,b,r,u,v,a/2485,b/2485,r/2485,(a+b)/2485,u/a if a else np.nan,
                                   v/b if b else np.nan,errors/2485,errors/(a+b) if a+b else np.nan,
                                   same.mean(),(u+v)/2485])
                        close(row.fine_rate+row.coarse_rate+row.reject_rate,1)
                        if s=='S4':
                            lost = (clean.raw_f.to_numpy()==Y[:,0])&(f!=Y[:,0])
                            avoid = good_c&(f!=Y[:,0])
                            close(transitions.loc[key],[avoid.sum(),(lost&avoid).sum(),(lost&reject).sum(),
                                  (lost&~reject&~good_c).sum(),lost.sum(),((pf>=.95)&(f!=Y[:,0])).sum(),(~same).sum()])
        print(kind,'15 x 2485 logits, probabilities, predictions, classes, transitions and S0-S4 OK')


def verify_tables():
    for name in ['classification','classes','strategies','changes','transitions','classification_paired','strategies_paired']:
        d = pd.read_csv(OUT/(name+'.csv'))
        keys = [k for k in ['model','condition','strategy','level','idx','name'] if k in d]
        if name.endswith('_paired'):
            orig = pd.read_csv(OUT/(name.replace('_paired','')+'.csv')).set_index(['model','seed']+keys)
            close(d.set_index(['seed']+keys).sort_index(),(orig.loc['M4']-orig.loc['M5']).sort_index())
        if name in ('classification','classes'):
            ref = d.set_index(['condition','seed']+[k for k in keys if k!='condition'])
            for col in d.filter(regex='_drop_pp$'):
                for kind in KINDS:
                    now = ref.loc[kind].sort_index()
                    field = col[:-8]
                    close(now[col],100*(ref.loc['Clean'].sort_index()[field]-now[field]))
        summary = pd.read_csv(OUT/(name+'_summary.csv')).set_index(keys).sort_index()
        parts = [d[d.seed==s].drop(columns='seed').set_index(keys).sort_index() for s in (42,43,44)]
        assert all(p.index.equals(summary.index) for p in parts)
        arr = np.stack(parts)
        n = np.isfinite(arr).sum(0)
        avg = np.nansum(arr,axis=0)/np.where(n>0,n,np.nan)
        sd = np.sqrt(np.nansum((arr-avg)**2,axis=0)/np.where(n>1,n-1,np.nan))
        for suffix,v in [('mean',avg),('std',sd),('count',n)]:
            close(summary[[c+'_'+suffix for c in parts[0]]],v)
        print(name,len(d),'summary OK')


def verify_extras():
    folder = OUT/'speed'
    speed = pd.read_csv(folder/'efficiency.csv')
    assert len(speed)==15
    for r in speed.itertuples():
        samples = pd.read_csv(folder/f'{r.model}_{r.seed}.csv')
        assert list(samples.sample_id)==REF.sample_id.iloc[np.linspace(0,2484,120,dtype=int)].tolist()
        assert list(samples.warmup)==[True]*20+[False]*100
        close(samples.preprocess_ms+samples.forward_ms+samples.post_ms,samples.total_ms)
        close(samples.calibrate_predict_ms+samples.decision_ms,samples.post_ms)
        for k in samples.filter(regex='_ms$'):
            close(np.percentile(samples[k][20:],[50,95]),[getattr(r,k+'_median'),getattr(r,k+'_p95')])
        assert r.frozen+r.trainable==r.total
    cases = pd.read_csv(OUT/'cases/evidence.csv')
    assert cases.sample_id.nunique()==10 and len(cases[cases.primary])==20
    for r in cases.itertuples():
        assert Path(r.log).exists() and Path(r.logits).exists() and (OUT/'cases'/r.preview).exists()
        assert digest(OUT/'cases'/r.original)==REF.sha256[r.official_row]
        x = pd.read_csv(r.source).iloc[r.official_row]
        assert x.sample_id==r.sample_id
        for k,v in x.items():
            assert getattr(r,k)==v
    sources = pd.read_csv(OUT/'figures/sources.csv')
    assert len(sources)==13
    for r in sources.itertuples():
        assert all((OUT/p).exists() for p in r.sources.split(' | '))
        with Image.open(OUT/'figures'/r.figure) as im:
            im.verify()
    print('15 timings, 10 distinct cases and 13 figures OK')


if __name__=='__main__':
    check()
    verify_predictions()
    verify_tables()
    verify_extras()
