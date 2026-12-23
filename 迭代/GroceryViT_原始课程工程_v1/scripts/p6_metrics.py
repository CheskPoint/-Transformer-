"""Reuse clean results, transform each perturbation's logits once for all strategies."""
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from src.selective import probabilities,predict,decide,metrics
from scripts.p6_check import read,LOCK,ROOT,TEST,CFG,OUT,AUDIT

LEVELS = ['fine','coarse']
KEY = ['model','seed','condition']
REF = pd.read_csv(TEST/'manifest.csv')
LABELS = read(AUDIT/'labels.json')
PARENT = np.array(LABELS['fine_to_coarse'])
NAMES = {level:[v[level+'_name'] for v in LABELS[level+'_classes']] for level in LEVELS}
Y = REF[['fine_idx','coarse_idx']].to_numpy()
KINDS = list(read(CFG)['conditions'])
RUNS = read(LOCK)['runs']


def tag(run):
    return f"{run['model']}_{run['seed']}"


def records(kind,name):
    return (TEST if kind=='Clean' else OUT/'predictions'/kind)/(name+'.csv')


def read_chunks(kind):
    chunks = defaultdict(list)
    for file in sorted((OUT/'chunks'/kind).glob('*.npz')):
        with np.load(file) as data:
            for name in data.files:
                if name!='signature':
                    chunks[name].append(data[name])
    z = {name:np.concatenate(arrays) for name,arrays in chunks.items()}
    assert z['ids'].tolist()==REF.sample_id.tolist()
    return z


def export(kind,run,z,tables):
    name = tag(run)
    key = dict(model=run['model'],seed=run['seed'],condition=kind)
    frame = pd.DataFrame(dict(sample_id=REF.sample_id,path=REF.relative_path,true_f=Y[:,0],true_c=Y[:,1]))
    arrays = {}
    for stage,t in [('raw',(1,None)),('scaled',run['temperature'])]:
        probs = probabilities(z.astype(float),PARENT,*t)
        pred = predict(probs,PARENT)
        for k,v in zip(['f','c','pf','pc','consistent'],pred):
            frame[stage+'_'+k] = v
        for j,level in enumerate(LEVELS):
            arrays[stage+'_'+level] = probs[j]
            if stage=='scaled':
                continue
            truth = Y[:,j]
            pr,rec,f1,n = precision_recall_fscore_support(truth,pred[j],labels=np.arange(len(NAMES[level])),zero_division=0)
            assert n.min()>0
            tables['classification'].append(dict(**key,level=level,accuracy=(truth==pred[j]).mean(),
                macro_precision=pr.mean(),macro_recall=rec.mean(),macro_f1=f1.mean(),weighted_f1=np.average(f1,weights=n)))
            for idx,label in enumerate(NAMES[level]):
                tables['classes'].append(dict(**key,level=level,idx=idx,name=label,
                    precision=pr[idx],recall=rec[idx],f1=f1[idx],support=n[idx]))
        for s,ch in run['choices'].items():
            if (s=='S4')!=(stage=='scaled'):
                continue
            route = decide(s,*pred[2:],ch['tf'],ch['tc'])
            frame[s+'_type'] = np.array(['reject','coarse','fine'])[route]
            frame[s+'_fine'] = np.where(route==2,pred[0],-1)
            frame[s+'_coarse'] = np.select([route==2,route==1],[PARENT[pred[0]],pred[1]],-1)
            tables['strategies'].append(dict(**key,strategy=s,**metrics(pred,Y,route)))
    path = records(kind,name)
    path.parent.mkdir(exist_ok=True,parents=True)
    frame.to_csv(path,index=False)
    np.savez(path.with_suffix('.npz'),**arrays)
    return frame


def compare(kind,run,d,base,tables):
    key = dict(model=run['model'],seed=run['seed'],condition=kind)
    for j,level in enumerate(LEVELS):
        col = 'raw_'+level[0]
        before = base[col].to_numpy()==Y[:,j]
        after = d[col].to_numpy()==Y[:,j]
        pairs,count = np.unique(np.column_stack((Y[~after,j],d[col].to_numpy()[~after])),axis=0,return_counts=True)
        for (a,b),n in zip(pairs,count):
            tables['confusions'].append(dict(**key,level=level,truth=NAMES[level][a],prediction=NAMES[level][b],n=n))
        tables['changes'].append(dict(**key,level=level,lost=(before&~after).sum(),gained=(~before&after).sum(),
            retained=(before&after).sum(),both_wrong=(~before&~after).sum()))
    fallback = (d.S4_type=='coarse')&(d.S4_coarse==d.true_c)
    avoided = fallback & (d.raw_f!=d.true_f)
    lost = (base.raw_f==base.true_f)&(d.raw_f!=d.true_f)
    error = ((d.S4_type=='fine')&(d.S4_fine!=d.true_f))|((d.S4_type=='coarse')&(d.S4_coarse!=d.true_c))
    tables['transitions'].append(dict(**key,avoided=avoided.sum(),lost_rescued=(lost&avoided).sum(),
        lost_rejected=(lost&(d.S4_type=='reject')).sum(),lost_wrong_output=(lost&error).sum(),
        fine_lost=lost.sum(),high_conf_wrong=((d.scaled_pf>=.95)&(d.raw_f!=d.true_f)).sum(),
        inconsistent=(~d.scaled_consistent).sum()))


def summary(name,d,keys):
    fields = [k for k in d if k not in keys+['seed']]
    out = d.groupby(keys)[fields].agg(['mean','std','count'])
    out.columns = ['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(OUT/(name+'_summary.csv'),index=False)


def main():
    tables = defaultdict(list)
    for name in ['classification','classes','strategies']:
        src = pd.read_csv(ROOT/(name+'.csv')).query("split=='test'").drop(columns='split')
        if 'stage' in src:
            src = src.query("stage=='raw'").drop(columns='stage')
        tables[name] = src.assign(condition='Clean').to_dict('records')
    base = {tag(r):pd.read_csv(records('Clean',tag(r))) for r in RUNS}
    for kind in KINDS:
        if kind!='Clean':
            arrays = read_chunks(kind)
        for r in RUNS:
            b = base[tag(r)]
            frame = b if kind=='Clean' else export(kind,r,arrays[tag(r)],tables)
            compare(kind,r,frame,b,tables)
        print(kind,'15 runs')
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        if name=='confusions':
            by = ['model','condition','level']
            pairs = df.groupby(by+['truth','prediction']).n.sum().reset_index()
            pairs.sort_values('n',ascending=False,kind='stable').groupby(by).head(10).to_csv(OUT/'top10.csv',index=False)
        else:
            groups = [k for k in ['model','condition','level','idx','name','strategy'] if k in df]
            if name in ('classification','classes'):
                join = [k for k in groups if k!='condition']+['seed']
                fields = ['precision','recall','f1'] if name=='classes' else ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']
                clean = df[df.condition=='Clean'].set_index(join)
                for k in fields:
                    df[k+'_drop_pp'] = 100*(clean[k].reindex(df.set_index(join).index).to_numpy()-df[k])
            summary(name,df,groups)
            if name in ('classification','strategies'):
                idx = ['seed']+groups
                x = df.set_index(idx)
                diff = (x.xs('M4',level='model')-x.xs('M5',level='model')).reset_index()
                diff.to_csv(OUT/(name+'_paired.csv'),index=False)
                summary(name+'_paired',diff,groups[1:])
        df.to_csv(OUT/(name+'.csv'),index=False)
        print(name,len(df))


if __name__=='__main__':
    main()
