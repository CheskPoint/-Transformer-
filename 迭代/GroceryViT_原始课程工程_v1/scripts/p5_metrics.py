"""Report from locked predictions, no threshold selection."""
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from src.selective import GRID, STRATEGIES, probabilities, predict, decide, metrics, calibration
from scripts.p5_lock import AUDIT, ROOT, LOCK, Path, validation, read

KEYS = dict(classification=['split','level','stage'], calibration=['split','level','stage'],
            strategies=['split','strategy'],curves=['split','strategy','curve','threshold'],
            classes=['split','level','stage','idx','name'])


def summarize(df, keys, path):
    fields = [k for k in df if k not in keys+['model','seed']]
    def stats(data, by, filename):
        out = data.groupby(by)[fields].agg(['mean','std','count'])
        out.columns = ['_'.join(x) for x in out.columns]
        out.reset_index().to_csv(ROOT/filename,index=False)
    stats(df,['model']+keys,path+'_summary.csv')
    paired = df.set_index(['model','seed']+keys)
    diff = (paired.loc['M4']-paired.loc['M5']).reset_index()
    diff.to_csv(ROOT/(path+'_paired.csv'),index=False)
    stats(diff,keys,path+'_paired_summary.csv')


def evaluate(split,run,labels,parent,tables):
    model,seed = run['model'],run['seed']
    key = dict(split=split,model=model,seed=seed)
    out = ROOT/split
    out.mkdir(exist_ok=True)
    tag = f'{model}_{seed}'
    if split=='val':
        src,z,y = validation(Path(run['directory']))
        frame = src[['sample_id','path','true_f','true_c']].copy()
    else:
        src = pd.read_csv(out/'manifest.csv')
        z = np.load(out/(tag+'.npy')).astype(float)
        y = src[['fine_idx','coarse_idx']].to_numpy()
        frame = pd.DataFrame(dict(sample_id=src.sample_id,path=src.relative_path,true_f=y[:,0],true_c=y[:,1]))
    assert np.array_equal(parent[y[:,0]],y[:,1])
    arrays = {}
    for stage,t in [('raw',(1,None)),('scaled',run['temperature'])]:
        probs = probabilities(z,parent,*t)
        pred = predict(probs,parent)
        for name,values in zip(['f','c','pf','pc','consistent'],pred):
            frame[stage+'_'+name] = values
        for j,(level,p) in enumerate(zip(('fine','coarse'),probs)):
            arrays[stage+'_'+level] = p
            truth = y[:,j]
            info = dict(**key,stage=stage,level=level)
            cal,bins = calibration(p,truth)
            tables['calibration'].append(dict(**info,**cal))
            tables['bins'].extend(dict(**info,**b) for b in bins)
            ids = np.arange(p.shape[1])
            cm = confusion_matrix(truth,pred[j],labels=ids)
            np.savetxt(out/f'{tag}_{stage}_{level}.csv',cm,fmt='%d',delimiter=',')
            pr,rec,f1,n = precision_recall_fscore_support(truth,pred[j],labels=ids,zero_division=0)
            valid = n>0
            tables['classification'].append(dict(**info,accuracy=cm.trace()/len(y),
                macro_precision=pr[valid].mean(),macro_recall=rec[valid].mean(),
                macro_f1=f1[valid].mean(),weighted_f1=np.average(f1,weights=n)))
            for k in ids:
                name = labels[level+'_classes'][k][level+'_name']
                tables['classes'].append(dict(**info,idx=k,name=name,precision=pr[k],
                                             recall=rec[k],f1=f1[k],support=n[k]))
        for s in (STRATEGIES[:-1] if stage=='raw' else ['S4']):
            choice = run['choices'][s]
            tf,tc = choice['tf'],choice['tc']
            d = decide(s,*pred[2:],tf,tc)
            frame[s+'_type'] = np.array(['reject','coarse','fine'])[d]
            frame[s+'_fine'] = np.where(d==2,pred[0],-1)
            frame[s+'_coarse'] = np.select([d==2,d==1],[parent[pred[0]],pred[1]],-1)
            tables['strategies'].append(dict(**key,strategy=s,**metrics(pred,y,d)))
            for curve in ['diagonal','fixed_fine']:
                for threshold in ([0.] if s=='S0' else GRID):
                    a = threshold if curve=='diagonal' or s=='S1' else tf
                    route = decide(s,*pred[2:],a,threshold)
                    tables['curves'].append(dict(**key,strategy=s,curve=curve,threshold=threshold,
                                                 **metrics(pred,y,route)))
    np.savez_compressed(out/(tag+'.npz'),**arrays)
    frame.to_csv(out/(tag+'.csv'),index=False)


def main():
    lock = read(LOCK)
    labels = read(AUDIT/'labels.json')
    tables = defaultdict(list)
    params = []
    for run in lock['runs']:
        for s,c in run['choices'].items():
            params.append(dict(model=run['model'],seed=run['seed'],strategy=s,
                               T_f=run['temperature'][0],T_c=run['temperature'][1],**c))
        for split in ['val','test']:
            evaluate(split,run,labels,np.array(lock['parent']),tables)
    pd.DataFrame(params).to_csv(ROOT/'parameters.csv',index=False)
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        df.to_csv(ROOT/(name+'.csv'),index=False)
        if name in KEYS:
            summarize(df,KEYS[name],name)
        print(name,len(df))


if __name__=='__main__':
    main()
