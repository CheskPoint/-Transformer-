"""Run from GroceryViT root after exporting results."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('results/p5')
for name,dimensions in [('classification',['level','stage']),('strategies',['strategy']),
                        ('classes',['level','stage','idx','name']),('calibration',['level','stage']),
                        ('curves',['strategy','curve','threshold'])]:
    keys = ['split']+dimensions
    def load(suffix):
        return pd.read_csv(root/(name+suffix+'.csv'))
    data = load('')
    assert not data.duplicated(['model','seed']+keys).any()
    by = ['seed']+keys
    a,b = [data[data.model==m].drop(columns='model').set_index(by).sort_index() for m in ['M4','M5']]
    pair = load('_paired').set_index(by).sort_index()
    assert pair.index.equals(a.index) and pair.index.equals(b.index)
    np.testing.assert_allclose(pair,a-b,atol=1e-10,equal_nan=True)
    for df,suffix,k in [(data,'_summary',['model']+keys),(pair.reset_index(),'_paired_summary',keys)]:
        parts = [df[df.seed==s].drop(columns='seed').set_index(k).sort_index() for s in (42,43,44)]
        stats = load(suffix).set_index(k).sort_index()
        assert all(part.index.equals(stats.index) for part in parts)
        stack = np.stack(parts)
        cnt = np.isfinite(stack).sum(0)
        avg = np.nansum(stack,axis=0)/np.where(cnt>0,cnt,np.nan)
        sd = np.sqrt(np.nansum((stack-avg)**2,axis=0)/np.where(cnt>1,cnt-1,np.nan))
        for key,values in [('mean',avg),('std',sd),('count',cnt)]:
            np.testing.assert_allclose(stats[[c+'_'+key for c in parts[0]]],values,atol=1e-10,equal_nan=True)
    print(name,len(data),'rows, paired differences and summaries OK')
