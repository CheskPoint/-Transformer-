import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.io_utils import sha256_file as digest
from src.selective import GRID, STRATEGIES, probabilities, predict, search, temperature

AUDIT = Path('results/audit/official-v2')
ROOT = Path('results/p5')
LOCK = Path('configs/p5.lock.json')
P4 = Path('results/runs/p4-v1')
DATA = Path('../GroceryStoreDataset-master/dataset')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def validation(path):
    df = pd.read_csv(path/'predictions.csv')
    z = np.array(df.logits.map(json.loads).tolist(),float)
    return df,z,df[['true_f','true_c']].to_numpy()


def main():
    from src.transforms import PreprocessSpec
    from src.dataset import load_audited_manifest
    assert not LOCK.exists() and not (ROOT/'test').exists()
    audit,labels = load_audited_manifest(AUDIT)
    parent = np.array(labels['fine_to_coarse'])
    assert list(parent)==[x['coarse_idx'] for x in labels['fine_classes']]
    assert len(parent)==81 and set(parent)==set(range(43))
    plan = read(P4/'plan.json')
    val = pd.read_csv(P4/'val.csv')
    manifest = pd.read_csv(AUDIT/'manifest.csv')
    assert manifest.groupby('sha256').split.nunique().max()==1
    assert val.sample_id.tolist()==manifest.query("split=='val'").sample_id.tolist()
    assert set(plan['samples'])=={'train','val'} and len(val)==296
    idx = pd.read_csv('results/summary/p4-v1/validation_index.csv')
    assert len(idx)==15 and set(zip(idx.model,idx.seed))=={
        (f'M{i}',s) for i in range(1,6) for s in [42,43,44]}
    runs,grid = [],[]
    for item in idx.to_dict('records'):
        path = Path(item['directory'])
        model,seed = item['model'],item['seed']
        assert path==P4/model/str(seed)
        done = read(path/'complete.json')
        cfg = read(path/'config.json')
        assert done['identity']==cfg and cfg['model']==model
        assert cfg['config']==dict(plan['config'],seed=seed)
        assert cfg['labels']==item['labels_sha256']==audit['labels_sha256']
        assert cfg['samples']['val']==item['validation_sha256']==digest(P4/'val.csv')
        for file,h in done['hashes'].items():
            assert digest(path/file)==h==item.get(file+'_sha256',h), (path,file)
        history = pd.read_csv(path/'epoch_log.csv')
        assert len(history)==20 and history.val_accuracy.argmax()+1==done['best_epoch']==item['best_epoch']
        df,z,y = validation(path)
        dual = model in ('M3','M4')
        assert z.shape==(296,124 if dual else 81) and np.isfinite(z).all()
        assert df.sample_id.equals(val.sample_id) and np.array_equal(y,val[['fine_idx','coarse_idx']])
        assert np.array_equal(parent[y[:,0]],y[:,1])
        raw = probabilities(z,parent)
        assert np.allclose(raw[1],np.array(df.coarse_probs.map(json.loads).tolist()),atol=1e-6)
        assert np.array_equal(np.stack(predict(raw,parent)[:2],axis=1),df[['pred_f','pred_c']])
        t = [temperature(z[:,:81],y[:,0]),temperature(z[:,81:],y[:,1]) if dual else None]
        scaled = probabilities(z,parent,*t)
        choices = {}
        for s in STRATEGIES:
            rows,choices[s] = search(s,predict(scaled if s=='S4' else raw,parent),y)
            grid.extend(dict(model=model,seed=seed,strategy=s,**r) for r in rows)
        runs.append(dict(**item,training=cfg,temperature=t,choices=choices))
        print(model,seed,t,choices['S4'])
    ROOT.mkdir(exist_ok=True)
    pd.DataFrame(grid).to_csv(ROOT/'search.csv',index=False,lineterminator='\n')
    winner = idx.assign(acc=[pd.read_csv(Path(i)/'epoch_log.csv').val_accuracy.max()
                              for i in idx.directory]).groupby('model').acc.mean().idxmax()
    lock = dict(plan=plan,runs=runs,manifest=audit['manifest_sha256'],parent=parent.tolist(),
                preprocess=PreprocessSpec().as_dict(),grid=GRID,primary=winner,
                search_sha256=digest(ROOT/'search.csv'),protocol=Path('configs/p5.md').read_text(encoding='utf8'))
    LOCK.write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
