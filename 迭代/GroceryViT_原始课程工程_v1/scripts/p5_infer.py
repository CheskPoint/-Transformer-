"""Locked clean test inference. No validation fitting or metric selection."""
import json
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from src.models import GroceryClassifier
from src.dataset import GroceryDataset, make_loader
from src.transforms import PreprocessSpec, build_transform
from scripts.p5_lock import AUDIT, LOCK, DATA, ROOT, Path, digest, read


@torch.inference_mode()
def main():
    assert __debug__
    commit = subprocess.check_output(['git','log','-1','--format=%H','--',str(LOCK)],text=True).strip()
    assert commit
    subprocess.run(['git','diff','--exit-code',commit,'--','configs','src','scripts/p5_infer.py',
                    'scripts/p5_lock.py','results/p5/search.csv'],check=True)
    lock = read(LOCK)
    assert digest(ROOT/'search.csv')==lock['search_sha256']
    torch.set_num_threads(8)
    out = ROOT/'test'
    out.mkdir()
    print('lock',commit,digest(LOCK),flush=True)
    spec = PreprocessSpec()
    assert json.loads(json.dumps(spec.as_dict()))==lock['preprocess']
    ds = GroceryDataset(DATA,AUDIT,'test',build_transform(spec))
    assert len(ds)==2485 and ds.audit['manifest_sha256']==lock['manifest']
    pd.DataFrame(ds.records).to_csv(out/'manifest.csv',index=False)
    for group in [('M1',),('M2','M3'),('M4',),('M5',)]:
        shared = group[0] in ('M1','M2')
        for run in lock['runs']:
            name,seed = run['model'],run['seed']
            if name not in group:
                continue
            start = time.perf_counter()
            weight = Path(run['directory'])/'weights.pt'
            assert digest(weight)==run['weights.pt_sha256'] and run['labels_sha256']==ds.audit['labels_sha256']
            net = GroceryClassifier(name,ds.labels,Path('.'),seed,_from_checkpoint=True)
            net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
            net.eval()
            assert net.preprocess==spec
            first = name==group[0] and seed==42
            if shared and first:
                ref,cache = net.backbone.state_dict(),[]
            if shared:
                assert all(torch.equal(v,ref[k]) for k,v in net.backbone.state_dict().items())
            chunks = []
            batches = make_loader(ds,batch_size=16,seed=seed) if first or not shared else cache
            for batch in batches:
                if shared:
                    if first:
                        x = net.extract_features(batch['image'])
                        cache.append(x)
                    else:
                        x = batch
                    result = net.classify_features(x)
                else:
                    result = net(batch['image'])
                f,c = result.fine_logits,result.coarse_logits
                chunks.append(f if c is None else torch.cat([f,c],1))
            z = torch.cat(chunks).numpy()
            assert z.shape==(2485,124 if name in ('M3','M4') else 81) and np.isfinite(z).all()
            dest = out/f'{name}_{seed}.npy'
            np.save(dest,z)
            print(dest,z.shape,digest(dest),round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    main()
