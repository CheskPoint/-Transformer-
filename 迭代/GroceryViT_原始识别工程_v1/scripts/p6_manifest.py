"""Rebuild pixel tensors from original images and verify against the forward pass."""
import hashlib
import torch
import pandas as pd
import numpy as np
from PIL import Image
from src.transforms import build_transform
from src.p6_images import SPEC,load,parameters,perturb,normalize
from scripts.p6_check import OUT,CFG,DATA,read
from scripts.p6_metrics import REF,KINDS,read_chunks


def main():
    cfg = read(CFG)
    torch.set_num_threads(cfg['threads'])
    replay = {kind:read_chunks(kind)['hashes'] for kind in KINDS[1:]}
    rows = []
    for start in range(0,len(REF),16):
        part = REF.iloc[start:start+16]
        x = torch.stack([load(DATA/p) for p in part.relative_path])
        if start%128==0:
            with Image.open(DATA/part.relative_path.iloc[0]) as im:
                assert torch.equal(normalize(x)[0],build_transform(SPEC)(im))
        for kind,value in cfg['conditions'].items():
            ps = [parameters(kind,value,s,cfg['seed']) for s in part.sample_id]
            images = perturb(x,kind,value,ps)
            for j,(r,image,p) in enumerate(zip(part.itertuples(),images,ps,strict=True)):
                sha = hashlib.sha256(image.numpy().tobytes()).hexdigest()
                if kind!='Clean':
                    assert sha==replay[kind][start+j],(kind,start+j)
                rows.append(dict(condition=kind,value=value,sample_id=r.sample_id,path=r.relative_path,
                    original_sha256=r.sha256,tensor_sha256=sha,true_f=r.fine_idx,true_c=r.coarse_idx,**p))
    out = pd.DataFrame(rows)
    assert len(out)==17395 and not out.duplicated(['sample_id','condition']).any()
    out.to_csv(OUT/'manifest.csv',index=False)
    print('14910 perturbed tensor SHA256 matched, 2485 clean manifest entries, 20 P5 preprocessing matches')


if __name__=='__main__':
    main()
