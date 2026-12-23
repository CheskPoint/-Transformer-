import hashlib
import json
import time
import os
import sys
import torch
import numpy as np
import pandas as pd
from src.models import GroceryClassifier
from src.p6_images import SPEC,load,parameters,perturb,normalize
from src.transforms import build_transform
from PIL import Image
from scripts.p6_check import check,read,digest,DATA,OUT,CFG,LOCK,AUDIT,Path


def network(run):
    w = Path(run['directory'])/'weights.pt'
    assert digest(w)==run['weights.pt_sha256']
    net = GroceryClassifier(run['model'],read(AUDIT/'labels.json'),Path('.'),run['seed'],_from_checkpoint=True)
    net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    net.eval()
    assert net.preprocess==SPEC and not any(layer.training for layer in net.modules())
    return net


def audit(nets):
    for tag,net in nets.items():
        res = tag.startswith('M1')
        ref = nets['M1_42' if res else 'M2_42'].backbone
        shared = tag[:2] in ('M1','M2','M3')
        bb = net.backbone
        assert type(bb)==type(ref) and repr(bb)==repr(ref)
        state = bb.state_dict()
        assert state.keys()==ref.state_dict().keys()
        skip = () if shared else ('blocks.11.','norm.')
        if not res:
            assert len(bb.blocks)==12
        for k,v in ref.state_dict().items():
            if not k.startswith(skip):
                assert torch.equal(state[k],v), (tag,k)
        assert all(p.requires_grad==k.startswith(skip) for k,p in bb.named_parameters())
        print(tag,'full frozen' if shared else 'frozen through block index 10, separate tail',flush=True)


def flatten(result):
    return result.fine_logits if result.coarse_logits is None else torch.cat(
        [result.fine_logits,result.coarse_logits],1)


def forward(nets,x):
    res = nets['M1_42'].backbone(x)
    vit = nets['M2_42'].backbone
    captured = []
    hook = vit.blocks[-1].register_forward_pre_hook(lambda module,args: captured.append(args[0]))
    try:
        frozen = vit(x)
    finally:
        hook.remove()
    prefix, = captured
    out = {}
    for tag,net in nets.items():
        if tag.startswith('M1'):
            feat = res
        elif tag[:2] in ('M2','M3'):
            feat = frozen
        else:
            b = net.backbone
            feat = b.forward_head(b.norm(b.blocks[-1](prefix)))
        out[tag] = flatten(net.classify_features(feat)).numpy()
    return out


def batch(frame,kind,cfg):
    value = cfg['conditions'][kind]
    ps = [parameters(kind,value,s,cfg['seed']) for s in frame.sample_id]
    images = torch.stack([load(DATA/p) for p in frame.relative_path])
    images = perturb(images,kind,value,ps)
    hashes = [hashlib.sha256(im.numpy().tobytes()).hexdigest() for im in images]
    return normalize(images),hashes


@torch.inference_mode()
def main():
    cfg = read(CFG)
    torch.set_num_threads(cfg['threads'])
    lock,ref = check()
    assert digest(LOCK)==cfg['p5_sha256'] and lock['preprocess']==json.loads(json.dumps(SPEC.as_dict()))
    nets = {f"{r['model']}_{r['seed']}":network(r) for r in lock['runs']}
    audit(nets)
    kinds = list(cfg['conditions'])[1:]
    signature = ''.join(digest(Path(p)) for p in [CFG,'src/p6_images.py','scripts/p6_run.py'])
    sample = ref.iloc[:16]
    x,_ = batch(sample,'Clean',cfg)
    with Image.open(DATA/sample.relative_path.iloc[0]) as im:
        assert torch.equal(x[0],build_transform(SPEC)(im))
    if '--probe' in sys.argv:
        x,_ = batch(sample,kinds[0],cfg)
        pred = forward(nets,x)
        for tag,net in nets.items():
            np.testing.assert_array_equal(pred[tag],flatten(net(x)).numpy())
        print('15/15 full vs shared logits exactly equal on 16 real perturbed images')
        times = []
        for kind in kinds:
            start = time.perf_counter()
            for i in (16,32):
                x,_ = batch(ref.iloc[i:i+16],kind,cfg)
                forward(nets,x)
            times.append(time.perf_counter()-start)
            print(kind,32,times[-1])
        print('projected seconds for six conditions excluding export',sum(times)*len(ref)/32)
        return
    for kind in kinds:
        folder = OUT/'chunks'/kind
        folder.mkdir(parents=True,exist_ok=True)
        start = time.perf_counter()
        for i in range(0,len(ref),cfg['chunk']):
            block = ref.iloc[i:i+cfg['chunk']]
            dest = folder/f'{i:04}.npz'
            if dest.exists():
                with np.load(dest) as f:
                    assert f['signature'].item()==signature and f['ids'].tolist()==list(block.sample_id)
                    assert all(len(f[k])==len(block) for k in nets)
                print('skip',kind,i)
                continue
            parts,hashes = [],[]
            for j in range(0,len(block),cfg['batch']):
                x,h = batch(block.iloc[j:j+cfg['batch']],kind,cfg)
                parts.append(forward(nets,x))
                hashes.extend(h)
            arrays = {k:np.concatenate([part[k] for part in parts]) for k in nets}
            assert all(np.isfinite(a).all() for a in arrays.values())
            tmp = dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,signature=signature,ids=list(block.sample_id),hashes=hashes,**arrays)
            os.replace(tmp,dest)
            print(kind,i+len(block),round(time.perf_counter()-start,2),digest(dest),flush=True)
            if '--stop' in sys.argv:
                return


if __name__=='__main__':
    main()
