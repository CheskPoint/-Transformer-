"""CPU-only checks on two training images per backbone. Run from V3 root."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from src.config import build, config
from src.data import read_data, sha, Images, transform
from src.features import Cached, save_pt
from src.model import MODELS, aggregate
from src.train import load_checkpoint, optimizer, validation_loader, depth

HASHES = {
    'deit': '21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e',
    'deit_small': '1e747b4a8d0df2cfbd3c450e8c97685d867448ab0c2ddbfb34b6885f5cb23e5b',
    'dinov2': '04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081',
}


def check(arch, meta, rows, tmp):
    dino = arch == 'dinov2'
    path = (Path('../GroceryViT/data/weights/deit-tiny-fb-in1k.safetensors')
            if arch == 'deit' else Path('weights', MODELS[arch]+'.safetensors'))
    assert sha(path) == HASHES[arch]
    cfg = config('configs/V3-F.json' if dino else 'configs/V3-A.json',
                 arch=arch, weights=str(path))
    torch.manual_seed(42)
    model = build(meta, cfg, init=True)
    raw = load_file(str(path))
    state = model.backbone.state_dict()
    assert all(torch.equal(v, raw[k]) for k,v in state.items())
    print(arch, len(state), cfg['spec'], flush=True)
    opt, _ = optimizer(model, cfg)
    model.train()
    x,y,z,_ = next(iter(validation_loader(rows, cfg)))
    s,d,n = (518,384,1369) if dino else (224,model.dim,196)
    assert x.shape == (2,3,s,s) and torch.isfinite(x).all()
    assert model.prefix == 1 and d == (192 if arch=='deit' else 384)
    with torch.no_grad():
        t = model.backbone.forward_features(x)
        assert t.shape == (2,n+1,d)
        h = model.extract(x)
        torch.testing.assert_close(h,torch.cat([t[:,0],t[:,1:].mean(1)],1))
        if dino:
            cache = Cached(Images(rows,transform(spec=cfg['spec'])),model,tmp,cfg,rows)
            for i in range(2):
                a = cache[i][0]
                assert torch.equal(a,cache[i][0])
                torch.testing.assert_close(a,h[i],atol=1e-4,rtol=1e-4)
    f,c = model(x)
    assert f.shape == (2,81) and c.shape == (2,43)
    loss = model.loss(f,c,y,z)
    p,q = model.probs(f,c)
    err = (aggregate(p,model.parents,43)-q).abs().max().item()
    assert err < 1e-6 and torch.allclose(p.sum(1),torch.ones(2))
    head = [m.weight.detach().clone() for m in (model.fine,model.coarse)]
    loss.backward()
    for k,v in model.backbone.named_parameters():
        opened = not dino and k.startswith(('blocks.10.','blocks.11.','norm.'))
        assert v.requires_grad == opened == (v.grad is not None)
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.requires_grad)
    opt.step()
    assert all(not torch.equal(a,m.weight) for a,m in zip(head,(model.fine,model.coarse)))
    changed = [k for k,v in state.items() if not torch.equal(v,raw[k])]
    assert bool(changed) == (not dino)
    assert all(k.startswith(('blocks.10.','blocks.11.','norm.')) for k in changed)
    model.eval()
    file = tmp/'step.pt'
    save_pt(dict(model=model.state_dict(),meta=meta,config=cfg,epoch=1),file)
    other,_ = load_checkpoint(file,'cpu')
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(model(x),other(x)))
    print(t.shape,h.shape,'loss',loss.item(),'error',err,'changed',len(changed),'reload OK',flush=True)
    if arch == 'deit':
        progressive = config('configs/V3-E.json')
        for epoch,count in [(1,0),(3,1),(7,2)]:
            model.set_depth(depth(progressive,epoch))
            model.train()
            assert [b.training for b in model.backbone.blocks] == [False]*(12-count)+[True]*count
            assert model.backbone.norm.training == bool(count)


if __name__ == '__main__':
    torch.set_num_threads(4)
    meta, data = read_data('smoke_data')
    for arch in HASHES:
        with TemporaryDirectory() as folder:
            check(arch,meta,data['train'][::50],Path(folder))
