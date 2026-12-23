"""Small CPU integration check. All new checkpoints live in a temporary directory."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import main
import src.train as tr
from src.config import config, build
from src.data import read_data, sha
from src.features import cache_key


def limited(data, extra, audit):
    meta, rows = read_data(data, extra, audit)
    rows['train'] = rows['train'][::50]
    rows['val'] = rows['val'][:1]
    return meta, rows


def equal(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def check(root):
    src = Path('runs/GLH-DINOv2-F42')
    base,ck,lock = main.locked_model(src,'cpu')
    assert not any(v.requires_grad for v in base.backbone.parameters())
    assert ck['epoch']==6 and ck['config']['unfreeze']==0
    meta,_=limited('smoke_data',None,True)
    assert meta==ck['meta']
    print('F42',ck['epoch'],len(base.backbone.blocks),base.dim,base.fine,base.coarse)
    manifest=main.read(src/'manifest.json')
    key=cache_key(base,ck['config'],manifest['train'])
    print('F42 cache',key,len(list((src.parent/'feature_cache'/key).glob('*.pt'))))
    for name in ['F1','F1-control']:
        path=f'configs/V3-{name}.json'
        cfg=config(path)
        model=build(meta,cfg,True)
        assert equal(model.state_dict(),ck['model'])
        opt,sched=tr.optimizer(model,cfg)
        assert not opt.state
        expected={id(v) for v in model.parameters() if v.requires_grad}
        actual=[id(v) for g in opt.param_groups for v in g['params']]
        assert len(set(actual))==len(actual)==len(expected) and expected==set(actual)
        print(name,'groups',[(sum(v.numel() for v in g['params']),g['lr']) for g in opt.param_groups])
        assert len(opt.param_groups)==1+cfg['unfreeze']
        model.train()
        assert [b.training for b in model.backbone.blocks]==[False]*11+[bool(cfg['unfreeze'])]
        assert model.backbone.norm.training==bool(cfg['unfreeze'])
        if name=='F1':
            try:
                config(path,cache=True)
            except ValueError:
                pass
            else:
                raise AssertionError('cache')
        else:
            assert cache_key(model,cfg,manifest['train'])==key
        cfg=config(path,epochs=3)
        run=root/name
        save=tr.save_pt
        def stop(obj,file):
            save(obj,file)
            if file.name=='last.pt':
                raise KeyboardInterrupt
        with patch.object(tr,'save_pt',stop):
            try:
                tr.train('smoke_data',None,run,cfg,'cpu')
            except KeyboardInterrupt:
                pass
        first=torch.load(run/'last.pt',weights_only=True)
        assert first['epoch']==1
        changed=[]
        for k,v in model.named_parameters():
            trainable=not k.startswith('backbone.') or (name=='F1' and k.startswith(('backbone.blocks.11.','backbone.norm.')))
            assert v.requires_grad==trainable
            if not torch.equal(first['model'][k],ck['model'][k]):
                assert trainable, k
                changed.append(k)
        for g in first['optimizer']['state'].values():
            assert torch.isfinite(g['exp_avg']).all() and g['exp_avg'].abs().sum()>0
        assert len(first['optimizer']['state'])==len(expected)
        print(name,'updated',len(changed),'backbone',sum(k.startswith('backbone.') for k in changed))
        assert (root/'feature_cache').exists()==cfg['cache']
        tr.train('smoke_data',None,run,main.read(run/'config.json'),'cpu',True)
        last=torch.load(run/'last.pt',weights_only=True)
        assert last['epoch']==3 and all(g['step']==3 for g in last['optimizer']['state'].values())
        m,_,_=main.locked_model(run,'cpu')
        stats=main.read(run/'val_metrics.json')
        assert 'fine_correct_coverage' in stats['selective']
        print(name,'recalibrated',stats['best_epoch'],stats['selective']['n'])
        if name=='F1':
            other=root/'continuous'
            tr.train('smoke_data',None,other,cfg,'cpu')
            full=torch.load(other/'last.pt',weights_only=True)
            for k in ('model','optimizer','scheduler','rng'):
                assert equal(last[k],full[k]),k
            print('resume identical')
            extra=root/'extra.csv'
            # Use an image outside smoke_data for an interface-only check.
            data=Path('../GroceryStoreDataset-master/dataset')
            p,i,_=next(csv.reader((data/'train.txt').read_text().splitlines()[1:2]))
            with extra.open('w',newline='',encoding='utf8') as f:
                w=csv.writer(f)
                w.writerow(Path('extra_template.csv').read_text().strip().split(','))
                w.writerow([(data/p).resolve(),i,'extra_test','proxy','one','batch1',''])
            main.evaluate(SimpleNamespace(run=run,split='extra_test',data='smoke_data',extra=extra,batch=8),'cpu')
            assert main.read(run/'extra_test/metrics.json')['selective']['n']==1
            print('extra_test interface OK')
    assert sha(src/'best.pt')==lock['checkpoint_sha256']


if __name__=='__main__':
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp, patch.object(tr,'read_data',limited), patch.object(main,'read_data',limited):
        check(Path(tmp))
