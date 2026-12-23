from pathlib import Path
import sys
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'shared'))
from core import *
from audit import save
import numpy as np
b=A/'GroceryViT/results/p5/test'
m=s.rows(b/'manifest.csv')
assert [[int(x['fine_idx']),int(x['coarse_idx']),x['sha256']] for x in m]==s.read(s.BASE/'manifest.json')['test']
y=torch.tensor([int(x['fine_idx']) for x in m])
rows=[]
for seed in (42,43,44):
    d=np.load(b/f'M1_{seed}.npz')
    p,q=[torch.from_numpy(d['raw_'+k]) for k in ['fine','coarse']]
    torch.testing.assert_close(s.aggregate(p,par,q.size(1)),q)
    rows.append(dict(split='official',model='ResNet18',seed=seed,mode='raw+sum',**metric(p,q,y)))
save(home/'resnet.csv',rows)
