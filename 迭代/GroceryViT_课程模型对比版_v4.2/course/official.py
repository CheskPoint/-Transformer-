from pathlib import Path
import sys,time
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'shared'))
from core import *
from audit import save
from collections import defaultdict
if sys.argv[1:]!=['--confirm']:sys.exit('需确认 --confirm')
out=home/'official'
if out.exists():sys.exit('已有记录')
info=v.preflight()[2]
assert info==s.read(v.SEAL)
rows=split('test')
y=torch.tensor([r['y'] for r in rows])
e=s.Engine(lock)
assert torch.equal(e.par,par)
f1,ck,_=s.locked_model(v.LEGACY['F1'],'cpu')
f1.eval()
assert ck['meta']==labels and ck['config']['spec']==lock['spec']
records=lock['candidates']+[dict(model=k,seed=42) for k in v.LEGACY]
logs=defaultdict(list)
for name,folder in [('DeiT-A42',v.LEGACY['DeiT-A42']),('F42',s.F42)]:
    prev=s.load(folder/'test/predictions.pt')
    assert torch.equal(prev['y'],y) and s.read(folder/'test/manifest.json')==s.read(s.BASE/'manifest.json')['test']
    if name!='F42':logs[name+'_42'].append((prev['f'],prev['c'],None))
out.mkdir()
s.save(out/'receipt.json',dict(protocol=s.sha(v.SEAL),mode='fixed',batch=4,rows=len(rows),script=s.sha(Path(__file__).resolve())))
start=time.perf_counter()
with torch.inference_mode():
    loader=torch.utils.data.DataLoader(s.dataset(e,rows),batch_size=4)
    for i,(x,*_) in enumerate(loader):
        h,c=e.forward(x)
        for r in lock['candidates']:logs[s.tag(r)].append(e.logits(h,c,r))
        logs['F1_42'].append((*f1(x),None))
        if i%10==0: print(i*4+len(x),round(time.perf_counter()-start,2),flush=True)
        if i%50==49:torch.save(dict(logs),out/f'checkpoint-{i}.pt')
    torch.save(dict(logs),out/'logits.pt')
    scores=[];samples=[]
    for r in records:
        p,q=s.probs(s.stack(logs[s.tag(r)]),par,r,[2,1])
        torch.testing.assert_close(s.aggregate(p,par,q.size(1)),q,rtol=1e-10,atol=1e-10)
        state,fi,ci,pf,pc=s.decide(p,q,par,.98,.4)
        meta=dict(model=r['model'],seed=r['seed'],split='official',mode='fixed')
        scores.append(dict(**meta,**metric(p,q,y)))
        if r['model']=='F42':print('historical matches',int((fi==prev['fine_probs'].argmax(1)).sum()))
        for j,row in enumerate(rows):
            samples.append(dict(**meta,path=row['path'],truth=labels['fine_names'][row['y']],fine=labels['fine_names'][int(fi[j])],coarse=labels['coarse_names'][int(ci[j])],state=int(state[j]),fine_conf=float(pf[j]),coarse_conf=float(pc[j]),fine_ok=int(fi[j]==y[j])))
    save(out/'scores.csv',scores)
    save(out/'means.csv',s.averages(scores))
    save(out/'samples.csv',samples)
    assert v.preflight()[2]==info
    s.save(out/'complete.json',dict(seconds=time.perf_counter()-start,n=len(rows)))
