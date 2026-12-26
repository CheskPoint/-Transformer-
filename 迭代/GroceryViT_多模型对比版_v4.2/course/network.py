"""Compatibility repair for protocol.py:52. No changes to inputs, inference or policy."""
from pathlib import Path
import sys,platform
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'shared'))
from core import *
original=s.stats
def compatible(p,q,y,*args,**kw):
    if len(args)==3:
        parents,tf,tc=args
        return original(p,q,y,parents[y],parents,tf,tc,**kw)
    return original(p,q,y,*args,**kw)
s.stats=compatible
if sys.argv[1:]!=['--confirm-evaluation']:sys.exit('explicit confirmation required')
out=home/'web_v2'
if out.exists() or (v.D/'results/complete.json').exists():sys.exit('already recorded')
assert (v.D/'results/receipt.json').exists()
lock,data,info=v.preflight()
assert info==s.read(v.SEAL) and s.sha(v.SEAL)=='218fdbfaa5f9cc229ada86a3af1234b7f2a715487b053b0e8c3cc900902962f7'
# Check only on small in-memory tensors without reading test predictions.
y=torch.tensor([0,1,2])
p=torch.eye(len(par),dtype=torch.double)[:3]
q=s.aggregate(p,par,len(labels['coarse_names']))
for tc in (.4,.6,.7):
    assert v.summarize(p,q,y,par,.98,tc)['wrong_rate']==0
print('verified seal and stats compatibility')
out.mkdir()
s.save(out/'receipt.json',dict(protocol=info,host=platform.platform(),cpu=platform.processor(),adapter=s.sha(Path(__file__)),repair='stats: z=parents[y] only for missing z argument',original_receipt=s.sha(v.D/'results/receipt.json')))
begin=time.perf_counter()
v.evaluate(lock,data,out)
assert v.preflight()[2]==info
s.save(out/'complete.json',dict(protocol=s.sha(v.SEAL),adapter=s.sha(Path(__file__)),seconds=time.perf_counter()-begin))
