"""Independent inspection of the existing ManualMHSA teaching implementation."""
import sys,json
from pathlib import Path
import torch
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'shared/archive/GroceryViT'))
from src.attention import ManualMHSA
torch.set_num_threads(4)
torch.manual_seed(42)
m=ManualMHSA(192,3)
x=torch.randn(2,197,192,requires_grad=True)
q,k,v=m.qkv(x).reshape(2,197,3,3,64).permute(2,0,3,1,4).unbind(0)
assert all(a.shape==(2,3,197,64) for a in [q,k,v])
w=((q@k.transpose(-2,-1))/8).softmax(dim=-1)
y,weights=m(x)
torch.testing.assert_close(weights,w)
torch.testing.assert_close(y,m.out_proj((w@v).transpose(1,2).reshape_as(x)))
y.square().mean().backward()
assert torch.isfinite(x.grad).all() and m.qkv.weight.grad.norm()>0
report={name:list(a.shape) for name,a in [('input',x),('Q',q),('K',k),('V',v),('attention',w),('output',y)]}
report.update(max_row_error=float((w.detach().sum(-1)-1).abs().max()),grad_norm=m.qkv.weight.grad.norm().item())
print(json.dumps(report,indent=2))
