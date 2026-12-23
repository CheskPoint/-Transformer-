import numpy as np
import torch
from src.p6_images import normalize,parameters,perturb


def test_brightness_without_mutation():
    x = torch.tensor([.3,.8]).reshape(1,1,1,2)
    assert torch.allclose(perturb(x,'Brightness-High',1.4,[{}]),torch.tensor([.42,1.]))
    assert torch.allclose(perturb(x,'Brightness-Low',.6,[{}]),torch.tensor([.18,.48]))
    assert torch.equal(perturb(x,'Clean',1,[{}]),x)


def test_blur_fixed_support():
    x = torch.zeros(1,3,32,32)
    x[:,:,16,16] = 1
    for sigma,k in [(1,7),(2,13)]:
        p = parameters('Blur-Light',sigma,'id',2026)
        assert p['kernel']==k
        y = perturb(x,'Blur-Light',sigma,[p])
        assert (y[0,0]>0).sum()==k*k
        assert np.isclose(y.sum().item(),3)


def test_occlusion_replay_and_bounds():
    x = torch.ones(2,3,224,224)
    for ratio,side in [(.10,71),(.25,112)]:
        ps = [parameters('Occlusion-Light',ratio,s,2026) for s in ('A','B')]
        assert ps[0]!=ps[1] and ps[0]==parameters('Occlusion-Light',ratio,'A',2026)
        y = perturb(x,'Occlusion-Light',ratio,ps)
        for p,row in zip(ps,y):
            assert p['side']==side and p['pixels']==side**2
            assert max(p['x'],p['y'])+side<=224
            assert (row==0).sum()==side**2*3
        assert x.min()==1
        assert torch.isfinite(normalize(y)).all()
