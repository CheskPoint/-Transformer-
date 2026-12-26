import numpy as np
from src.selective import decide, metrics, calibration, search, temperature, probabilities


def test_rules():
    args = np.array([.8,.99,.79,.99,.99]),np.array([.7,.99,.9,.69,.9]),np.array([1,0,1,1,1],bool),.8,.7
    for i, expected in enumerate([[2]*5,[2,2,0,2,2],[2,2,1,0,2],[2,1,1,0,2],[2,1,1,0,2]]):
        assert decide('S'+str(i),*args).tolist()==expected


def test_empty():
    a = np.zeros(3,int)
    pred = (a,a,a,a,a==0)
    y = np.zeros((3,2))
    r = metrics(pred,y,a)
    assert r['risk'] is r['fine_acc'] is r['coarse_acc'] is None
    assert metrics(pred,y,a+2)['coarse_acc'] is None
    rows,choice = search('S4',pred,y)
    assert len(rows)==100 and choice==dict(tf=.5,tc=.5,met=False)


def test_calibration():
    z = np.eye(2)*2
    y = np.arange(2)
    assert 0 < temperature(z,y) < 1
    m,b = calibration(np.array([[1.,0],[.5,.5]]),y)
    assert m['ece']==m['brier']==.25 and b[-1]['n']==1
    p,c = probabilities(np.zeros((2,81)),np.arange(81)%43,2.)
    assert np.allclose(c[:,0],p[:,0]+p[:,43])

def test_feasible():
    a = np.zeros(60,int)
    pred = a,a,np.repeat([.9,.4],30),a+.9,a==0
    _,choice = search('S4',pred,np.zeros((60,2)))
    assert choice==dict(tf=.5,tc=.5,met=True)
