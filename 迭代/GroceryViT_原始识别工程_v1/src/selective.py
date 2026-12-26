"""Pure decision and validation-only operating point selection."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax

GRID = [i/100 for i in range(50, 96, 5)]
STRATEGIES = ('S0','S1','S2','S3','S4')


def temperature(z, y):
    def loss(t):
        return -log_softmax(z/t, axis=1)[np.arange(len(y)), y].mean()
    opt = minimize_scalar(loss, bounds=(.05, 20), method='bounded')
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError('temperature fit failed')
    return float(opt.x)


def probabilities(z, parent, tf=1., tc=None):
    fine = softmax(z[:, :81]/tf, axis=1)
    if z.shape[1] == 81:
        coarse = np.zeros((len(z), 43))
        for i, c in enumerate(parent):
            coarse[:, c] += fine[:, i]
    else:
        coarse = softmax(z[:, 81:]/(tc or 1.), axis=1)
    return fine, coarse


def predict(p, parent):
    f, c = [x.argmax(1) for x in p]
    return f, c, p[0].max(1), p[1].max(1), parent[f] == c


def decide(strategy, pf, pc, consistent, tf=None, tc=None):
    """2 fine, 1 coarse only, 0 不确定，建议重新拍摄."""
    if strategy == 'S0':
        return np.full(len(pf), 2)
    if strategy == 'S1':
        return np.where(pf >= tf, 2, 0)
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    ok = pf >= tf
    if strategy != 'S2':
        ok = ok & consistent
    return np.where(pc >= tc, np.where(ok, 2, 1), 0)


def metrics(pred, y, d):
    f,c,_,_,same = pred
    n = len(d)
    nr,nc,nf = map(int, np.bincount(d, minlength=3))
    assert nf+nc+nr == n
    a = int(((d == 2) & (f == y[:,0])).sum())
    b = int(((d == 1) & (c == y[:,1])).sum())
    errors = nf+nc-a-b
    return dict(n_f=nf,n_c=nc,n_reject=nr,correct_f=a,correct_c=b,
                fine_rate=nf/n,coarse_rate=nc/n,reject_rate=nr/n,coverage=(nf+nc)/n,
                fine_acc=a/nf if nf else None, coarse_acc=b/nc if nc else None,
                error_rate=errors/n,risk=errors/(nf+nc) if nf+nc else None,
                consistency=float(same.mean()),correct_rate=(a+b)/n)


def search(s, pred, y):
    rows = []
    for tf in ([None] if s=='S0' else GRID):
        for tc in (GRID if s in STRATEGIES[2:] else [None]):
            m = metrics(pred,y,decide(s,*pred[2:],tf,tc))
            ok = all(m['n_'+k]>=30 and m['fine_acc' if k=='f' else 'coarse_acc']>=.95
                     for k in ('fc' if tc else 'f'))
            rows.append(dict(tf=tf,tc=tc,met=ok if tf else None,**m))
    feasible = [r for r in rows if r['met']]
    # Stable first maximum, ascending (tf,tc).
    key = (lambda r:(r['coverage'],r['fine_rate'])) if feasible else (
        lambda r:(r['correct_rate'],-r['error_rate']))
    chosen = max(feasible or rows,key=key)
    for r in rows:
        r['selected'] = r is chosen
    return rows, {k:chosen[k] for k in ('tf','tc','met')}


def calibration(p,y):
    conf = p.max(1)
    hits = p.argmax(1)==y
    bins = np.minimum((conf*15).astype(int),14)
    rows = []
    ece = 0.
    for i in range(15):
        mask = bins==i
        acc = hits[mask].mean() if mask.any() else None
        avg = conf[mask].mean() if mask.any() else None
        if mask.any():
            ece += mask.mean()*abs(acc-avg)
        rows.append(dict(bin=i,n=int(mask.sum()),accuracy=acc,confidence=avg))
    return dict(nll=-np.log(p[np.arange(len(y)),y]).mean(),ece=ece,
                brier=((p-np.eye(p.shape[1])[y])**2).sum(1).mean()),rows
