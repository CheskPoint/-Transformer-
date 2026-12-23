"""Check all validation choices and stationarity of fitted inverse temperatures."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scripts.p5_lock import LOCK, ROOT, read, validation, Path


def main():
    assert __debug__
    grid = pd.read_csv(ROOT/'search.csv')
    checks = []
    for run in read(LOCK)['runs']:
        m,s = run['model'],run['seed']
        _,z,y = validation(Path(run['directory']))
        for i,t in enumerate(run['temperature']):
            if t is None:
                continue
            x = z[:,81:] if i else z[:,:81]
            # NLL is convex in inverse temperature. Derivative = E[z] - z_true.
            grad = ((softmax(x/t,axis=1)*x).sum(1)-x[np.arange(len(y)),y[:,i]]).mean()
            assert abs(grad)<1e-5 and .05<t<20
            checks.append(abs(grad))
        for strategy,ch in run['choices'].items():
            sub = grid[(grid.model==m)&(grid.seed==s)&(grid.strategy==strategy)]
            assert len(sub)=={'S0':1,'S1':10}.get(strategy,100)
            assert np.allclose(sub.fine_rate+sub.coarse_rate+sub.reject_rate,1)
            valid = (sub.n_f>=30)&(100*sub.correct_f>=95*sub.n_f)
            if strategy not in ('S0','S1'):
                valid &= (sub.n_c>=30)&(100*sub.correct_c>=95*sub.n_c)
            if strategy!='S0':
                assert np.array_equal(valid,sub.met) and valid.any()==ch['met']
            if valid.any():
                chosen = sub[valid].sort_values(['n_reject','n_f','tf','tc'],ascending=[True,False,True,True])
            else:
                good = sub.correct_f+sub.correct_c
                chosen = sub.assign(good=good,bad=296-sub.n_reject-good).sort_values(
                    ['good','bad','tf','tc'],ascending=[False,True,True,True])
            row = chosen.iloc[0]
            assert row.selected and sub.selected.sum()==1
            for k in ('tf','tc'):
                assert (pd.isna(row[k]) and ch[k] is None) or ch[k]==row[k]
    print('Validation checks:',len(grid),'candidates, 75 choices,',len(checks),'temperatures')
    print('Max absolute NLL gradient in inverse temperature:',max(checks))
    print('Feasible selections by strategy (S0 exempt)')
    print(grid[grid.selected & (grid.strategy!='S0')].groupby('strategy').met.sum())


if __name__=='__main__':
    main()
