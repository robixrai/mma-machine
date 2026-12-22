"""Notebook 11. Compare division effects on C30, with earlier dates only.
    from ufc_pooling import run
    pool = run(data, root, r)
    print(pool.scores.round(5))
Requires ufc_divisions.py. The earlier result r is optional. No writes or caches.
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import ufc_divisions as dv

TERMS = ['Intercept', 'Open', 'Close', 'Control']


def partial(x, y, division, scale, control_only=False):
    """Each row uses the global weights and one division's adjustments.
    x contains the two price logits and standardised C30. dv.fit adds the
    unpenalised global intercept. Each division also gets a local intercept
    in the primary model. The diagnostic only varies the control slope.
    """
    z = x[:, -1:] if control_only else np.c_[np.ones(len(x)), x]
    # Interaction columns are zero outside their own division.
    blocks = division[:, :, None] * z[:, None, :]
    extended = np.column_stack([x, scale * blocks.reshape(len(x), -1)])
    w = dv.fit(extended, y)
    # With unit L2 penalty on fitted coefficients, delta = scale * local
    # has penalty sum(delta**2) / (2 * scale**2).
    shared = w[:4]
    delta = np.zeros((len(dv.DIVISIONS), 4))
    delta[:, -z.shape[1]:] = scale * w[4:].reshape(len(dv.DIVISIONS), -1)
    return shared, delta


def run(data, root=None, r=None, scale=.10):
    """Primary test: Partial. Keep the shrinkage fixed across dates and divisions.
    Smaller scale gives stronger sharing. No title features or outcome-based routing.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be positive and finite.')
    d = dv.prepare(data, root)
    prices = logit(d[['A_open_prob','A_close_prob']].to_numpy(float))
    stats = d[['C30']].to_numpy(float)
    y = d.y.to_numpy(int)
    dates = d.date.to_numpy(dtype='datetime64[D]')
    start = dates.searchsorted(np.datetime64('2022-01-01'))
    if (start == len(d) or len(np.unique(y[:start])) < 2 or np.isnat(dates).any()
            or not np.isfinite(prices).all() or np.isinf(stats).any()):
        raise ValueError('Check paired prices, C30 and data before and after 1 Jan 2022.')
    groups = d.division.to_numpy()[:,None] == np.array(dv.DIVISIONS)[None,:]
    cuts = np.r_[start, start+1+np.flatnonzero(dates[start+1:] != dates[start:-1]), len(d)]
    test = d.iloc[start:]
    pred = np.empty((len(test),3))
    print(f'{len(cuts)-1} dates | scale {scale:g} | one numerical thread', flush=True)
    with threadpool_limits(limits=1):
        for step,(left,right) in enumerate(zip(cuts,cuts[1:]),1):
            today = np.arange(left,right)
            # Training medians and SDs use all past divisions on the same scale.
            x,z = dv.design(stats,prices,np.arange(left),today)
            z = np.c_[np.ones(len(z)), z]
            p = pred[left-start:right-start]
            p[:,0] = expit(z @ dv.fit(x,y[:left]))
            for j,control_only in [(1,True),(2,False)]:
                shared,delta = partial(x,y[:left],groups[:left],scale,control_only)
                weights = shared + groups[today] @ delta
                p[:,j] = expit((z*weights).sum(axis=1))
            # Retain the exact reference forecast outside the 11 divisions.
            outside = ~groups[today].any(axis=1)
            p[outside,1:] = p[outside,:1]
            if step%50==0:
                print(f'{step}/{len(cuts)-1}',flush=True)

    if not np.isfinite(pred).all():
        raise ValueError('Invalid probabilities.')
    probs = pd.DataFrame(pred,index=test.index,columns=['C30','Control slope','Partial'])
    if r is not None:
        old = r.forecasts
        if not old.index.equals(test.index) or not old[['date','division','y']].equals(test[['date','division','y']]):
            raise ValueError('r is from a different run. Use the same data or omit r.')
        np.testing.assert_allclose(old.C30,probs.C30,atol=1e-7,rtol=0,
                                   err_msg='Check the C30 baseline and data before comparing.')
        probs['Div C30'] = old['Div C30']
    # These coefficients are from immediately BEFORE the last scored date.
    weights = pd.DataFrame(shared+delta,index=dv.DIVISIONS,columns=TERMS)
    weights.loc['Shared in Partial'] = shared
    print(f'{len(test):,} bouts through {test.date.max().date()} | '
          f'{(~groups[start:].any(axis=1)).sum()} outside the 11 divisions')
    return report(test,probs,weights)


def report(test,p,w):
    y = test.y
    credit = p.gt(.5).eq(y,axis=0).astype(float).mask(p.eq(.5),.5)
    changes = credit.sub(credit.C30,axis=0)
    scores = pd.DataFrame({'correct':credit.sum(),'gain':changes.clip(lower=0).sum(),
                           'lost':(-changes).clip(lower=0).sum(),'net':changes.sum()})
    for year in (2022,2024,2026):
        scores[f'Acc{year}+'] = 100*credit[test.date.dt.year>=year].mean()
    scores['Brier'] = p.sub(y,axis=0).pow(2).mean()
    q = p.clip(1e-12,1-1e-12)
    scores['LogLoss'] = -(np.log(q).mul(y,axis=0)+np.log1p(-q).mul(1-y,axis=0)).mean()

    def net_by(group):
        table = changes.drop(columns='C30').groupby(group).sum()
        table.insert(0,'fights',y.groupby(group).size())
        return table

    # Paired bootstrap of whole dates. Descriptive only, conditional on the
    # existing forecasts. It cannot undo prior experimentation on these fights.
    block = changes.Partial.groupby(test.date).agg(['sum','size']).to_numpy()
    rng = np.random.default_rng(11)
    draws = rng.integers(len(block),size=(4000,len(block)))
    wins,counts = block[draws].sum(axis=1).T
    low,high = np.percentile(100*wins/counts,[2.5,97.5])
    print(f'Partial vs C30 {100*changes.Partial.mean():+.3f} percentage points | '
          f'95% date bootstrap interval [{low:+.3f}, {high:+.3f}]')
    print('Group tables show net correct picks vs C30. Weights precede the last scored date.')
    return SimpleNamespace(scores=scores,by_year=net_by(test.date.dt.year),
        by_division=net_by(test.division),weights=w,forecasts=p,interval=(low,high))
