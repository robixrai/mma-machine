"""Notebook 10 after blocks 01-03. Place next to ufc_divisions and ufc_final_four.
from ufc_division_check import audit
check_div = audit(pre, F, L, y, paired, I)

Optionally pass four=four to reuse the previous run. No file writes.
The primary test changes control. Opening and closing are separate diagnostics.
check_div.weights has one row per eligible division and date before that date's results.
Each local column comes from a different fit. Never apply the three together.
An example showing the last control coefficient used for each division is
check_div.weights.groupby('division').tail(1)[['date','division','global_Control','local_Control']]
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
import ufc_divisions as dv
import ufc_final_four as ff


def one_weight(x, y, w, j):
    """Fit beta on past division rows, holding every other C30 weight fixed."""
    feature = x[:, j]
    fixed = w[0] + x @ w[1:] - w[j+1] * feature

    # Derivative of logistic loss plus beta squared / 2. Its zero is the minimum.
    def gradient(beta):
        return feature @ (expit(fixed + beta * feature) - y) + beta

    bound = 1 + np.abs(feature).sum()
    return brentq(gradient, -bound, bound)


def audit(pre, F, L, y, paired, I, four=None):
    """Compare three separate changes on the same event dates. Never combine winners."""
    rows = np.flatnonzero(paired)
    start = len(rows) - len(I)
    if (not len(I) or start < 1 or not np.array_equal(rows[start:], I)
            or not pre.index.is_unique or not pre.index.equals(F.index)
            or pre.date.isna().any() or not pre.date.is_monotonic_increasing):
        raise ValueError("Check chronological order and paired fights in blocks 01-03.")
    d = pre.iloc[rows]
    dates = d.date.to_numpy(dtype='datetime64[D]')
    group = d.division.fillna('Unknown').map(dv.division).to_numpy()
    c = F[['control_shrink_30']].iloc[rows].to_numpy(float)
    prices, truth = np.asarray(L, float)[rows], np.asarray(y)[rows]
    if (dates[start-1] >= dates[start] or not np.isin(truth, [0,1]).all()
            or not np.isfinite(prices).all() or np.isinf(c).any()):
        raise ValueError("Check for split dates, nonbinary targets or invalid features.")
    if four is None:
        four = ff.final_four(pre, F, L, y, paired, I)
    saved = four[ff.NAMES].to_numpy(float)
    if not four.index.equals(pre.index[I]) or not ((saved >= 0) & (saved <= 1)).all():
        raise ValueError("Use four from the same data, or omit it.")
    hybrid = four['Hybrid V1'].to_numpy(float)
    base = four['C30'].to_numpy(float)
    heavy = np.isin(group[start:], [ff.HW, ff.LHW])
    np.testing.assert_allclose(hybrid[~heavy], base[~heavy], atol=1e-8, rtol=0)

    # Each column starts at Hybrid V1. The heavy divisions stay exactly as fitted.
    new = np.repeat(hybrid[:, None], 3, axis=1)
    fitted = np.zeros(len(I), bool)
    history = []
    names = ['Open', 'Close', 'Control']
    cuts = np.r_[start, start+1+np.flatnonzero(dates[start+1:] != dates[start:-1]), len(rows)]
    with threadpool_limits(limits=1):
        for left, right in zip(cuts, cuts[1:]):
            today = np.arange(left, right)
            x, z = dv.design(c, prices, np.arange(left), today)
            w = dv.fit(x, truth[:left])
            score = w[0] + z @ w[1:]
            np.testing.assert_allclose(expit(score), base[today-start], atol=1e-7, rtol=0,
                                       err_msg="C30 differs. Rerun without passing four.")
            for g in np.unique(group[today]):
                if g not in dv.DIVISIONS or g in (ff.HW, ff.LHW):
                    continue
                past = np.flatnonzero(group[:left] == g)
                if len(past) < 20 or np.unique(truth[past]).size < 2:
                    continue
                here = group[today] == g
                ix = today[here] - start
                fitted[ix] = True
                weights = dict(date=dates[left], division=g, past=len(past), intercept=w[0])
                for j, name in enumerate(names):
                    beta = one_weight(x[past], truth[past], w, j)
                    weights['global_'+name] = w[j+1]
                    weights['local_'+name] = beta
                    new[ix, j] = expit(score[here] + (beta - w[j+1]) * z[here, j])

                history.append(weights)

    forecasts = pd.DataFrame(new, index=four.index, columns=names)
    forecasts.insert(0, 'Hybrid V1', hybrid)
    forecasts.attrs['schedule'] = 'event'
    t = truth[start:, None]
    p = forecasts.to_numpy()
    credit = np.where(p == .5, .5, (p > .5) == t)
    net = credit[:,1:] - credit[:, :1]
    market = prices[start:,1]  # closing logit, zero means a tie
    close = np.where(market == 0, .5, (market > 0) == t[:,0])
    loss = -np.log(np.clip(np.where(t == 1, p, 1-p), 1e-12, 1))
    scores = pd.DataFrame(dict(correct=credit.sum(0), accuracy=100*credit.mean(0),
                               net=credit.sum(0)-credit[:,0].sum(),
                               Brier=((p-t)**2).mean(0), log_loss=loss.mean(0)),
                          index=forecasts.columns)
    div = pd.Index(group[start:], name='division')
    detail = pd.DataFrame(dict(n=1, local=fitted.astype(int), Hybrid=credit[:,0],
                               Favourite=close, vsFav=credit[:,0]-close,
                               Open=net[:,0], Close=net[:,1], Control=net[:,2],
                               gained=net[:,2].clip(min=0), lost=(-net[:,2]).clip(min=0)), index=div)
    table = detail.groupby(level=0).sum()
    for col in ['Hybrid', 'Favourite']:
        table[col] = 100*table[col]/table.n
    table = table.sort_values('Hybrid')
    years = pre.date.iloc[I].dt.year.to_numpy()
    yearly = {n: pd.DataFrame(dict(division=div, year=years, net=net[:,j]))
              .groupby(['division','year']).net.sum().unstack() for j,n in enumerate(names)}
    print(f"{len(I):,} fights through {d.date.max():%Y-%m-%d}. Each change keeps HW and LHW fixed.")
    print(scores.round(6).to_string())
    print("\nHybrid and Favourite are percentages. vsFav is Hybrid minus favourite in picks.")
    print("Open, Close and Control are net picks vs Hybrid. Gained and lost refer to Control.")
    print("local counts fights with a new weight. Zero means unchanged.")
    print(table.round(2).to_string())
    print("\nControl vs Hybrid by year, net picks")
    print(yearly['Control'].reindex(table.index[table.local > 0]).to_string())
    return SimpleNamespace(summary=scores, divisions=table, yearly=yearly,
                           forecasts=forecasts, weights=pd.DataFrame(history))
