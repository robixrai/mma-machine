"""Final division comparison. Put beside ufc_divisions.py in notebooks.
In Notebook 10 after blocks 01-05:
    from ufc_final_four import final_four, compare_blocks
    four = final_four(pre, F, L, y, paired, I)
    four_table = report(four, ref="C30")

After defining the functions in 27 and 28 with their run switches off:
    combined, method_probs = compare_blocks(four, monotone_study, method_models)
    all_table = report(combined, ref="C30")

The helper itself writes nothing. Notebook 10's run() keeps its normal cache policy.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits
import ufc_divisions as dv

HW, LHW = 'Heavyweight', 'Light Heavyweight'
NAMES = ['C30', 'HW only', 'Hybrid V1', 'Local control']


def control_weight(x, y, global_w):
    """Hold the global intercept and both odds weights fixed.
    Minimise sum of logistic losses + b**2/2 using only this division.
    The derivative is increasing, so its unique zero gives the fitted b.
    """
    offset = global_w[0] + x[:, :2] @ global_w[1:3]
    control = x[:, 2]
    def gradient(b):
        return control @ (expit(offset + b*control) - y) + b
    bound = 1 + np.abs(control).sum()
    return brentq(gradient, -bound, bound)


def final_four(pre, F, L, y, paired, I):
    """One forecast per paired-price fight on Notebook 10's exact scoring dates."""
    if not (pre.index.is_unique and pre.index.equals(F.index)
            and pre.date.notna().all() and pre.date.is_monotonic_increasing):
        raise ValueError('Reload blocks 01-05. Check bout alignment and dates.')
    rows = np.flatnonzero(paired)
    if not len(I) or len(rows) <= len(I) or not np.array_equal(rows[-len(I):], I):
        raise ValueError('Expected the complete scored suffix of the paired fights.')
    start = len(rows) - len(I)
    dates = pre.date.iloc[rows].to_numpy(dtype='datetime64[D]')
    labels = np.asarray(y)[rows]
    odds = np.asarray(L,dtype=float)[rows]
    c = F[['control_shrink_30']].iloc[rows].to_numpy(float)
    div = pre.division.iloc[rows].fillna('Unknown').map(dv.division).to_numpy()
    if (dates[start-1] >= dates[start] or np.unique(labels[:start]).size!=2 or
            not np.isin(labels,[0,1]).all() or not np.isfinite(odds).all() or np.isinf(c).any()):
        raise ValueError('Check training dates, targets and pre-fight inputs.')
    cuts = np.r_[start, start+1+np.flatnonzero(dates[start+1:] != dates[start:-1]),len(rows)]
    result = np.empty((len(I),len(NAMES)))
    print(f'{len(cuts)-1} prediction dates | one thread | C30 outside HW and LHW')
    with threadpool_limits(limits=1):
        for left,right in zip(cuts,cuts[1:]):
            train, today = np.arange(left), np.arange(left,right)
            x,z = dv.design(c,odds,train,today)
            w = dv.fit(x,labels[train])
            p = result[left-start:right-start]
            p[:] = expit(w[0]+z@w[1:])[:,None]
            for group in (HW,LHW):
                which = div[today]==group
                if not which.any():
                    continue
                prior = div[train]==group
                local = train[prior]
                if len(local)<20 or np.unique(labels[local]).size<2:
                    continue  # Same C30 fallback as the independent division run.

                # Independent models use within-division preprocessing, as in 11.
                a,b = dv.design(c,odds,local,today[which])
                v = dv.fit(a,labels[local])
                p[which,2] = expit(v[0]+b@v[1:])
                if group==HW:
                    p[which,1] = p[which,2]

                # Fourth model uses common units and a separately fitted slope.
                slope = control_weight(x[prior],labels[local],w)
                p[which,3] = expit(w[0]+z[which,:2]@w[1:3]+slope*z[which,2])

    if not np.isfinite(result).all():
        raise ValueError('Missing predictions.')
    out = pd.DataFrame(result,index=pre.index[I],columns=NAMES)
    out.attrs['schedule'] = 'event'
    return out


def compare_blocks(four, monotone_study, method_models):
    """Notebook 10 blocks 27 and 28. Align by bout ID and keep one odds baseline."""
    print('27 | Fitting three boosting models at each event date',flush=True)
    trees = monotone_study('event')
    print('28 | Fitting the binary and two finish-method alternatives',flush=True)
    methods,joint = method_models('event')
    for table in (trees,methods,joint):
        if not four.index.equals(table.index) or not four.index.is_unique:
            raise ValueError('Recheck the prediction dates and bout IDs.')
    np.testing.assert_allclose(trees['Hybrid V1'], four['Hybrid V1'], atol=1e-8, rtol=0)
    np.testing.assert_allclose(joint.sum(axis=1), 1, atol=1e-8, rtol=0)
    combined = pd.concat([four, trees.drop(columns='Hybrid V1'),
                          methods.drop(columns='Hybrid V1')], axis=1)
    combined.attrs['schedule'] = 'event'
    return combined,joint


def pick_table(forecasts, labels, odds):
    """One top pick per bout/model. Market ties are a separate group.
    share_pct is among actual picks. A 50% model forecast is a no-pick.
    For personal picks, supply a column coded 1 for A or 0 for B by bout ID.
    """
    if not forecasts.columns.is_unique or any(not frame.index.is_unique for frame in
                                              (forecasts,labels,odds)):
        raise ValueError('Expected unique model names and unique bout IDs.')
    ix = forecasts.index
    y = pd.to_numeric(labels.loc[ix,'target_A_win']).to_numpy(float)
    close = odds.loc[ix,['A_close_prob','B_close_prob']].to_numpy(float)
    if (not np.isin(y,[0,1]).all() or not ((close>0)&(close<1)).all()
            or not np.allclose(close.sum(axis=1),1,atol=.001,rtol=0)):
        raise ValueError('Check binary winners and both closing probabilities.')
    gap = close[:,0]-close[:,1]
    even = np.abs(gap)<=1e-12
    rows = []
    for model in forecasts:
        p = forecasts[model].to_numpy(float)
        if not ((p>=0)&(p<=1)).all():
            raise ValueError('Missing or invalid forecasts in '+model)
        pick_a = p>.5
        picked = p!=.5
        win = pick_a==(y==1)
        favourite = pick_a==(gap>0)
        groups = {'Favourite':picked & ~even & favourite,
                  'Underdog':picked & ~even & ~favourite,
                  'Even market':picked & even}
        for kind,mask in groups.items():
            n,w = int(mask.sum()),int(win[mask].sum())
            rows.append([model,kind,n,100*n/picked.sum() if picked.any() else np.nan,
                         w,n-w,100*w/n if n else np.nan,100*(n-w)/n if n else np.nan])
        if (~picked).any():
            rows.append([model,'No pick',int((~picked).sum())]+[np.nan]*5)
    cols = ['model','group','n','share_pct','wins','losses','win_pct','loss_pct']
    return pd.DataFrame(rows,columns=cols).set_index(['model','group'])


def picks_11(data,r):
    """Immediate breakdown in Notebook 11. No file reads or model fitting."""
    f = r.forecasts
    d = data.loc[f.index]
    if not d[['date','y']].equals(f[['date','y']]):
        raise ValueError('Use the same data as the division experiment.')
    hw = f.division.eq(HW)
    heavy = hw | f.division.eq(LHW)
    picks = f[['C30']].copy()
    picks['HW only'] = f.C30.where(~hw,f['Div C30'])
    picks['Hybrid V1'] = f.C30.where(~heavy,f['Div C30'])
    return pick_table(picks,f.rename(columns={'y':'target_A_win'}),d)
