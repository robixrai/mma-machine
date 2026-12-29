"""Save and use Hybrid V1. Put beside ufc_divisions.py. In Notebook 10 after blocks 01-05:
    from save_hybrid_v1 import save_model, predict
    save_model(pre, F, L, y, paired)
"""
from pathlib import Path
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import ufc_divisions as dv
from ufc_final_four import final_four, HW, LHW

FOLDER = Path('../models') if Path('../models').is_dir() else Path('models')
PATH = FOLDER / 'hybrid_v1.npz'


def _forecast(m, key, control, odds):
    """Preprocess new fights exactly as dv.design did at training time."""
    n, k = len(m[key+'_y']), len(control)
    c = np.vstack([m[key+'_c'], control])
    o = np.vstack([m[key+'_odds'], odds])
    _, z = dv.design(c, o, np.arange(n), np.arange(n, n+k))
    w = m[key+'_w']
    return expit(w[0] + z @ w[1:])


def predict(control, odds, division, path=PATH):
    """control: control_shrink_30 per fight. odds: rows built the same way as L.
    Returns the chance that fighter A wins."""
    control = np.asarray(control, float).reshape(-1, 1)
    odds = np.atleast_2d(np.asarray(odds, float))
    division = [dv.division(d) for d in np.atleast_1d(division)]
    with np.load(path) as m, threadpool_limits(limits=1):
        p = _forecast(m, 'global', control, odds)
        for key, name in (('hw', HW), ('lhw', LHW)):
            which = np.array([d == name for d in division])
            if which.any() and key+'_w' in m:
                p[which] = _forecast(m, key, control[which], odds[which])
    return p


def save_model(pre, F, L, y, paired):
    rows = np.flatnonzero(paired)
    c = F[['control_shrink_30']].iloc[rows].to_numpy(float)
    odds = np.asarray(L, float)[rows]
    labels = np.asarray(y, float)[rows]
    div = pre.division.iloc[rows].fillna('Unknown').map(dv.division).to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Only completed fights with a winner can be used.')

    save = {'trained_through': str(pre.date.iloc[rows].max().date()),
            'odds_columns': np.array([str(x) for x in getattr(L, 'columns', [])])}
    groups = {'global': np.ones(len(rows), bool), 'hw': div == HW, 'lhw': div == LHW}
    with threadpool_limits(limits=1):
        for key, mask in groups.items():
            i = np.flatnonzero(mask)
            if key != 'global' and (len(i) < 20 or np.unique(labels[i]).size < 2):
                continue                      # falls back to the global model
            x, _ = dv.design(c, odds, i, i)
            w = dv.fit(x, labels[i])
            save.update({key+'_w': w, key+'_c': c[i], key+'_odds': odds[i], key+'_y': labels[i]})
            print(f'{key}: {len(i)} fights, weights {np.round(w, 5)}')
    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PATH, **save)

    # Check: a model saved before the last event must reproduce final_four on it
    dates = pre.date.iloc[rows].to_numpy(dtype='datetime64[D]')
    last = np.flatnonzero(dates == dates[-1])
    official = final_four(pre, F, L, y, paired, rows[last])['Hybrid V1'].to_numpy()
    earlier = np.zeros(len(pre), bool)
    earlier[rows[:last[0]]] = True
    real = PATH
    try:
        globals()['PATH'] = real.with_name('_check.npz')
        if not earlier.all() and dates[-1] != dates[0]:
            _check(pre, F, L, y, earlier, rows[last], official, div[last], PATH)
    finally:
        PATH.unlink(missing_ok=True)
        globals()['PATH'] = real
    print('Saved', real.resolve(), '| trained through', save['trained_through'])


def _check(pre, F, L, y, earlier, I, official, division, path):
    rows = np.flatnonzero(earlier)
    c = F[['control_shrink_30']].to_numpy(float)
    odds = np.asarray(L, float)
    labels = np.asarray(y, float)
    div = pre.division.fillna('Unknown').map(dv.division).to_numpy()
    save = {}
    with threadpool_limits(limits=1):
        for key, name in (('global', None), ('hw', HW), ('lhw', LHW)):
            i = rows if name is None else rows[div[rows] == name]
            if name and (len(i) < 20 or np.unique(labels[i]).size < 2):
                continue
            x, _ = dv.design(c, odds, i, i)
            save.update({key+'_w': dv.fit(x, labels[i]), key+'_c': c[i],
                         key+'_odds': odds[i], key+'_y': labels[i]})
    np.savez(path, **save)
    got = predict(c[I], odds[I], pre.division.iloc[I].fillna('Unknown'), path)
    np.testing.assert_allclose(got, official, atol=1e-8, rtol=0)
    print('Check passed: saved-model predictions match final_four.')
