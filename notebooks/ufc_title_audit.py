"""Notebook 11 companion. Run audit = check(data, r, root) after dv.compare.
Keep tournament bouts in the ordinary models. Exclude their title flags at
every date, including pre-2022, and replay only the title forecasts.
No files are written. Uses the existing 2022+ scorecard for ordinary fights.
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import ufc_divisions as dv

BASES = ('C30', 'Div C30', 'Div full')


def check(data, r, root=None, title_C=.03, min_past=20):
    """Use the same title_C and min_past as the original division run."""
    d = dv.prepare(data, root)
    f = r.forecasts.copy()
    if not np.isfinite(title_C) or title_C <= 0 or min_past < 2:
        raise ValueError('Check title_C and min_past.')
    start = int((d.date < '2022-01-01').sum())
    if not d.index[start:].equals(f.index):
        raise ValueError('The input rows differ from r. Reload the original data.')
    for c in ('date','y','division','title'):
        if not d[c].iloc[start:].equals(f[c]):
            raise ValueError('The original forecasts differ on '+c)
    # Match division text, never infer a title from scheduled or actual rounds.
    tournament = d.raw_division.fillna('').str.contains(
        r'(?i)\btournament|\broad\s+to\s+ufc\b|\bultimate\s+fighter\b|\btuf\b')
    removed = d.title & tournament
    ordinary = f[list(BASES)].copy()
    new = ordinary.copy()
    eligible = d.title & ~tournament & d.division.ne(dv.OTHER)
    use = eligible.loc[f.index] & f.used_division
    names = list(r.weights.index.unique('feature'))[3:]
    if not names or names[0] != 'C30':
        raise ValueError('Check r.weights or rerun the original division experiment.')
    stats = d[names].to_numpy(float)
    prices = logit(d[['A_open_prob','A_close_prob']].to_numpy(float))
    y, div = d.y.to_numpy(int), d.division.to_numpy()
    history = {m:[] for m in BASES}
    dates = d.date.to_numpy(dtype='datetime64[D]')
    valid = np.flatnonzero(eligible.to_numpy())
    cuts = np.r_[0,1 + np.flatnonzero(np.diff(dates[valid]).astype(int)),len(valid)]
    seen = []
    with threadpool_limits(limits=1):
        for lo,hi in zip(cuts,cuts[1:]):
            if lo == hi:
                continue
            rows = valid[lo:hi]
            past = np.arange(dates.searchsorted(dates[rows[0]]))
            pending = {m:[] for m in BASES}
            for group in np.unique(div[rows]):
                today = rows[div[rows]==group]
                local = past[div[past]==group]
                if len(local)<min_past or np.unique(y[local]).size<2:
                    continue
                if today[0]>=start:
                    seen.extend(d.index[today])
                for m in BASES:
                    train = past if m=='C30' else local
                    raw = stats if m=='Div full' else stats[:,:1]
                    x,z = dv.design(raw,prices,train,today)
                    z = np.c_[np.ones(len(today)),z]
                    base = z @ dv.fit(x,y[train])
                    if today[0]>=start:
                        ids = d.index[today]
                        np.testing.assert_allclose(expit(base),ordinary.loc[ids,m],
                            rtol=0,atol=1e-7,err_msg='Base forecasts differ. Check data and settings.')
                        delta = dv.correction(history[m],z.shape[1],title_C)
                        new.loc[ids,m] = expit(base + z @ delta)
                    pending[m].extend(zip(z,base,y[today]))
            # No current-day result can influence another prediction on the same day.
            for m in BASES:
                history[m].extend(pending[m])
    if set(seen)!=set(f.index[use]):
        raise ValueError('Division eligibility changed. Check min_past.')
    def credit(p):
        return (p>.5).eq(f.y).astype(float).mask(p.eq(.5),.5)
    ref = credit(ordinary.C30)
    scores, picks = {}, {}
    for m in BASES:
        base_credit = credit(ordinary[m])
        for label,p in [(m,ordinary[m]),(m+' + T',new[m])]:
            picks[label] = p
            c = credit(p)
            diff = c-base_credit
            scores[label] = dict(title_correct=c[use].sum(),title_pct=100*c[use].mean(),
                gained=diff.clip(lower=0).sum(),lost=(-diff).clip(lower=0).sum(),
                all_correct=c.sum(),vsC30=(c-ref).sum(),accuracy_pct=100*c.mean(),
                brier=((p-f.y)**2).mean())
    f['tournament'] = tournament.loc[f.index]
    f['original_gain'] = credit(f['Div full + T'])-credit(f['Div full'])
    f['revised_gain'] = credit(new['Div full'])-credit(f['Div full'])
    cols = ['date','A','B','division','tournament','original_gain','revised_gain']
    flips = f.loc[f.original_gain.ne(0) | f.revised_gain.ne(0),cols]
    removed_rows = d.loc[removed,['date','A','B','raw_division','rounds']]
    print(f'Tournament flags excluded before 2022 {removed.iloc[:start].sum()} | '
          f'since 2022 {removed.iloc[start:].sum()}')
    print(f'Scored title rows {use.sum()} | all scored fights {len(f)} | '
          f'eligible title forecasts in rebuilt history {len(history["C30"])}')
    print('Gained and lost compare each + T with its own base. vsC30 counts picks across all fights.')
    return SimpleNamespace(scores=pd.DataFrame(scores).T,flips=flips,removed=removed_rows,
        forecasts=pd.DataFrame(picks),title_mask=use)
