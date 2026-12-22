"""Phase 3. Put this module in mma-machine/notebooks. No checkpoint files or automatic exports.

    import ufc_advantages as u
    data = u.load()
    scores, picks = u.compare(data, control="C30", pairs=True, agreement=True)
    print(scores.round(5).to_string())

Every recipe includes the opening and closing probability logits. The scoring dates
are exploratory. Use quoted prices only if available by the intended prediction time.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from unicodedata import normalize
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def advantages(a, b, td_weight=4):
    """Positive means a has the proposed advantage. Every formula must reverse on swap."""
    minutes = np.minimum(a.prior_core_minutes, b.prior_core_minutes)
    trust = minutes / (minutes + 30)

    def attack(x, y):
        # One directional score per area. Use only the two pre-fight records.
        strike = np.sqrt(x.sig_landed_min * y.sig_absorbed_min)
        grapple = x.td_landed_15 * (1 - y.td_defence) * (1 + np.log1p(x.sub_attempts_15))
        # KO and submission history use observed bouts only, with 5 pseudo-bouts at 10%.
        def rate(count, n):
            return (count + 0.5) / (n + 5)
        finish = (rate(x.ko_w, x.seen) * rate(y.ko_l, y.seen)
                  + rate(x.sub_w, x.seen) * rate(y.sub_l, y.seen))
        avg_time = x.prior_core_minutes / x.prior_core_fights.replace(0, np.nan)
        pace = x.sig_landed_min + td_weight * x.td_landed_15 / 15
        work = pace * np.sqrt(avg_time.clip(upper=15) / 15)
        late = (x.late_w + 1) / (x.late + 2)  # wins in bouts reaching round 3
        return pd.DataFrame(dict(Strike=strike, Grapple=grapple, Finish=finish,
                                 Work=work, Late=late, Strong=x.strong, Ranked=x.ranked))

    f = attack(a, b) - attack(b, a)
    for col in ['Strike', 'Grapple', 'Work']:
        f[col] *= trust
    f = f.fillna(0.)  # no comparison when either side lacks the required statistic
    for k in [10, 30]:
        # Preserve notebook 10's exact computation and its training-only imputation.
        f[f'C{k}'] = (a.control_share - b.control_share) * minutes / (minutes + k)
    return f


def rank_pairs(path, pre):
    """Link by exact date and both normalized names. Never guess a partial match."""
    def name(x):
        if pd.isna(x):
            return ''
        return ''.join(c for c in normalize('NFKD', str(x).casefold()) if c.isalnum())
    ranks = {}
    if path.is_file():
        cols = ['date', 'R_fighter', 'B_fighter', 'R_match_weightclass_rank',
                'B_match_weightclass_rank']
        raw = pd.read_csv(path, usecols=lambda c: c in cols, dtype='string')
        if set(cols) <= set(raw):
            raw = raw[cols].dropna(subset=cols[:3]).copy()
            raw['date'] = pd.to_datetime(raw.date, format='mixed', errors='coerce').dt.normalize()
            for col in cols[3:]:
                raw[col] = pd.to_numeric(raw[col], errors='coerce').isin(range(1, 16))
            for d, r, b, rr, br in raw.itertuples(index=False, name=None):
                u, v = name(r), name(b)
                if u and v and u != v and pd.notna(d):
                    for key, val in [((d,u,v),(rr,br)), ((d,v,u),(br,rr))]:
                        ranks[key] = None if key in ranks else val
    pairs = [ranks.get((d, name(u), name(v))) for d,u,v in zip(pre.date, pre.A, pre.B)]
    linked = np.array([p is not None for p in pairs])
    flags = np.array([p or (False,False) for p in pairs], dtype=bool)
    if flags.any():
        print(f'Master linked {linked.sum():,}/{len(pre):,}. Recorded 1–15 entries {flags.sum():,}. '
              f'Last recorded rank {pre.date[flags.any(axis=1)].max().date()}.')
    else:
        print('Ranked skipped. No matched 1–15 ranks. Strong uses earlier opponent Elo.')
    return flags


def load(root=None, td_weight=4, elo_cut=1600, ranks=True):
    """Return the priced rows and signed features. Build histories BEFORE filtering on odds."""
    if not np.isfinite(td_weight) or td_weight < 0 or not np.isfinite(elo_cut):
        raise ValueError('Check td_weight and elo_cut.')
    here = Path(root or Path.cwd()).resolve()
    folder = next((p / 'data' for p in (here, *here.parents)
                   if (p / 'data/processed/ufc_prefight.csv').exists()), None)
    if folder is None:
        raise FileNotFoundError('Pass the mma-machine project directory to load().')
    def read(stem):
        x = pd.read_csv(folder / 'processed' / f'ufc_{stem}.csv', dtype='string')
        x['bout_id'] = x.bout_id.str.strip()
        if x.bout_id.isna().any() or x.bout_id.eq('').any() or x.bout_id.duplicated().any():
            raise ValueError(f'Check bout_id in {stem}.')
        return x.set_index('bout_id')

    pre = read('prefight')
    pre['date'] = pd.to_datetime(pre.date, format='%Y-%m-%d', errors='raise')
    if pre.date.isna().any() or pre[['A_id', 'B_id']].isna().any().any() or pre.A_id.eq(pre.B_id).any():
        raise ValueError('Check dates and fighter IDs.')
    pre = pre[pre.date < '2027-01-01'].sort_values(['date', 'bout_id'])
    lab, odds = (read(s).reindex(pre.index) for s in ('labels', 'odds'))
    y = pd.to_numeric(lab.target_A_win)
    if not y.isin([0, 1]).all():
        raise ValueError('Missing or invalid A-win target.')
    method = lab.finish_group.fillna('other').str.lower()
    late = pd.to_numeric(lab.round_end, errors='coerce').ge(3).fillna(False)
    flags = rank_pairs(folder / 'raw/ufc-master.csv', pre) if ranks else np.zeros((len(pre), 2), bool)
    cols = ('prior_core_minutes prior_core_fights control_share sig_landed_min sig_absorbed_min '
            'td_landed_15 td_defence sub_attempts_15 prior_elo').split()
    sides = [pre[[s + '_' + c for c in cols]].set_axis(cols, axis=1).astype(float) for s in 'AB']
    people = pre[['A_id', 'B_id']].to_numpy()
    elo = np.column_stack([x.prior_elo for x in sides])
    if not np.isfinite(elo).all():
        raise ValueError('Missing prior Elo.')
    # Snapshot both sides for an entire date before processing any result from that date.
    counts = defaultdict(lambda: np.zeros(7))
    strong, ranked = defaultdict(set), defaultdict(set)
    histories = np.empty((len(pre), 2, 9))
    for rows in pre.groupby('date', sort=True).indices.values():
        for i in rows:
            for s, who in enumerate(people[i]):
                histories[i, s] = [*counts[who], len(strong[who]), len(ranked[who])]
        for i in rows:
            ko, sub = method.iloc[i] == 'ko_tko', method.iloc[i] == 'submission'
            for s, who in enumerate(people[i]):
                other, won = people[i,1-s], y.iloc[i] == 1-s
                counts[who] += [1, ko and won, ko and not won, sub and won, sub and not won,
                                late.iloc[i], late.iloc[i] and won]
                if elo[i,1-s] >= elo_cut:
                    strong[who].add(other)
                if flags[i,1-s]:
                    ranked[who].add(other)
    names = 'seen ko_w ko_l sub_w sub_l late late_w strong ranked'.split()
    for s,x in enumerate(sides):
        x[names] = histories[:,s]
    features = advantages(*sides, td_weight)
    np.testing.assert_allclose(features, -advantages(*sides[::-1], td_weight), equal_nan=True)
    if not flags.any() or not features.Ranked.ne(0).any():
        features = features.drop(columns='Ranked')
    data = pre[['date','A','B']].assign(y=y.astype(int))
    for phase in ('open','close'):
        for s in 'AB':
            col = f'{s}_{phase}_prob'
            data[col] = pd.to_numeric(odds[col]).astype(float)
    data = data.dropna(subset=[c for c in data if c.endswith('_prob')])
    for phase in ('open','close'):
        a,b = data[f'A_{phase}_prob'], data[f'B_{phase}_prob']
        if not ((a>0)&(a<1)&(b>0)&(b<1)).all() or not np.allclose(a+b,1,atol=.001):
            raise ValueError(f'Invalid {phase} probability pairs.')
    print('Priced fights by year', data.date.dt.year.value_counts().sort_index().tail(5).to_dict())
    return data.join(features, validate='one_to_one')


def compare(data, control='C30', tests=None, pairs=False, agreement=False):
    """Opening and closing logits are in every model. Compare by date, using earlier labels only."""
    if control not in ('C10','C30'):
        raise ValueError('Set control to C10 or C30.')
    names = list(tests) if tests is not None else [
        k for k in ['Strike','Grapple','Finish','Work','Late','Strong','Ranked'] if k in data]
    if not names or set(names) - {'Strike','Grapple','Finish','Work','Late','Strong','Ranked'}:
        raise ValueError('Use a list of signed feature names from load().')
    if len(set(names)) != len(names):
        raise ValueError('Select each feature once.')
    if set(names) - set(data.columns):
        raise ValueError('Unavailable feature(s) '+str(set(names)-set(data.columns)))
    x = data[[control]+names].copy()
    recipes = {'Odds':[], control:[control]}
    for k in names:
        recipes[k] = [k]
        recipes[control+'+'+k] = [control,k]
        if agreement:
            # A simple product is unchanged on swap. The gated control value changes sign.
            x['agree_'+k] = x[control].where(x[control]*x[k]>0, 0.)
            recipes[control+'+'+k+'+agree'] = [control,k,'agree_'+k]
    if pairs:
        for a,b in combinations(names,2):
            recipes[f'{control}+{a}+{b}'] = [control,a,b]
    price = data[['A_open_prob','A_close_prob']].to_numpy(float)
    logits = np.log(price/(1-price))
    target = data.y.to_numpy(int)
    if not data.date.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError('Rows must be chronological with unique IDs.')
    dates = data.date.to_numpy(dtype='datetime64[D]')
    start = dates.searchsorted(np.datetime64('2022-01-01'))
    if start < 100 or start == len(data) or len(np.unique(target[:start])) != 2:
        raise ValueError('Check the earlier training data and paired prices since 2022.')
    cuts = np.r_[start, start+1+np.flatnonzero(dates[start+1:] != dates[start:-1]), len(data)]
    print(len(recipes), 'models across', len(cuts)-1, 'dates. One numerical thread.')
    cols = [np.r_[0,1,2+x.columns.get_indexer(v)].astype(int) for v in recipes.values()]
    raw = x.to_numpy(float)
    pred = np.empty((len(data)-start, len(cols)))
    with threadpool_limits(limits=1):
        for step,(l,r) in enumerate(zip(cuts,cuts[1:]),1):
            # Only the anchor has missing values. Use the same training median as notebook 10.
            z = raw[:r].copy()
            known = z[:l,0][np.isfinite(z[:l,0])]
            z[np.isnan(z[:,0]),0] = np.median(known) if len(known) else 0.
            z = StandardScaler().fit(z[:l]).transform(z)
            design = np.column_stack([logits[:r],z])
            for j,ix in enumerate(cols):
                fit = LogisticRegression(C=1.,solver='lbfgs',max_iter=1200,tol=1e-7)
                fit.fit(design[:l,ix], target[:l])
                pred[l-start:r-start,j] = fit.predict_proba(design[l:r,ix])[:,1]
            if step % 50 == 0:
                print(f'{step}/{len(cuts)-1} dates', flush=True)
    ids, y = data.index[start:], target[start:,None]
    wins = np.where(pred==.5,.5,((pred>.5)==y).astype(float))
    years = data.date.dt.year.to_numpy()[start:]
    scores = pd.DataFrame(index=list(recipes))
    for year in [2026,2024,2022]:
        if (years>=year).any():
            scores[f'Acc{year}+'] = 100*wins[years>=year].mean(0)
    diff = wins-wins[:,1:2]
    scores['vsOdds'] = (wins-wins[:,:1]).sum(0)
    scores['gained'] = diff.clip(min=0).sum(0)
    scores['lost'] = (-diff).clip(min=0).sum(0)
    scores['vsCtrl'] = diff.sum(0)
    # These gains span disjoint periods, so each changed pick counts once.
    for lo,hi in [(2022,2023),(2024,2025),(2026,2026)]:
        keep = (years >= lo) & (years <= hi)
        if keep.any():
            scores[f'net{lo%100}-{hi%100}' if lo!=hi else 'net26'] = diff[keep].sum(0)
    scores['Brier'] = ((pred-y)**2).mean(0)
    q = np.clip(pred,1e-12,1-1e-12)
    scores['LogLoss'] = -(y*np.log(q)+(1-y)*np.log1p(-q)).mean(0)
    if len(ids)==2397 and data.date.max()==pd.Timestamp('2026-10-10'):
        print('Odds and control correct picks',wins[:,:2].sum(0),'| Phase 2 expected [1666, 1671]')
    print(f'{len(ids):,} scored through {data.date.max().date()}. Gains and losses vs {control}.')
    return (scores.sort_values(['vsCtrl','LogLoss'],ascending=[False,True]),
            pd.DataFrame(pred,index=ids,columns=list(recipes)))