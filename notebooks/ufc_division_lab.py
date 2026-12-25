"""Hybrid V1 division experiments. No imports from other notebooks or file writes.
All odds are assumed available at close. The pre-fight CSV must already be causal.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import re
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

END = '2026-10-10'
UNSEEN = '2027-01-01'
FOCUS = ('Featherweight', 'Light Heavyweight', 'Welterweight', 'Lightweight')
HEAVY = ('Light Heavyweight', 'Heavyweight')
DIVISIONS = ('Flyweight','Bantamweight','Featherweight','Lightweight','Welterweight',
             'Middleweight', *HEAVY, "Women's Strawweight","Women's Flyweight","Women's Bantamweight")
REACH = 'Reach_snapshot'
BASE = 'Hybrid V1'
PENALTY = 25.0  # fixed before screening, Gaussian prior SD 0.2 per RMS unit

def division(value):
    s = ' '.join(str(value).lower().replace('-', ' ').split())
    women = bool(re.search(r'\b(women|womens|female)\b', s))
    for g in sorted(DIVISIONS, key=len, reverse=True):
        if women == g.startswith("Women's ") and re.search(
                r'\b' + g.removeprefix("Women's ").lower() + r'\b', s):
            return g
    return 'Other'

def reach_map(path):
    if not path.exists():
        print('Reach unavailable. No fighter profile CSV.')
        return {}
    r = pd.read_csv(path, dtype='string', encoding='utf-8-sig')
    r.columns = r.columns.str.strip().str.upper()
    # Use only unique fighter IDs. Skip uncertain units, names and conflicting profiles.
    ids = r.URL.str.lower().str.extract(r'fighter-details/([0-9a-f]{16})(?:[/?#\s]|$)', expand=False)
    inches = r.REACH.str.extract(r'^\s*(\d{2}(?:\.\d+)?)\s*(?:["″]|in)?\s*$', expand=False)
    values = pd.to_numeric(inches, errors='coerce').astype(float)
    by_id = values.where(values.between(45,100)).groupby(ids)
    return by_id.first()[by_id.nunique() == 1].to_dict()

def histories(d):
    """Past decisive bouts, including ones without prices. Update after the whole day."""
    history = defaultdict(list)
    out = np.full((len(d), 2, 3), np.nan)
    ids = d[['A_id','B_id']].to_numpy()
    elo = d[['A_prior_elo','B_prior_elo']].to_numpy(float)
    won = d.y.to_numpy()
    ko = d.finish_group.fillna('').str.strip().str.lower().eq('ko_tko').to_numpy()
    for rows in d.groupby('date', sort=False).indices.values():
        pending = []
        for i in rows:
            for s, who in enumerate(ids[i]):
                h = history[who]
                n = len(h)
                out[i,s,0] = (sum(k for w,k,e in h) + .6)/(n + 6)
                if n:
                    out[i,s,1] = sum(e for w,k,e in h)/n
                    out[i,s,2] = (1 + sum(w for w,k,e in h[-3:]))/(2 + min(n,3))
                win = int(won[i] == 1-s)
                pending.append((who, (win, int(ko[i] and not win), elo[i,1-s])))
        for who, record in pending:
            history[who].append(record)
    return out[:,0], out[:,1]

def features(d, reach):
    """Signed A minus B advantages. Positive favours A under the hypothesis."""
    a, b = (d.filter(regex='^'+s+'_').rename(columns=lambda c: c[2:]) for s in 'AB')
    ha, hb = histories(d)
    def work(x):
        minutes = x.prior_core_minutes / x.prior_core_fights.replace(0, np.nan)
        pace = x.sig_landed_min + 4*x.td_landed_15/15
        return pace * np.sqrt(minutes.clip(0,15)/15)
    def span(x):
        return x.id.str.strip().str.lower().map(reach).astype(float)
    return pd.DataFrame({
        'Knockdowns': a.kd_15 - b.kd_15,
        'KO_resistance': hb[:,0] - ha[:,0],
        'Accuracy': a.sig_accuracy - b.sig_accuracy,
        'Defence': a.sig_defence - b.sig_defence,
        REACH: span(a) - span(b),
        'Cardio_proxy': work(a) - work(b),
        'Wrestling': a.td_landed_15*(1-b.td_defence) - b.td_landed_15*(1-a.td_defence),
        'Schedule': ha[:,1] - hb[:,1],
        'Age_33': (b.age_years-33).clip(lower=0) - (a.age_years-33).clip(lower=0),
        'Recent_form': ha[:,2] - hb[:,2],
    }, index=d.index)

def load(root, end, use_reach=True):
    here = Path(root).resolve()
    data = next((p/'data' for p in (here,*here.parents)
                 if (p/'data/processed/ufc_prefight.csv').is_file()), None)
    if data is None:
        raise FileNotFoundError('Run inside mma-machine or pass root pointing to that folder.')
    def read(name):
        t = pd.read_csv(data/'processed'/('ufc_'+name+'.csv'), dtype='string', encoding='utf-8-sig')
        t.bout_id = t.bout_id.str.strip()
        if t.bout_id.fillna('').eq('').any() or not t.bout_id.is_unique:
            raise ValueError('Missing or duplicate bout ID in '+name)
        return t.set_index('bout_id')
    d = read('prefight')
    d.date = pd.to_datetime(d.date, format='%Y-%m-%d')
    if d.date.isna().any():
        raise ValueError('Missing fight date')
    d = d.loc[d.date <= pd.Timestamp(end)].sort_values(['date','bout_id']).copy()
    for s in 'AB':
        key = s+'_id'
        d[key] = d[key].str.strip().str.lower()
        for k in ('prior_core_minutes prior_core_fights prior_elo control_share kd_15 sig_accuracy '
                  'sig_defence sig_landed_min td_landed_15 td_defence age_years').split():
            d[s+'_'+k] = pd.to_numeric(d[s+'_'+k], errors='raise').astype(float)
    if d[['A_id','B_id']].fillna('').eq('').any().any() or d.A_id.eq(d.B_id).any():
        raise ValueError('Check A and B fighter IDs')
    lab = read('labels').reindex(d.index)
    d['y'] = pd.to_numeric(lab.target_A_win, errors='raise')
    if not d.y.isin([0,1]).all():
        raise ValueError('Only completed decisive fights with A win labels can be scored.')
    d['y'] = d.y.astype(int)
    d['finish_group'] = lab.finish_group
    reach = reach_map(data/'raw/ufcstats/ufc_fighter_tott.csv') if use_reach else {}
    f = features(d, reach)
    cols = [s+'_'+p+'_prob' for p in ('open','close') for s in 'AB']
    odds = read('odds').reindex(d.index)[cols].astype(float).dropna()
    if not ((odds > 0) & (odds < 1)).all().all() or any(
            not np.allclose(odds.iloc[:,i]+odds.iloc[:,i+1], 1, atol=.001) for i in (0,2)):
        raise ValueError('Check probability pairs and units')
    d = d.loc[odds.index].copy()
    d['division'] = d.division.map(division)
    d['op'], d['cl'] = odds.A_open_prob, odds.A_close_prob
    m = np.minimum(d.A_prior_core_minutes, d.B_prior_core_minutes)
    d['c30'] = (d.A_control_share-d.B_control_share)*m/(m+30)
    if np.isinf(f.to_numpy()).any() or np.isinf(d.c30).any():
        raise ValueError('Nonfinite input. Check the pre-fight export.')
    return d, f.loc[d.index]

def hybrid(d):
    """Replay V1, including pre-2022 forecasts used to learn the extra slopes."""
    c = d.c30.to_numpy(float)
    price = logit(d[['op','cl']].to_numpy(float))
    y, g = d.y.to_numpy(), d.division.to_numpy()
    out = np.full(len(d), np.nan)
    def predict(past, today):
        known = c[past][np.isfinite(c[past])]
        v = c[np.r_[past,today]].copy()
        v[np.isnan(v)] = np.median(known) if len(known) else 0.
        z = StandardScaler().fit(v[:len(past),None]).transform(v[:,None])
        x = np.column_stack([price[np.r_[past,today]],z])
        model = LogisticRegression(C=1, solver='lbfgs', max_iter=1200, tol=1e-7)
        model.fit(x[:len(past)],y[past])
        return model.predict_proba(x[len(past):])[:,1]
    for day, today in d.groupby('date',sort=False).indices.items():
        past = np.arange(today[0])
        if len(past)<100 or np.unique(y[past]).size<2:
            continue
        out[today] = predict(past,today)
        for name in HEAVY:
            here = today[g[today]==name]
            if len(here):
                local = past[g[past]==name]
                if len(local)>=20 and np.unique(y[local]).size==2:
                    out[here] = predict(local,here)
    return out

def slopes(x, offset, y):
    """Each column is a separate one-feature fit. Find the zero of its gradient."""
    valid = np.isfinite(x)
    clean = np.where(valid, x, 0.)
    count = valid.sum(axis=0)
    rms = np.sqrt((clean**2).sum(axis=0)/np.maximum(count,1))
    active = (count >= 20) & (rms > 1e-10)
    scale = np.where(active,rms,1.)
    z = clean/scale * active
    # For one column the derivative is sum(z*(sigmoid(offset + beta*z)-y)) + penalty*beta.
    bound = np.abs(z).sum(axis=0)/PENALTY
    low, high = -bound, bound
    mid = np.zeros(x.shape[1])
    for _ in range(48):
        prob = expit(offset[:,None]+z*mid)
        derivative = (z*(prob-y[:,None])).sum(axis=0)+PENALTY*mid
        if np.all(np.abs(derivative)<1e-9):
            break
        low = np.where(derivative<=0,mid,low)
        high = np.where(derivative>=0,mid,high)
        # Newton step with bisection if it leaves the bracket.
        curvature = (z*z*prob*(1-prob)).sum(axis=0)+PENALTY
        step = mid - derivative/curvature
        mid = np.where((step>=low)&(step<=high),step,(low+high)/2)
    return mid/scale, count, active

def trials(d, f, groups, start):
    """Freeze V1 as an offset. No current-day result enters the fitted weights."""
    base = d[BASE].to_numpy(float)
    offset = logit(np.clip(base,1e-12,1-1e-12))
    x, y = f.to_numpy(float), d.y.to_numpy()
    probs = np.repeat(base[:,None],len(f.columns),axis=1)
    logs = []
    for g in groups:
        print('Fitting separate weights for',g,flush=True)
        loc = np.flatnonzero(d.division.eq(g).to_numpy() & np.isfinite(base))
        for date, pos in d.iloc[loc].groupby('date',sort=False).indices.items():
            if date < pd.Timestamp(start):
                continue
            past, today = loc[:pos[0]], loc[pos]
            w,n,ok = slopes(x[past],offset[past],y[past])
            delta = np.nan_to_num(x[today], nan=0.)*w
            probs[today] = np.where(delta==0,base[today,None],expit(offset[today,None]+delta))
            logs.extend((date,g,k,b,int(m),bool(a)) for k,b,m,a in zip(f.columns,w,n,ok))
    weights = pd.DataFrame(logs,columns=['date','division','feature','beta_raw','prior_n','active'])
    return pd.DataFrame(probs,index=d.index,columns=f.columns), weights

def credit(p, y):
    return np.where(p==.5, .5, (p>.5)==y).astype(float)

def predictability(t):
    fav = np.maximum(t.cl.to_numpy(),1-t.cl.to_numpy()).round(12)
    edges = [.50,.55,.60,.65,.70,.75,.80,.90,1.01]
    bands = pd.cut(fav,edges,right=False,labels=['50–55','55–60','60–65','65–70',
                                                '70–75','75–80','80–90','90–100'])
    y = t.y.to_numpy()
    actual, model = credit(t.cl.to_numpy(),y), credit(t[BASE].to_numpy(),y)
    frame = pd.DataFrame(dict(division=t.division, band=bands, expected_pct=100*fav,
        tight_pct=100.*(fav<.55), big_pct=100.*(fav>=.75), favourite_pct=100*actual,
        gap_pp=100*(actual-fav), hybrid_pct=100*model, vs_fav_pp=100*(model-actual)))
    def summarize(keys):
        group = frame.groupby(keys,observed=True)
        return group.mean(numeric_only=True).assign(n=group.size())
    return (summarize(['division']).sort_values('hybrid_pct'),
            summarize(['division','band']).drop(columns=['tight_pct','big_pct']))

def score(t, p):
    y, b, p = t.y.to_numpy(), t[BASE].to_numpy(), np.asarray(p)
    c = credit(p,y)
    delta = c-credit(b,y)
    def loss(v):
        return -np.log(np.clip(np.where(y==1,v,1-v),1e-12,1)).mean()
    return dict(n=len(t), correct=c.sum(), accuracy=100*c.mean(), net=delta.sum(),
                gained=delta.clip(min=0).sum(), lost=(-delta).clip(min=0).sum(),
                brier=((p-y)**2).mean(), log_loss=loss(p),
                dBrier=((p-y)**2-(b-y)**2).mean(), dLogLoss=loss(p)-loss(b))

def screen(t, f, pred, groups):
    rows, yearly = [], []
    for g in groups:
        group = t[t.division==g]
        if group.empty:
            raise ValueError('No scored fights for '+g)
        for k in pred.columns:
            for year, block in group.groupby(group.date.dt.year):
                yearly.append(dict(division=g, feature=k, year=year,
                                   **score(block,pred.loc[block.index,k])))
            def measure(sample):
                return score(sample,pred.loc[sample.index,k])
            early = group[group.date.dt.year<=2024]
            late = group[group.date.dt.year>=2025]
            rows.append(dict(division=g,feature=k,available=int(f.loc[group.index,k].count()),
                       **measure(group),dev_net=measure(early)['net'] if len(early) else np.nan,
                       dev_dBrier=measure(early)['dBrier'] if len(early) else np.nan,
                       replay_net=measure(late)['net'] if len(late) else np.nan))
    keys = ['division','feature']
    summary = pd.DataFrame(rows).set_index(keys)
    years = pd.DataFrame(yearly).set_index(keys+['year'])
    return summary.join(years.net.unstack('year')), years

def choose(summary, groups):
    """A pre-set screen. Only 2022-24 scores decide the feature, with V1 as fallback."""
    rules = {}
    for g in groups:
        a = summary.loc[g].drop(index=REACH, errors='ignore')
        wins = a.reindex(columns=[2022,2023,2024]).gt(0).sum(axis=1)
        eligible = a[(wins>=2) & (a.dev_net>0) & (a.dev_dBrier<=0)]
        order = eligible.sort_values(['dev_net','dev_dBrier'],ascending=[False,True])
        rules[g] = BASE if order.empty else order.index[0]
    return rules

def compare(t, pred, rules):
    p = t[BASE].copy()
    for g,k in rules.items():
        ix = t.index[t.division==g]
        if k != BASE:
            p.loc[ix] = pred.loc[ix,k]
    rows = []
    for g in ['All',*rules]:
        sub = t if g=='All' else t[t.division==g]
        if len(sub):
            for name,values in [(BASE,sub[BASE]),('Challenger',p.loc[sub.index])]:
                rows.append(dict(division=g,model=name,**score(sub,values)))
    return pd.DataFrame(rows).set_index(['division','model']), p

def run(root='.', divisions=FOCUS, noise=20, reference=None):
    """Development and retrospective comparison only. Ignore all dates after END."""
    groups = tuple(divisions)
    if not groups or len(set(groups))!=len(groups) or not set(groups)<=set(DIVISIONS):
        raise ValueError('Use distinct names from DIVISIONS.')
    if not isinstance(noise,int) or noise<0:
        raise ValueError('Set noise to a nonnegative integer.')
    d, f = load(root,END)
    print('Rebuilding Hybrid V1 using earlier dates only, one numerical thread.',flush=True)
    with threadpool_limits(limits=1):
        d[BASE] = hybrid(d)
        t = d.loc[d.date.dt.year>=2022].copy()
        if t.empty or t[BASE].isna().any() or not (t.date.dt.year>=2025).any():
            raise ValueError('Check pre-2022 prices and 2022–26 evaluation coverage.')
        if reference is not None:
            if not reference.index.equals(t.index):
                raise ValueError('Reference must contain the same scored bout IDs in date order.')
            np.testing.assert_allclose(t[BASE],reference[BASE],rtol=0,atol=1e-7)
        print(f'{len(t):,} bouts on {t.date.nunique()} dates through {t.date.max().date()}'
              f' | V1 correct {score(t,t[BASE])["correct"]:g}',flush=True)
        if f.loc[t.index,REACH].notna().any():
            print('Reach uses undated profiles and is excluded from automatic selection.')
        else:
            print('No matched reach pairs. Reach rows fall back to V1.')
        rng = np.random.default_rng(2027)
        random = pd.DataFrame(rng.standard_normal((len(f),noise)),index=f.index,
                              columns=[f'Noise{i}' for i in range(noise)])
        print(f'{len(groups)} divisions × {f.shape[1]} separate features plus {noise} noise controls each.',
              flush=True)
        pred, weights = trials(d,pd.concat([f,random],axis=1),groups,'2022-01-01')
    pred = pred.loc[t.index]
    table, years = screen(t,f,pred[f.columns],groups)
    rules = choose(table,groups)
    late = t[t.date.dt.year>=2025]
    replay, challenger = compare(late,pred,rules)
    t['Challenger'] = challenger  # blank in years used for selection
    t = t[['date','division','A','B','op','cl','y',BASE,'Challenger']]
    div, bands = predictability(t)
    window_rows = []
    for start in [2022,2024,2026]:
        sub = t[t.date.dt.year>=start]
        if not len(sub):
            continue
        for name in ['cl',BASE]:
            window_rows.append(dict(start=start,model=name,**score(sub,sub[name])))
        for k in f:
            window_rows.append(dict(start=start,model=k,**score(sub,pred.loc[sub.index,k])))
    windows = pd.DataFrame(window_rows).set_index(['start','model'])
    noise_rows = []
    for g in groups:
        block = t[t.division==g]
        for k in random:
            noise_rows.append(dict(division=g,feature=k,**score(block,pred.loc[block.index,k])))
    return SimpleNamespace(divisions=div,bands=bands,tests=table,years=years,rules=rules,
        replay=replay,windows=windows,noise=pd.DataFrame(noise_rows),weights=weights,
        fights=t,forecasts=pred[f.columns],features=f.loc[t.index])

def future(rules, through, root='.'):
    """Opt-in walk-forward test on completed priced bouts from 2027, with frozen feature choices."""
    if pd.Timestamp(through)<pd.Timestamp(UNSEEN) or not set(rules)<=set(DIVISIONS):
        raise ValueError('Use valid divisions and a later end date.')
    d,f = load(root,through,use_reach=False)
    chosen = sorted(set(rules.values())-{BASE})
    if not set(chosen)<=set(f.columns)-{REACH}:
        raise ValueError('Unknown or undated feature in frozen rules.')
    start = pd.Timestamp(UNSEEN)
    if not d.date.ge(start).any():
        raise ValueError('No new paired fights with both odds and results yet.')
    with threadpool_limits(limits=1):
        d[BASE] = hybrid(d)
        pred,_ = trials(d,f[chosen],list(rules),start)
    t = d.loc[d.date>=start,['date','division','A','B','y',BASE]].copy()
    if t[BASE].isna().any():
        raise ValueError('Missing earlier priced history.')
    scores, challenger = compare(t,pred,rules)
    t['Challenger'] = challenger
    return scores,t

def stability(fights, draws=3000):
    """Paired resampling of whole dates, conditional on this set of predictions."""
    t = fights.dropna(subset=['Challenger']).copy()
    if t.empty:
        raise ValueError('No replay forecasts.')
    y = t.y.to_numpy()
    t['net'] = credit(t.Challenger.to_numpy(),y)-credit(t[BASE].to_numpy(),y)
    rng = np.random.default_rng(2027)
    rows = []
    for year, block in [('All',t), *t.groupby(t.date.dt.year)]:
        counts = block.groupby('date').net.agg(['sum','size']).to_numpy()
        totals = counts[rng.integers(len(counts),size=(draws,len(counts)))].sum(axis=1)
        low,high = np.percentile(100*totals[:,0]/totals[:,1],[2.5,97.5])
        rows.append(dict(year=year,n=len(block),dates=len(counts),net=block.net.sum(),
                         delta_pp=100*block.net.mean(),low95_pp=low,high95_pp=high))
    return pd.DataFrame(rows).set_index('year')
