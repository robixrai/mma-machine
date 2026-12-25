"""Notebook 11. Independent divisional logistic models and a shared title adjustment.
Run r = dv.compare(data) on the priced rows from ufc_advantages.load().
Nothing is exported. The comparison uses closing lines, so it is a close-time test.

Each division learns all its own coefficients from its earlier fights, including titles.
For a title, log odds = x @ division_weights + x @ shared_title_delta.
The first element of x is 1, prices are logits, other inputs are within-division
standard scores. A positive coefficient increases the log odds for A, all else equal.

r.scores includes all paired fights since 2022. r.matched excludes fallbacks.
r.by_division gives accuracies in percent. title_net counts extra full-model picks.
r.weights and r.c30_weights are next-date coefficients, after historical scoring.
r.forecasts includes the labels and probabilities for auditing. Never train on this table.
"""
import re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DIVISIONS = ('Flyweight', 'Bantamweight', 'Featherweight', 'Lightweight',
             'Welterweight', 'Middleweight', 'Light Heavyweight', 'Heavyweight',
             "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight")
OTHER = 'Other / pooled C30'
EXTRAS = ('Strike','Power','Volume','Grapple','Finish','Work','Late','Strong','Ranked')
MODELS = ['C30','Div C30','Div C30 + T','Pooled full','Div full','Div full + T']


def division(value):
    """Match the weight class inside e.g. tournament names. Keep women separate."""
    s = ' '.join(str(value).lower().replace('-', ' ').split())
    female = bool(re.search(r'\b(?:women|womens|female)\b', s))
    for d in sorted(DIVISIONS, key=len, reverse=True):
        if d.startswith("Women's ") != female:
            continue
        name = d.removeprefix("Women's ").lower()
        if re.search(r'\b' + name + r'\b', s):
            return d
    return OTHER


def prepare(data, root):
    d = data.copy()
    here = Path(root or Path.cwd()).resolve()
    file = Path('data/processed/ufc_prefight.csv')
    path = next((p/file for p in (here,*here.parents) if (p/file).is_file()),None)
    if path is None:
        raise FileNotFoundError('Pass root= with your mma-machine directory.')
    p = pd.read_csv(path, dtype={'bout_id':'string'})
    p['bout_id'] = p.bout_id.str.strip()
    if not (d.index.is_unique and p.bout_id.is_unique and d.date.is_monotonic_increasing):
        raise ValueError('Use unique bout IDs in chronological order.')
    p = p.set_index('bout_id').loc[d.index]
    if not (pd.to_datetime(p.date).eq(d.date).all()
            and p[['A','B']].eq(d[['A','B']]).fillna(False).all().all()):
        raise ValueError('Check dates and fighter order against the processed data.')
    if not d.y.isin([0,1]).all() or not p.is_title.isin([0,1]).all():
        raise ValueError('Expected binary targets and pre-fight title flags.')
    d['raw_division'] = p.division
    d['division'] = p.division.fillna('Unknown').map(division)
    d['title'] = p.is_title.astype(bool)
    d['rounds'] = pd.to_numeric(p.scheduled_rounds)
    m = np.minimum(p.A_prior_core_minutes, p.B_prior_core_minutes)
    for key, stat in [('Power','kd_15'),('Volume','sig_landed_min')]:
        d[key] = ((p['A_'+stat] - p['B_'+stat]) * m / (m+30)).fillna(0.)
    return d


def design(stats, prices, train, today):
    """Only this model's past fights set its medians and standard deviations."""
    z = stats[np.r_[train, today]].copy()
    n = len(train)
    known = z[:n,0][np.isfinite(z[:n,0])]
    z[np.isnan(z[:,0]),0] = np.median(known) if len(known) else 0.
    z = StandardScaler().fit(z[:n]).transform(z)
    x = np.column_stack([prices[np.r_[train, today]], z])
    return x[:n], x[n:]


def fit(x, y):
    lr = LogisticRegression(C=1., solver='lbfgs', tol=1e-7, max_iter=1200)
    lr.fit(x, y)
    return np.r_[lr.intercept_, lr.coef_[0]]


def correction(history, width, title_C):
    """Learn one vector of changes across all divisions. The base logits stay fixed.
    Each archived title forecast was made BEFORE that fight's result was available.
    """
    if not history:
        return np.zeros(width)
    z, base, y = map(np.asarray, zip(*history))
    def loss(delta):
        score = base + z @ delta
        nll = np.logaddexp(0., score).sum() - y @ score
        grad = z.T @ (expit(score)-y)
        return nll + delta @ delta / (2*title_C), grad + delta/title_C
    opt = minimize(loss, np.zeros(width), jac=True, method='L-BFGS-B')
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def compare(data, root=None, extras=None, title_C=.03, min_past=20):
    """Two feature sets, each scored pooled, by division and by division with titles.
    title_C controls L2 shrinkage towards no title effect. Smaller means more shrinkage.
    min_past is the minimum number of earlier paired-price fights inside a division.
    """
    d = prepare(data, root)
    extras = list(extras) if extras is not None else [k for k in EXTRAS if k in d]
    if not extras or len(set(extras))!=len(extras) or not set(extras) <= set(EXTRAS).intersection(d):
        raise ValueError('Use distinct available extras from '+str(EXTRAS))
    if not np.isfinite(title_C) or title_C<=0 or min_past<2:
        raise ValueError('Check title_C and min_past.')
    prices = logit(d[['A_open_prob','A_close_prob']].to_numpy(float))
    stats = d[['C30']+extras].to_numpy(float)
    if not np.isfinite(prices).all() or not np.isfinite(stats[:,1:]).all() or np.isinf(stats).any():
        raise ValueError('Check fair probabilities and pre-fight features.')
    y, title, group = d.y.to_numpy(int), d.title.to_numpy(bool), d.division.to_numpy()
    dates = d.date.to_numpy(dtype='datetime64[D]')
    start = dates.searchsorted(np.datetime64('2022-01-01'))
    if start==len(d) or len(np.unique(y[:start]))!=2:
        raise ValueError('Need labelled paired-price fights before and after 1 January 2022.')
    by_group = {g:np.flatnonzero(group==g) for g in DIVISIONS}
    days = np.r_[0, np.flatnonzero(dates[1:]!=dates[:-1])+1, len(d)]
    scored_dates = (days[:-1]>=start).sum()
    fields = ['Intercept','Open','Close','C30'] + extras
    widths = [4,len(fields)]
    history = [[],[]]
    pred = np.full((len(d),6),np.nan)
    fitted = np.zeros(len(d),bool)
    past_n = np.zeros(len(d),int)
    steps = 0
    print(f'{scored_dates} prediction dates | one numerical thread | extras {extras}')
    with threadpool_limits(limits=1):
        for left,right in zip(days,days[1:]):
            today = np.arange(left,right)
            # Before 2022 we only need out-of-time title forecasts for the archive.
            if left < start:
                today = today[title[today]]
                if not len(today):
                    continue
            else:
                x, test = design(stats,prices,np.arange(left),today)
                test = np.c_[np.ones(len(today)),test]
                for j,k in enumerate(widths):
                    pred[today,3*j] = expit(test[:,:k] @ fit(x[:,:k-1],y[:left]))
                # For out-of-scope or cold divisions disclose the fallback explicitly.
                for col in (1,2,4,5):
                    pred[today,col] = pred[today,0]
                steps += 1
                if steps%50==0:
                    print(f'{steps}/{scored_dates} dates',flush=True)

            # One shared title change per feature set, frozen for the whole date.
            delta = [correction(h,k,title_C) for h,k in zip(history,widths)] if title[today].any() else None
            pending = [[],[]]
            for g in np.unique(group[today]):
                if g == OTHER:
                    continue
                rows = today[group[today]==g]
                train = by_group[g][by_group[g]<left]
                past_n[rows] = len(train)
                if len(train)<min_past or len(np.unique(y[train]))<2:
                    continue
                fitted[rows] = True
                x, test = design(stats,prices,train,rows)
                test = np.c_[np.ones(len(rows)),test]
                for j,k in enumerate(widths):
                    # All parameters, including the two price slopes, belong to g.
                    w = fit(x[:,:k-1], y[train])
                    z = test[:,:k]
                    base = z @ w
                    adjusted = base.copy()
                    for i in np.flatnonzero(title[rows]):
                        adjusted[i] += z[i] @ delta[j]
                        pending[j].append((z[i],base[i],y[rows[i]]))
                    pred[rows,3*j+1] = expit(base)
                    pred[rows,3*j+2] = expit(adjusted)
            for h,new in zip(history,pending):
                h.extend(new)

        # After scoring, refit a snapshot for the NEXT date. Never used in scores.
        weights = []
        for j,k in enumerate(widths):
            change = correction(history[j],k,title_C)
            table = []
            for g,train in by_group.items():
                if len(train)<min_past or len(np.unique(y[train]))<2:
                    continue
                x,_ = design(stats, prices, train, np.array([],dtype=int))
                w = fit(x[:,:k-1],y[train])
                table.extend((g,f,len(train),a,b,a+b) for f,a,b in zip(fields[:k],w,change))
            cols = ['division','feature','past','ordinary','title_delta','title_weight']
            weights.append(pd.DataFrame(table,columns=cols).set_index(['division','feature']))

    f = d[['date','A','B','division','raw_division','title','rounds','y']].iloc[start:].copy()
    f['used_division'],f['past_n'] = fitted[start:],past_n[start:]
    f[MODELS] = pred[start:]
    if not np.isfinite(pred[start:]).all():
        raise ValueError('A prediction is missing.')
    print(f'{len(f):,} fights through {f.date.max().date()} | {f.title.sum()} flagged titles | '
          f'{(~f.used_division).sum()} C30 fallbacks | {len(history[0])} title forecasts in final archive')
    print('Scores include fallbacks. Weights show the next-date fit after scoring.')
    return report(f,weights)


def report(f,weights):
    probs = f[MODELS]
    credit = (probs>.5).eq(f.y,axis=0).astype(float).mask(probs==.5,.5)
    def summary(mask):
        p, y, c = probs[mask], f.y[mask], credit[mask]
        scores = pd.DataFrame({'correct':c.sum(),'vsC30':c.sum()-c.C30.sum()})
        for year in [2022,2024,2026]:
            scores[f'Acc{year}+'] = 100*c.loc[f.loc[c.index,"date"].dt.year>=year].mean()
        scores['Brier'] = p.sub(y,axis=0).pow(2).mean()
        q = p.clip(1e-12,1-1e-12)
        scores['LogLoss'] = -(np.log(q).mul(y,axis=0)+np.log1p(-q).mul(1-y,axis=0)).mean()
        return scores
    rows = []
    for g in (*DIVISIONS,OTHER):
        mask = f.division==g
        c = credit[mask]
        row = dict(division=g,n=len(c),fallback=(~f.used_division[mask]).sum(),titles=f.title[mask].sum())
        row.update((100*c.mean()).to_dict())
        row['title_net'] = (c['Div full + T']-c['Div full']).sum()
        rows.append(row)
    titles = f.title & f.used_division
    changes = []
    for base in ('Div C30','Div full'):
        a,b = credit.loc[titles,base],credit.loc[titles,base+' + T']
        changes.append(dict(model=base,n=len(a),before=a.sum(),after=b.sum(),
                            gained=(b-a).clip(lower=0).sum(),lost=(a-b).clip(lower=0).sum(),net=(b-a).sum()))
    review = f.loc[f.title & f['rounds'].ne(5),['date','A','B','raw_division','rounds']]
    return SimpleNamespace(scores=summary(f.y.notna()), matched=summary(f.used_division),
        by_division=pd.DataFrame(rows).set_index('division'), title_changes=pd.DataFrame(changes).set_index('model'),
        weights=weights[1], c30_weights=weights[0], forecasts=f, review=review)
