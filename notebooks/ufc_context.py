"""Notebook 11 add-on. Keep the C30 baseline and learn changes to its logistic slopes.
Use the data returned by ufc_advantages.load(). Nothing is saved to disk.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

START = pd.Timestamp('2022-01-01')
ALLOWED = {'Strike','Grapple','Work','Late','Ranked','Strong','Finish','Power','Volume','C30'}
CONTEXTS = {'style':('Style','Mismatch'), 'division':('HW','LW'), 'format':('Five','Title')}


def prepare(data, root):
    """Join pre-fight stats by ID. Freeze style reference values on the initial training set."""
    d = data.copy()
    p = pd.read_csv(Path(root)/'data/processed/ufc_prefight.csv', dtype={'bout_id':'string'})
    p['bout_id'] = p.bout_id.str.strip()
    if not p.bout_id.is_unique or not d.index.is_unique or not d.date.is_monotonic_increasing:
        raise ValueError('Expected unique ID keys and chronological data from load().')
    p = p.set_index('bout_id').loc[d.index]
    if not pd.to_datetime(p.date).eq(d.date).all() or not p[['A','B']].eq(d[['A','B']]).fillna(False).all().all():
        raise ValueError('Dates or A/B names disagree. Reload the same dataset.')
    early = d.date < START
    if early.sum() < 100 or early.all():
        raise ValueError('Need training fights before 2022 and scored fights from 2022.')
    fields = ['sig_landed_min','td_landed_15','control_share','prior_core_minutes','kd_15']
    a,b = [p[[s+'_'+v for v in fields]].set_axis(fields,axis=1).astype(float) for s in 'AB']
    ref = pd.concat([a.loc[early],b.loc[early]]).mean()
    if not ref.iloc[:3].gt(0).all():
        raise ValueError('Missing pre-2022 reference rates.')

    def style(x):
        # Normalise the three units (per minute, per 15 minutes, fraction of time).
        strikes = x.sig_landed_min / ref.sig_landed_min
        grappling = (x.td_landed_15 / ref.td_landed_15 + x.control_share / ref.control_share) / 2
        raw = strikes / (strikes + grappling).replace(0, np.nan)
        trust = x.prior_core_minutes / (x.prior_core_minutes + 30)
        return (.5 + trust * (raw - .5)).fillna(.5)

    d['style_A'], d['style_B'] = style(a), style(b)
    # Both context terms stay the same if the fighters swap corners.
    d['Style'] = d.style_A + d.style_B - 1
    d['Mismatch'] = (d.style_A-d.style_B).abs()
    m = np.minimum(a.prior_core_minutes, b.prior_core_minutes)
    for name, field in [('Volume','sig_landed_min'), ('Power','kd_15')]:
        d[name] = ((a[field]-b[field])*m/(m+30)).fillna(0)
    div = p.division.str.strip().str.casefold()
    # Exact division names prevent Light Heavyweight entering Heavyweight.
    d['HW'] = div.eq('heavyweight').fillna(False).astype(float)
    d['LW'] = div.eq('lightweight').fillna(False).astype(float)
    d['rounds'] = p.scheduled_rounds
    d['Five'] = p.scheduled_rounds.eq(5).fillna(False).astype(float)
    d['Title'] = p.is_title.eq(1).fillna(False).astype(float)
    if p[['is_title','scheduled_rounds']].isna().any().any():
        print('Missing title or length flags use the reference group.')
    print('Scored fights by scheduled rounds and title flag')
    print(pd.crosstab(p.loc[~early,'scheduled_rounds'],p.loc[~early,'is_title']).to_string())
    print('Exact HW and LW counts',d.loc[~early,['HW','LW']].sum().astype(int).to_dict())
    return d


def compare(d, rules, scale=.25):
    """One feature family at a time. Odds and C30 are always included.
    The scale controls regularisation on interaction terms only. Slopes are learned.
    """
    if not (0 < scale <= 1):
        raise ValueError('Choose an interaction scale in (0,1].')
    specs = {'C30':('C30',(),None)}
    for feature, flags in [(f, CONTEXTS[g]) for g in rules for f in rules[g]]:
        if feature not in ALLOWED:
            raise ValueError(f'Unknown feature {feature}.')
        if feature == 'Ranked' and feature not in d:
            print('Ranked skipped because recorded ranks were unavailable.')
            continue
        fixed = 'C30' if feature=='C30' else feature
        if feature!='C30':
            specs[fixed] = (feature,(), 'C30')
        parent = fixed
        if flags==('Five','Title'):
            parent = feature+' x Five'
            specs[parent] = (feature,('Five',),fixed)
        specs[feature+' x '+','.join(flags)] = (feature,flags,parent)

    if len(specs) < 2:
        raise ValueError('Choose at least one available feature and context.')
    dates = d.date.to_numpy(dtype='datetime64[D]')
    start = dates.searchsorted(START.to_datetime64().astype('datetime64[D]'))
    cuts = np.r_[start, 1+start+np.flatnonzero(dates[start+1:]!=dates[start:-1]), len(d)]
    prob = d[['A_open_prob','A_close_prob']].to_numpy(float)
    market = np.log(prob/(1-prob))
    y = d.y.to_numpy(int)
    terms = list(dict.fromkeys(v[0] for v in specs.values()))
    raw = d[terms].to_numpy(float)
    context = {c:d[c].to_numpy(float) for group in CONTEXTS.values() for c in group}
    if not np.isfinite(raw[:,1:]).all():
        raise ValueError('Unexpected missing value. Start with fresh data from load().')
    pred = np.empty((len(d)-start, len(specs)))
    weights = []
    print(len(specs),'models over',len(cuts)-1,'dates')
    with threadpool_limits(limits=1):
        for l,r in zip(cuts,cuts[1:]):
            # Train on [:l], predict all of [l:r], then move to the next date.
            x = raw[:r].copy()
            old = x[:l,0]
            median = np.nanmedian(old) if np.isfinite(old).any() else 0.
            x[np.isnan(x[:,0]),0] = median
            scaler = StandardScaler().fit(x[:l])
            z = scaler.transform(x)
            for j,(label,(feature,flags,parent)) in enumerate(specs.items()):
                k = terms.index(feature)
                cols = [market[:r],z[:,0]]
                if k:
                    cols.append(z[:,k])
                # Multiply the uncentred signed advantage so a zero gap has no interaction.
                gap = x[:,k]/scaler.scale_[k]
                for flag in flags:
                    cols.append(scale * gap * context[flag][:r])
                design = np.column_stack(cols)
                lr = LogisticRegression(C=1.,solver='lbfgs',max_iter=1200,tol=1e-7)
                lr.fit(design[:l],y[:l])
                pred[l-start:r-start,j] = lr.predict_proba(design[l:r])[:,1]
                if flags:
                    b = lr.coef_[0]
                    base = b[-len(flags)-1]
                    slopes = {'base':base}
                    for flag,value in zip(flags,b[-len(flags):]):
                        slopes[flag] = scale * value
                    weights.append(dict(date=d.date.iloc[l], model=label, **slopes))

    ids, truth = d.index[start:], y[start:,None]
    picks = pd.DataFrame(pred,index=ids,columns=list(specs))
    credit = np.where(pred==.5,.5,((pred>.5)==truth).astype(float))
    years = d.date.iloc[start:].dt.year.to_numpy()
    q = np.clip(pred,1e-12,1-1e-12)
    loss = -(truth*np.log(q)+(1-truth)*np.log1p(-q))
    rows = []
    for j,(label,(feature,flags,parent)) in enumerate(specs.items()):
        b = list(specs).index(parent or 'C30')
        delta = credit[:,j]-credit[:,b]
        target = np.ones(len(ids),bool)
        if flags==('HW','LW'):
            target = (context['HW']+context['LW'])[start:]>0
        elif flags and flags[0]=='Five':
            target = context[flags[-1]][start:]>0
        row = dict(model=label, vs=parent or 'C30', correct=credit[:,j].sum(),
                   vsC30=(credit[:,j]-credit[:,0]).sum(), gain=delta.clip(min=0).sum(),
                   lost=(-delta).clip(min=0).sum(), net=delta.sum(),
                   group_n=target.sum(), group_net=delta[target].sum(),
                   dLogLoss=(loss[:,j]-loss[:,b]).mean())
        for year in [2026,2024,2022]:
            if (years>=year).any():
                row[str(year)+'+'] = 100*credit[years>=year,j].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index('model'), pd.DataFrame(weights), picks


def scenarios(d, weights, picks):
    """Average pre-fight slopes in log odds per training SD. Compare to the same fixed feature.
    The 0.5 style threshold is for showing the results only. The model uses continuous scores.
    """
    out = []
    scored = d.loc[picks.index]
    def credit(label):
        p = picks[label].to_numpy()
        return np.where(p==.5,.5,((p>.5)==scored.y.to_numpy()).astype(float))
    for model, history in weights.groupby('model', sort=False):
        feature, group = model.split(' x ')
        if group == 'Five':
            continue  # the incremental five-round-only test is in the main table
        flags = group.split(',')
        w = history.set_index('date').loc[scored.date]
        slope = w.base.to_numpy() + (w[flags].to_numpy()*scored[flags].to_numpy()).sum(1)
        change = credit(model)-credit(feature)
        if group == 'Style,Mismatch':
            a,b = scored.style_A,scored.style_B
            groups = {'Both strike-leaning':(a>.5)&(b>.5), 'Both grapple-leaning':(a<.5)&(b<.5),
                      'Opposite styles':(a-.5)*(b-.5)<0}
        elif group == 'HW,LW':
            groups = {'Heavyweight':scored.HW==1, 'Lightweight':scored.LW==1}
        else:
            groups = {'3 rounds, no title':(scored.Five==0)&(scored.Title==0)&(scored.rounds==3),
                      '5 rounds, no title':(scored.Five==1)&(scored.Title==0),
                      '5 rounds, title':(scored.Five==1)&(scored.Title==1)}
        for case,mask in groups.items():
            take = mask.fillna(False).to_numpy(bool)
            if take.any():
                out.append(dict(feature=feature, scenario=case, fights=int(take.sum()),
                                weight=slope[take].mean(), net_vs_fixed=change[take].sum()))
    return pd.DataFrame(out)
