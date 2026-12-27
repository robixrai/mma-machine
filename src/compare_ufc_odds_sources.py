"""Read-only comparison: UFC-master American odds vs UFCdata closing no-vig odds.
Run from mma-machine project root. Requires pandas and numpy.
"""
from pathlib import Path
from collections import defaultdict
import unicodedata
import numpy as np
import pandas as pd

root = Path.cwd()
master_path = root / 'data/raw/ufc-master.csv'
wide_path = root / 'data/raw/ufcdata/ufc_all_fights_wide.csv'
pre_path = root / 'data/processed/ufc_prefight.csv'
for path in (master_path, wide_path, pre_path):
    if not path.is_file(): raise FileNotFoundError(path)

def norm(x):
    if pd.isna(x): return ''
    return ''.join(c for c in unicodedata.normalize('NFKD',str(x).casefold()) if c.isalnum())

def probability(x):
    x=float(x)
    if not np.isfinite(x) or abs(x)<100: return np.nan
    return -x/(100-x) if x<0 else 100/(100+x)

pre=pd.read_csv(pre_path,usecols=['bout_id','date','A','B','A_id','B_id'],dtype=str)
m=pd.read_csv(master_path,usecols=['date','R_fighter','B_fighter','R_odds','B_odds'])
w=pd.read_csv(wide_path,usecols=['fight_id','event_date','f1_name','f2_name','f1_id','f2_id','f1_close_prob_novig','f2_close_prob_novig'],dtype={'fight_id':str,'f1_id':str,'f2_id':str})
for d,c in [(pre,'date'),(m,'date'),(w,'event_date')]:
    d['day']=pd.to_datetime(d[c],errors='coerce').dt.normalize()
pre=pre.set_index('bout_id',verify_integrity=True)

def key(day,a,b): return (day,tuple(sorted((norm(a),norm(b)))))
master_keys=defaultdict(list)
for j,r in m.iterrows(): master_keys[key(r.day,r.R_fighter,r.B_fighter)].append(j)
wide_ids=defaultdict(list)
for j,r in w.iterrows():
    if pd.notna(r.fight_id): wide_ids[str(r.fight_id).lower()].append(j)

rows=[]
reasons=defaultdict(int)
for bid,p in pre.iterrows():
    mk=master_keys.get(key(p.day,p.A,p.B),[])
    wk=wide_ids.get(str(bid).lower(),[])
    if len(mk)!=1 or len(wk)!=1:
        reasons['missing/duplicate master name-date or UFCdata fight ID']+=1
        continue
    mr=m.loc[mk[0]]; wr=w.loc[wk[0]]
    if pd.isna(wr.day) or pd.isna(p.day) or abs((wr.day-p.day).days)>1:
        reasons['date conflict']+=1;continue
    # Source name orientation must be unambiguous. Avoid mixing fighters.
    a,b=norm(p.A),norm(p.B)
    if (norm(mr.R_fighter),norm(mr.B_fighter))==(a,b):
        ma,mb=mr.R_odds,mr.B_odds
    elif (norm(mr.R_fighter),norm(mr.B_fighter))==(b,a):
        ma,mb=mr.B_odds,mr.R_odds
    else:
        reasons['master orientation conflict']+=1;continue
    # Prefer verified matching IDs for UFCdata, then exact names.
    ai,bi=str(p.A_id).lower(),str(p.B_id).lower()
    i1,i2=str(wr.f1_id).lower(),str(wr.f2_id).lower()
    n1,n2=norm(wr.f1_name),norm(wr.f2_name)
    forward=(i1==ai and i2==bi) or (n1==a and n2==b)
    reverse=(i1==bi and i2==ai) or (n1==b and n2==a)
    if forward==reverse or (i1==ai and i2==bi and n1==b and n2==a) or (i1==bi and i2==ai and n1==a and n2==b):
        reasons['UFCdata fighter orientation conflict']+=1;continue
    raw_a,raw_b=probability(ma),probability(mb)
    c1,c2=pd.to_numeric(wr.f1_close_prob_novig,errors='coerce'),pd.to_numeric(wr.f2_close_prob_novig,errors='coerce')
    if not (np.isfinite(raw_a) and np.isfinite(raw_b) and np.isfinite(c1) and np.isfinite(c2) and 0<c1<1 and 0<c2<1 and abs(c1+c2-1)<.005):
        reasons['missing/invalid odds']+=1;continue
    master_a=raw_a/(raw_a+raw_b)
    ufc_a=(c1 if forward else c2)/(c1+c2)
    rows.append(dict(date=p.day.date(),year=p.day.year,A=p.A,B=p.B,bout_id=bid,
                     master_A_prob=master_a,ufcdata_A_close_prob=ufc_a,
                     difference_pp=100*(master_a-ufc_a),abs_difference_pp=100*abs(master_a-ufc_a),
                     master_A_odds=ma,master_B_odds=mb,
                     favorite_disagrees=(master_a>.5)!=(ufc_a>.5) if master_a!=.5 and ufc_a!=.5 else False))

if not rows: raise ValueError('No verified overlapping odds pairs found')
d=pd.DataFrame(rows)
print('\n=== UFC-MASTER vs UFCDATA CLOSING ODDS ===')
print('Verified comparable fights:',len(d))
print('Mean absolute difference (percentage points):',round(d.abs_difference_pp.mean(),3))
print('Median absolute difference (percentage points):',round(d.abs_difference_pp.median(),3))
print('90th percentile absolute difference:',round(d.abs_difference_pp.quantile(.9),3))
print('Mean signed difference (master minus UFCdata, pp):',round(d.difference_pp.mean(),3))
print('Correlation:',round(d[['master_A_prob','ufcdata_A_close_prob']].corr().iloc[0,1],4))
for limit in [1,2,5,10,20]:
    print(f'Within {limit} pp: {(d.abs_difference_pp<=limit).mean()*100:.2f}% ({(d.abs_difference_pp<=limit).sum()})')
print('Favourite disagreements:',int(d.favorite_disagrees.sum()),f'({d.favorite_disagrees.mean()*100:.2f}%)')
print('\n=== YEARLY ===')
g=d.groupby('year').agg(fights=('bout_id','size'),mean_abs_pp=('abs_difference_pp','mean'),median_abs_pp=('abs_difference_pp','median'),within_5pp=('abs_difference_pp',lambda x:(x<=5).mean()*100),favorite_disagreements=('favorite_disagrees','sum'))
print(g.round(2).to_string())
print('\n=== TOP 40 BIGGEST DISAGREEMENTS ===')
print(d.sort_values('abs_difference_pp',ascending=False).head(40).to_string(index=False,float_format=lambda x:f'{x:.3f}'))
print('\n=== SKIPPED ===')
for k,v in reasons.items(): print(k,':',v)
print('\nRead-only. No source files changed.')
