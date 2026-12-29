"""Read-only MMA odds and bet comparison audit.
Run from project root: python notebooks/audit_odds_and_bets.py
Optional: --fighter-a 'gable steveson' --fighter-b 'sean sharaf'
Optional: --bets-one first.csv --bets-two second.csv (exports with bout_id or date+fighter names)
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=None)
p.add_argument('--fighter-a', default='gable steveson')
p.add_argument('--fighter-b', default='sean sharaf')
p.add_argument('--bets-one', type=Path)
p.add_argument('--bets-two', type=Path)
a = p.parse_args()
root = a.root or next((x for x in (Path.cwd(), *Path.cwd().parents) if (x/'data/processed/ufc_odds.csv').exists()), None)
if root is None: raise SystemExit('Could not locate project root. Pass --root PATH.')
folder = root/'data/processed'
def load(name):
    path=folder/name
    if not path.exists():
        print('MISSING:', path); return None
    d=pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    if 'bout_id' in d: d['bout_id']=d['bout_id'].str.strip()
    print(f'{name}: {len(d)} rows; columns: {list(d.columns)}')
    return d
odds=load('ufc_odds.csv'); features=load('ufc_features.csv')
if odds is None: raise SystemExit('Odds file unavailable')
if features is not None and 'bout_id' in odds and 'bout_id' in features:
    # Preserve original column names with prefixes to expose conflicts.
    df=features.add_prefix('feature__').merge(odds.add_prefix('odds__'),left_on='feature__bout_id',right_on='odds__bout_id',how='left',validate='one_to_one')
else:
    df=odds.add_prefix('odds__')

print('\n=== PRICE FIELDS AND THEIR SOURCES ===')
for c in df.columns:
    if any(x in c.lower() for x in ['odd','price','prob','margin','source','kind','date','fighter','name']):
        print(c)

# Find fighters using only explicit fighter/name columns, not IDs.
namecols=[c for c in df if any(t in c.lower() for t in ('name','fighter')) and not c.lower().endswith('_id')]
match=pd.Series(False,index=df.index)
for c in namecols:
    for d in namecols:
        if c==d: continue
        left=df[c].fillna('').str.strip().str.casefold()
        right=df[d].fillna('').str.strip().str.casefold()
        match |= ((left==a.fighter_a.casefold()) & (right==a.fighter_b.casefold())) | ((left==a.fighter_b.casefold()) & (right==a.fighter_a.casefold()))
print('\n=== REQUESTED FIGHT ===')
if match.any():
    for _,r in df[match].iterrows():
        print(r.dropna().to_string())
else:
    print('Could not match both names in available fighter-name columns.')
    print('Name columns detected:',namecols)
    print('If names are stored elsewhere, find bout_id there and inspect the matching row in ufc_odds.csv.')

print('\n=== PRICE KIND COUNTS ===')
for c in df:
    if 'price_kind' in c.lower(): print(c, '\n',df[c].value_counts(dropna=False).to_string())

# If both prices are present in the same odds table, compute margin; do not assume column units.
print('\n=== MARGIN DIAGNOSTIC ===')
for ac,bc in [('A_close_odds','B_close_odds'),('A_odds','B_odds'),('A_close_american','B_close_american')]:
    if ac not in odds or bc not in odds: continue
    x=pd.to_numeric(odds[ac],errors='coerce'); y=pd.to_numeric(odds[bc],errors='coerce')
    print('Pair:',ac,bc,'sample:',list(zip(x.dropna().head(3),y.dropna().head(3))))
    print('Check whether these are American or decimal odds before calculating a margin.')
    if ('american' in ac.lower()) or ((x.lt(-1)|x.gt(100)).any() and (y.lt(-1)|y.gt(100)).any()):
        def implied(v): return np.where(v>0,100/(v+100),-v/(-v+100))
        valid=((x<=-100)|(x>=100))&((y<=-100)|(y>=100))
        m=implied(x[valid].to_numpy())+implied(y[valid].to_numpy())-1
        if len(m): print('American-odds margin: count',len(m),'mean',round(100*np.mean(m),3),'%')

print('\n=== MODEL / BACKTEST COMPARISON ===')
print('This CSV audit cannot infer the two notebooks\' internal selection masks.')
print('To compare actual selections, export each simulation\'s selected bets with bout_id (preferred), or date + Fighter A + Fighter B.')

def read_bets(path):
    d=pd.read_csv(path,dtype=str)
    d.columns=[c.strip() for c in d.columns]
    key=next((c for c in d if c.lower()=='bout_id'),None)
    if key: keys=d[key].str.strip()
    else:
        lookup={c.lower().replace('_',' ').strip():c for c in d}
        required=['date','fighter a','fighter b']
        if not all(x in lookup for x in required):
            raise ValueError(f'{path}: need bout_id or date, Fighter A, Fighter B; found {list(d)}')
        date=pd.to_datetime(d[lookup['date']],errors='coerce').dt.strftime('%Y-%m-%d').fillna('INVALID_DATE')
        f1=d[lookup['fighter a']].fillna('').str.strip().str.casefold()
        f2=d[lookup['fighter b']].fillna('').str.strip().str.casefold()
        keys=date+'|'+pd.concat([f1,f2],axis=1).min(axis=1)+'|'+pd.concat([f1,f2],axis=1).max(axis=1)
    return d,keys
if a.bets_one and a.bets_two:
    d1,k1=read_bets(a.bets_one);d2,k2=read_bets(a.bets_two)
    s1=set(k1);s2=set(k2)
    print('First rows:',len(d1),'second rows:',len(d2))
    print('Shared:',len(s1&s2),'only first:',len(s1-s2),'only second:',len(s2-s1))
    print('\nFirst-only examples:');print(d1[k1.isin(s1-s2)].head(20).to_string(index=False))
    print('\nSecond-only examples:');print(d2[k2.isin(s2-s1)].head(20).to_string(index=False))
    # Compare shared columns for identical bout keys.
    x=d1.assign(_key=k1).drop_duplicates('_key').set_index('_key')
    y=d2.assign(_key=k2).drop_duplicates('_key').set_index('_key')
    shared=sorted(s1&s2)
    for c in sorted(set(x.columns)&set(y.columns)):
        if c.lower() in ('date','fighter a','fighter b','bout_id'):continue
        diff=x.loc[shared,c].fillna('').astype(str)!=y.loc[shared,c].fillna('').astype(str)
        if diff.any():
            print(f'Changed {c}: {diff.sum()} / {len(shared)} shared bets')
            print(pd.DataFrame({'first':x.loc[shared,c][diff],'second':y.loc[shared,c][diff]}).head(5).to_string())
print('\nRead-only audit complete. No CSV files modified.')
