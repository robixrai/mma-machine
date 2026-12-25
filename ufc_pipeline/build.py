from pathlib import Path
import argparse, json, os, tempfile, hashlib
import pandas as pd
import numpy as np
from data_loader import root_path,read

def build(root=None):
    p=root_path(root)/'data/processed'
    pre,odds,lab=[read(p/f'ufc_{s}.csv') for s in ('prefight','odds','labels')]
    for d in (odds,lab):
        if set(d.index)!=set(pre.index): raise ValueError('Input IDs differ; rebuild upstream first')
    if set(pre)&set(odds) or (set(pre)|set(odds))&set(lab): raise ValueError('Overlapping feature/label columns')
    x=pre.join(odds,validate='one_to_one')
    for phase in ('open','close'):
        a,b=[pd.to_numeric(x[f'{s}_{phase}_prob'],errors='raise') for s in 'AB']
        if not a.isna().equals(b.isna()) or not a.dropna().between(0,1,inclusive='neither').all() or not b.dropna().between(0,1,inclusive='neither').all() or not np.allclose((a+b).dropna(),1,atol=.001): raise ValueError('Invalid '+phase+' probabilities')
    if not lab.target_A_win.isin(['0','1']).all(): raise ValueError('Invalid labels')
    dest=p/'ufc_features.csv'
    with tempfile.NamedTemporaryFile(dir=p,delete=False) as f: tmp=Path(f.name)
    try:
        x.to_csv(tmp,encoding='utf-8-sig'); pd.testing.assert_frame_equal(read(tmp),x)
        os.replace(tmp,dest)
    finally: tmp.unlink(missing_ok=True)
    manifest={'rows':len(x),'columns':len(x.columns)+1,'first':str(x.date.min()),'last':str(x.date.max()),'inputs':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [p/'ufc_prefight.csv',p/'ufc_odds.csv',p/'ufc_labels.csv']},'features_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (p/'ufc_features_manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--root'); build(a.parse_args().root)
