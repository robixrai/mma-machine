from pathlib import Path
import pandas as pd
import numpy as np

def root_path(root=None):
    p=Path(root or Path.cwd()).resolve()
    for q in (p,*p.parents):
        if (q/'data/processed').is_dir(): return q
    raise FileNotFoundError('Run inside mma-machine or supply --root')

def read(path):
    d=pd.read_csv(path,dtype='string',encoding='utf-8-sig')
    k=d.bout_id.str.strip()
    if k.isna().any() or k.eq('').any() or k.duplicated().any(): raise ValueError(f'Invalid IDs: {path}')
    return d.assign(bout_id=k).set_index('bout_id')

def load_features(root=None):
    return read(root_path(root)/'data/processed/ufc_features.csv')

def load_training(root=None):
    root=root_path(root); x=load_features(root); y=read(root/'data/processed/ufc_labels.csv')
    if len(y.index.difference(x.index)): raise ValueError('Labels without features')
    x=x.loc[x.index.isin(y.index)].copy(); y=y.loc[x.index]
    if not y.target_A_win.isin(['0','1']).all(): raise ValueError('Invalid targets')
    return x,y
