"""Rebuild in an isolated copy. Never publish upstream changes automatically."""
import argparse, shutil, subprocess, sys, tempfile
from pathlib import Path
from data_loader import root_path

a=argparse.ArgumentParser(); a.add_argument('--root'); a.add_argument('--output',required=True); a.add_argument('--all-history',action='store_true'); args=a.parse_args(); root=root_path(args.root); dest=Path(args.output).resolve()
if dest.exists(): raise FileExistsError(dest)
if root==dest or root in dest.parents: raise ValueError('Choose a staging folder outside the project')
shutil.copytree(root/'data',dest/'data')
here=Path(__file__).resolve().parent
s=(here/'rebuild_history.py').read_text()
if args.all_history: s=s.replace('FIRST_ML_DAY = pd.Timestamp("2010-03-21")','FIRST_ML_DAY = pd.Timestamp("1993-01-01")')
(dest/'rebuild_history.py').write_text(s,encoding='utf-8')
for script in [dest/'rebuild_history.py',here/'odds_processing.py',here/'build.py']:
    subprocess.run([sys.executable,str(script)],cwd=dest,check=True)
print('Staged candidate only:',dest)
