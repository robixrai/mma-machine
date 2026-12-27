"""Read-only audit of UFC odds provenance. Run from the repository root."""
from pathlib import Path
from collections import Counter
import csv
import json
import re

ROOT = Path.cwd()
TARGET = ROOT / 'data' / 'processed' / 'ufc_odds.csv'
TERMS = re.compile(r'ufc_odds|open_source|close_source|price_kind|existing_assumed_close|fair_equivalent_only|A_open_prob|A_close_prob|ufcdata|ufc_clean', re.I)

def read_csv(path):
    with path.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)

def show_counts(rows, key):
    for value, n in Counter(row.get(key) or '<blank>' for row in rows).most_common():
        print(f'    {value}: {n}')

print('=== UFC ODDS PROVENANCE AUDIT ===')
print('Project root:', ROOT)
if not TARGET.exists():
    print('ERROR: data/processed/ufc_odds.csv not found. Run this script from the project root.')
    raise SystemExit(1)
cols, rows = read_csv(TARGET)
print('\n=== TARGET CSV ===')
print('Rows:', len(rows))
print('Columns:', ', '.join(cols))
for key in ['open_source', 'close_source', 'price_kind']:
    if key in cols:
        print(key + ':')
        show_counts(rows, key)
print('\nSource combinations:')
for combination, n in Counter((r.get('open_source') or '<blank>', r.get('close_source') or '<blank>', r.get('price_kind') or '<blank>') for r in rows).most_common():
    print(f'  {n}: {combination}')

print('\n=== RELATED CSV COLUMNS ===')
for p in sorted((ROOT / 'data').rglob('*.csv')):
    if p == TARGET:
        continue
    try:
        with p.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
            header = next(csv.reader(f), [])
        matching = [c for c in header if re.search(r'odd|open|clos|source|prob|fight_id|bout_id', c, re.I)]
        if matching:
            print(p.relative_to(ROOT), ':', ', '.join(matching[:45]))
    except Exception as e:
        print('Could not inspect', p, str(e))

print('\n=== CODE / NOTEBOOK REFERENCES (up to 120 lines) ===')
hits = 0
for p in sorted(ROOT.rglob('*')):
    if not p.is_file() or p.suffix.lower() not in {'.py', '.ipynb', '.md', '.txt', '.toml', '.yaml', '.yml'}:
        continue
    if any(part in {'.git', '.venv', 'venv', 'node_modules', '__pycache__', '.ipynb_checkpoints'} for part in p.parts):
        continue
    if p.name == Path(__file__).name or p.stat().st_size > 4_000_000:
        continue
    try:
        if p.suffix == '.ipynb':
            notebook = json.loads(p.read_text(encoding='utf-8'))
            lines = []
            for cell_no, cell in enumerate(notebook.get('cells', []), 1):
                if cell.get('cell_type') == 'code':
                    lines += [(f'cell {cell_no}, line {i}', line.rstrip()) for i, line in enumerate(''.join(cell.get('source', [])).splitlines(), 1)]
        else:
            lines = [(f'line {i}', line.rstrip()) for i, line in enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1)]
        matches = [(pos, text) for pos, text in lines if TERMS.search(text)]
        if matches:
            print('\nFILE:', p.relative_to(ROOT))
            for pos, text in matches[:25]:
                print(f'  {pos}: {text[:240]}')
                hits += 1
                if hits >= 120:
                    break
        if hits >= 120:
            print('\n[Output capped at 120 lines]')
            break
    except Exception as e:
        print('Could not inspect', p, str(e))
print('\n=== END ===')
