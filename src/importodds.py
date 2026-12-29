"""Fill missing odds in ufc_odds.csv from data/processed/ufcal_fetched.

  python import_ufcalendar_odds.py          # preview, writes nothing
  python import_ufcalendar_odds.py --save   # write
Never overwrites existing prices. Uses no API requests.
"""
import argparse

import pandas as pd

from oddsmanager import Manager, PROC, pair  # match your filename

FETCHED = PROC / 'ufcal_fetched'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save', action='store_true')
    args = ap.parse_args()

    m = Manager()
    filled = {'open': 0, 'close': 0}
    skipped = []
    for path in sorted(FETCHED.glob('*.csv')):
        frame = pd.read_csv(path, encoding='utf-8-sig', dtype={'bout_id': str})
        for r in frame.to_dict('records'):
            bid = r['bout_id']
            if bid not in m.odds.index:
                skipped.append(f'{path.name}: unknown bout {bid}')
                continue
            for phase in ('open', 'close'):
                if m.odds.loc[bid, [f'A_{phase}_prob', f'B_{phase}_prob']].notna().all():
                    continue  # already have it
                aa, bb = r[f'A_{phase}'], r[f'B_{phase}']
                try:
                    pa, pb = pair(aa, bb)
                except (ValueError, TypeError):
                    skipped.append(f'{r["date"]} {r["A"]} vs {r["B"]} ({phase}): {aa} / {bb}')
                    continue
                filled[phase] += 1
                if not args.save:
                    continue
                before = m.odds.copy(deep=True)
                m.odds.at[bid, f'A_{phase}_prob'] = pa
                m.odds.at[bid, f'B_{phase}_prob'] = pb
                m.odds.at[bid, f'{phase}_source'] = 'ufcalendar'
                if phase == 'close':
                    m.odds.at[bid, 'A_odds'] = aa
                    m.odds.at[bid, 'B_odds'] = bb
                    m.odds.at[bid, 'price_kind'] = 'ufcalendar_consensus_close'
                try:
                    # Writes ufc_odds.csv and adds a line to your edit log.
                    m.save_edit(bid, phase, aa, bb, pa, pb, 'ufcalendar', before)
                except Exception:
                    print(f'Stopped at bout {bid} ({phase}); check ufc_odds.csv and the log.')
                    raise

    if skipped:
        print('Skipped (blank, unusual or unknown):')
        print('\n'.join(skipped))
    verb = 'Filled' if args.save else 'Would fill'
    print(f'{verb}: {filled["open"]} opening, {filled["close"]} closing')


if __name__ == '__main__':
    main()