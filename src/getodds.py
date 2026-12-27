"""Fetch UFCalendar opening/closing odds for your incomplete fights.

Keep next to fetch_missing_odds.py and your manager. Never edits ufc_odds.csv.
  pip install ufcalendar     and set env var UFCAL_API_KEY
  python fetch_ufcalendar_odds.py --limit 1
"""
import argparse
from datetime import timedelta

import pandas as pd
from ufcalendar import FightAPI

from fetch_missing_odds import incomplete
from oddsmanager import Manager, PROC, atomic_csv, norm  # match your filename

OUT = PROC / 'ufcal_fetched'


def price(fight, point, side):
    return ((fight.get(point) or {}).get(side) or {}).get('american')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=1, help='number of dates, newest first')
    args = ap.parse_args()

    m = Manager()
    fights = incomplete(m)
    if fights.empty:
        print('Nothing missing.')
        return
    api = FightAPI()
    OUT.mkdir(exist_ok=True)
    old = fights[fights.date.map(lambda d: 2012 <= d.year and d.isoformat() < '2021-04-01')]
    days = old.date.value_counts().index.tolist()
    days = [d for d in days if not (OUT / f'{d}.csv').exists()]

    for day in days[:args.limit]:
        cards = {}
        events = api.events(org='ufc', from_date=str(day - timedelta(days=1)),
                            to_date=str(day + timedelta(days=1)))
        for ev in events:
            for f in api.event_odds(ev['slug'])['fights']:
                names = frozenset(norm(f[k]['name']) for k in ('fighter_a', 'fighter_b'))
                cards[names] = f

        rows, unmatched = [], []
        for row in fights[fights.date == day].itertuples():
            p = m.pre.loc[row.bout_id]
            f = cards.get(frozenset((norm(p.A), norm(p.B))))
            if f is None:
                unmatched.append(row.fight)
                continue
            # Put the API's prices in your A/B order.
            a, b = ('a', 'b') if norm(f['fighter_a']['name']) == norm(p.A) else ('b', 'a')
            rows.append(dict(
                bout_id=row.bout_id, date=day, A=p.A, B=p.B,
                A_open=price(f, 'opening', a), B_open=price(f, 'opening', b),
                A_close=price(f, 'closing', a), B_close=price(f, 'closing', b),
                close_sources=(f.get('closing') or {}).get('sources')))

        if rows:
            atomic_csv(pd.DataFrame(rows), OUT / f'{day}.csv')
        print(f'{day}: matched {len(rows)}; unmatched: {unmatched or "none"}')


if __name__ == '__main__':
    main()