"""List events with incomplete odds; optionally fetch them from BestFightOdds via Apify.

Put next to your manager file. Never edits ufc_odds.csv.
  python fetch_missing_odds.py                    # list only (free)
  python fetch_missing_odds.py --fetch --limit 1  # fetch newest card (costs money)
Needs: pip install requests, and env var APIFY_TOKEN.
"""
import argparse
import os
from datetime import timedelta

import pandas as pd
import requests

from oddsmanager import Manager, PROC, atomic_csv, norm  # match your filename

URL = 'https://api.apify.com/v2/acts/artsiom_k~bestfightodds-scraper/run-sync-get-dataset-items'
EVENTS = PROC / 'ufc_missing_events.csv'
OUT = PROC / 'bfo_fetched'


def incomplete(m):
    """One row per fight date that has at least one fight missing open or close."""
    rows = []
    for bid in m.missing('either'):
        p = m.pre.loc[bid]
        if pd.notna(p.day):
            rows.append(dict(date=p.day.date(), bout_id=bid, fight=f'{p.A} vs {p.B}'))
    return pd.DataFrame(rows, columns=['date', 'bout_id', 'fight'])


def fetch(day, token):
    # One day either side, in case the two sources date a card differently.
    body = dict(entityType='odds', promotions=['ufc'],
                dateFrom=str(day - timedelta(days=1)), dateTo=str(day + timedelta(days=1)),
                consensus='moneyline', includeProps=False, maxItems=None, mode='full')
    r = requests.post(URL, json=body, headers={'Authorization': f'Bearer {token}'}, timeout=330)
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--limit', type=int, default=1, help='number of cards, newest first')
    args = ap.parse_args()

    fights = incomplete(Manager())
    if fights.empty:
        print('Nothing missing.')
        return
    atomic_csv(fights, EVENTS)
    counts = fights.groupby('date').size().sort_index(ascending=False)
    print(counts.to_string())
    print(f'{len(fights)} fights across {len(counts)} dates -> {EVENTS}')
    if not args.fetch:
        return

    token = os.environ.get('APIFY_TOKEN')
    if not token:
        raise SystemExit('Set APIFY_TOKEN first.')
    OUT.mkdir(exist_ok=True)
    todo = [d for d in counts.index if not (OUT / f'{d}.csv').exists()]
    for day in todo[:args.limit]:
        items = fetch(day, token)
        if not items:
            print(day, 'no results')
            continue
        frame = pd.json_normalize(items)
        atomic_csv(frame, OUT / f'{day}.csv')
        found = {norm(x.get('selection')) for x in items}
        wanted = fights[fights.date == day]
        unmatched = [f for f in wanted.fight
                     if not all(norm(n) in found for n in f.split(' vs '))]
        print(f'{day}: {len(frame)} rows saved; unmatched fights: {unmatched or "none"}')


if __name__ == '__main__':
    main()