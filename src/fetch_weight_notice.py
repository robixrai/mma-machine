"""Flag missed weight and replacements from Wikipedia UFC event pages (2022 onwards).

Save in src/.   pip install requests beautifulsoup4
  python fetch_weight_notice.py
Writes data/processed/ufc_weight_notice.csv. Flags need checking by hand.
"""
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

PROC = Path(__file__).resolve().parent.parent / 'data' / 'processed'
CACHE = PROC / 'wiki_cache'
OUT = PROC / 'ufc_weight_notice.csv'
START = '2022-01-01'
HEADERS = {'User-Agent': 'mma-research-script/1.0 (personal project) robixrai@gmail.com'}

MISSED = re.compile(r'missed weight|miss(?:ed)? the .{0,30}limit|failed to make weight|'
                    r'weighed in (?:at|heavy)|came in (?:at|heavy)|pounds? over', re.I)
REPLACE = re.compile(r'replaced by|replacement|short[- ]notice|stepped in', re.I)
OVER = re.compile(r'((?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)'
                  r'(?: and a (?:half|quarter))?) pounds? (?:\([^)]*\) )?(?:over|above|heavy)', re.I)


def plain(text):
    text = unicodedata.normalize('NFKD', str(text).casefold())
    return ''.join(c for c in text if not unicodedata.combining(c))


def page(title):
    CACHE.mkdir(exist_ok=True)
    file = CACHE / (re.sub(r'\W+', '_', title) + '.html')
    if not file.exists():
        for attempt in range(5):
            r = requests.get('https://en.wikipedia.org/w/api.php', headers=HEADERS, timeout=30,
                             params=dict(action='parse', page=title, prop='text', redirects=1,
                                         format='json', formatversion=2))
            if r.status_code != 429:
                break
            wait = r.headers.get('Retry-After', '')
            wait = int(wait) if wait.isdigit() else 60 * (attempt + 1)
            print(f'Rate limited, waiting {wait}s')
            time.sleep(wait)
        r.raise_for_status()
        file.write_text(r.json()['parse']['text'], encoding='utf-8')
        time.sleep(5)  # slower, to stay under the limit
    soup = BeautifulSoup(file.read_text(encoding='utf-8'), 'html.parser')
    for tag in soup.select('sup, style'):
        tag.decompose()
    return soup


def event_list():
    """(date, article title) for every row of the event list that links to a page."""
    events = []
    for row in page('List of UFC events').select('table tr'):
        found = re.search(r'[A-Z][a-z]{2} \d{1,2}, \d{4}', row.get_text(' '))
        link = next((a for a in row.select('a[href^="/wiki/"]')
                     if a.get('title', '').startswith(('UFC', 'The Ultimate Fighter'))), None)
        if found and link:
            events.append((pd.to_datetime(found.group()), link['title']))
    return events


def flags(sentence, fighters):
    """Yield (kind, fighter_name, needs_check) for one sentence."""
    text = plain(sentence)
    hits = []
    for name in fighters:
        full = plain(name)
        match = re.search(r'\b' + re.escape(full) + r'\b', text)
        if not match:  # Wikipedia often uses the surname alone
            match = re.search(r'\b' + re.escape(full.split()[-1]) + r'\b', text)
        if match:
            hits.append((match.start(), name))
    for kind, pattern in (('missed_weight', MISSED), ('replacement', REPLACE)):
        found = pattern.search(text)
        if not found:
            continue
        if kind == 'missed_weight':   # the person who missed is named before the phrase
            picked = [n for pos, n in hits if pos < found.start()]
        else:                         # "replaced by X": X is the late arrival
            after = [(pos, n) for pos, n in hits if pos > found.start()]
            picked = [min(after)[1]] if 'replaced by' in found.group() and after else [n for _, n in hits]
        if not picked:
            yield kind, None, True
        for name in picked:
            yield kind, name, len(picked) > 1 or len(hits) > 2


def main():
    pre = pd.read_csv(PROC / 'ufc_prefight.csv', dtype=str)
    pre['day'] = pd.to_datetime(pre.date).dt.normalize()
    pre = pre[pre.day >= START]
    events = [e for e in event_list() if pd.Timestamp(START) <= e[0] <= pre.day.max()]
    print(len(events), 'event pages')

    rows, failed = [], []
    for date, title in sorted(events):
        card = pre[(pre.day - date).abs() <= pd.Timedelta(days=1)]
        if card.empty:
            continue
        fighters = {}
        for r in card.itertuples():
            fighters[r.A] = (r.bout_id, r.A_id)
            fighters[r.B] = (r.bout_id, r.B_id)
        try:
            soup = page(title)
        except Exception as exc:
            failed.append(f'{title}: {exc}')
            continue
        for block in soup.select('p, li'):
            paragraph = ' '.join(block.get_text().split())
            for sentence in re.split(r'(?<=[.!?]) (?=[A-Z])', paragraph):
                for kind, name, check in flags(sentence, fighters):
                    bout_id, fighter_id = fighters.get(name, ('', ''))
                    over = OVER.search(sentence) if kind == 'missed_weight' else None
                    rows.append(dict(date=date.date(), bout_id=bout_id, fighter_id=fighter_id,
                                     fighter=name or '', kind=kind,
                                     pounds_over=over.group(1) if over else '',
                                     needs_check=check, sentence=sentence,
                                     source='https://en.wikipedia.org/wiki/' + title.replace(' ', '_')))
        print(date.date(), title)

    out = pd.DataFrame(rows).drop_duplicates(['date', 'fighter', 'kind', 'sentence']) if rows else pd.DataFrame()
    out.to_csv(OUT, index=False, encoding='utf-8-sig')
    if rows:
        matched = out[out.bout_id != ''].drop_duplicates(['bout_id', 'fighter_id', 'kind'])
        print('\nUnique fighter-bouts flagged, by year:')
        print(matched.groupby([pd.to_datetime(matched.date).dt.year, 'kind']).size().unstack(fill_value=0))
        print('Sentences with no fighter matched:', (out.bout_id == '').sum())
    print('Saved', OUT)
    if failed:
        print('Failed pages:', *failed, sep='\n')


if __name__ == '__main__':
    main()
