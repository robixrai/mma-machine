"""Fetch upcoming UFC fights and odds from UFCalendar and link fighters to your IDs.

Run from the project root:
  python ufc_pipeline/upcoming.py --events   fetch and save the event list
  python ufc_pipeline/upcoming.py            refresh odds using the saved list
  python ufc_pipeline/upcoming.py --next     next card only (1 request)
Needs the UFCALENDAR_API_KEY environment variable. Standard library only.
"""
import csv, json, os, re, sys, unicodedata, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from difflib import get_close_matches
from pathlib import Path

API = "https://api.ufcalendar.com/v1"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
PREFIGHT = DATA / "ufc_prefight.csv"
OUTPUT = DATA / "ufc_upcoming.csv"
FIGHTER_MAP = DATA / "ufcal_fighter_map.csv"   # fill in fighter_id by hand for unmatched names
EVENTS = DATA / "ufcal_events.json"
LOOKBACK_DAYS = 14                             # revisit recent cards to pick up closing odds

FIELDS = ["fight_id", "event_slug", "event_name", "event_start_utc", "status",
          "A", "B", "A_id", "B_id", "A_ufcal_id", "B_ufcal_id",
          "A_open", "B_open", "A_open_prob", "B_open_prob",
          "A_current", "B_current", "A_current_prob", "B_current_prob",
          "A_close", "B_close", "A_close_prob", "B_close_prob",
          "opened_at", "current_at", "closed_at", "fetched_at"]
MAP_FIELDS = ["ufcal_id", "name", "fighter_id", "suggestions"]


def get(path, **params):
    key = os.environ.get("UFCALENDAR_API_KEY")
    if not key:
        sys.exit("Set the UFCALENDAR_API_KEY environment variable first.")
    url = f"{API}{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}",
                                               "User-Agent": "ufc-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def upcoming_events():
    since = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).date().isoformat()
    params = {"org": "ufc", "from": since, "limit": 50}
    events = []
    while True:
        page = get("/events", **params)
        events += page["data"]
        cursor = (page.get("meta", {}).get("pagination") or {}).get("next_cursor")
        if not cursor:
            return events
        params["cursor"] = cursor


def load_events(refresh):
    """Use the saved event list; only call the API if asked to or if there is none."""
    if refresh or not EVENTS.exists():
        events = upcoming_events()
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = EVENTS.with_suffix(".tmp")
        tmp.write_text(json.dumps(events), encoding="utf-8")
        tmp.replace(EVENTS)
        print(f"Saved {len(events)} events to {EVENTS.name}")
    else:
        age = (datetime.now().timestamp() - EVENTS.stat().st_mtime) / 86400
        if age > 7:
            print(f"Event list is {age:.0f} days old; run with --events to update it.")
    since = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).date().isoformat()
    events = json.loads(EVENTS.read_text(encoding="utf-8"))
    return [e for e in events if (e.get("starts_at") or "9999") >= since]


def normalise(name):
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z0-9 ]", " ", text.replace("'", "").replace(".", "")).split()
    return " ".join(w for w in words if w not in {"jr", "sr", "ii", "iii", "iv"})


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class Matcher:
    def __init__(self):
        if not PREFIGHT.exists():
            sys.exit(f"Cannot find {PREFIGHT}")
        self.names = {}
        for row in read_csv(PREFIGHT):
            for side in "AB":
                self.names.setdefault(normalise(row[side]), set()).add(row[f"{side}_id"])
        # Second index ignores word order and spacing (e.g. family-name-first).
        self.loose = {}
        for name, ids in self.names.items():
            self.loose.setdefault("".join(sorted(name.split())), set()).update(ids)
        self.map = {r["ufcal_id"]: r for r in read_csv(FIGHTER_MAP)}

    def match(self, fighter):
        ufcal_id, name = str(fighter["id"]), fighter["name"]
        saved = self.map.get(ufcal_id)
        if saved and saved["fighter_id"]:
            return saved["fighter_id"]
        key = normalise(name)
        ids = self.names.get(key) or self.loose.get("".join(sorted(key.split()))) or set()
        fighter_id = next(iter(ids)) if len(ids) == 1 else ""   # never guess between two
        if ids and not fighter_id:
            hints = " | ".join(f"{key}={i}" for i in sorted(ids))
        else:
            hints = " | ".join(f"{n}={'/'.join(sorted(self.names[n]))}"
                               for n in get_close_matches(key, self.names, 3, 0.75))
        self.map[ufcal_id] = {"ufcal_id": ufcal_id, "name": name, "fighter_id": fighter_id,
                              "suggestions": "" if fighter_id else hints}
        return fighter_id


def odds_columns(point, label):
    """American odds and no-vig probability for both corners; blank if unpriced."""
    point = point or {}
    fair = point.get("fair_probability_a")
    out = {}
    for side in "AB":
        price = (point.get(side.lower()) or {}).get("american")
        out[f"{side}_{label}"] = "" if price is None else price
        prob = "" if fair is None else fair if side == "A" else 1 - fair
        out[f"{side}_{label}_prob"] = "" if prob == "" else round(prob, 4)
    return out


def swap_corners(row):
    out = dict(row)
    for key in row:
        if key == "A" or key.startswith("A_"):
            other = "B" + key[1:]
            out[key], out[other] = row[other], row[key]
    return out


def build_row(event, fight, old, matcher, now):
    a, b = fight["fighter_a"], fight["fighter_b"]
    row = {"fight_id": str(fight["fight_id"]), "event_slug": event["slug"],
           "event_name": event.get("title", ""), "event_start_utc": event.get("starts_at", ""),
           "status": fight.get("status", ""), "A": a["name"], "B": b["name"],
           "A_id": matcher.match(a), "B_id": matcher.match(b),
           "A_ufcal_id": str(a["id"]), "B_ufcal_id": str(b["id"]), "fetched_at": now}
    for label, key, stamp in (("open", "opening", "opened_at"),
                              ("current", "consensus", "current_at"),
                              ("close", "closing", "closed_at")):
        row.update(odds_columns(fight.get(key), label))
        row[stamp] = (fight.get(key) or {}).get("recorded_at") or ""

    # Until the fight settles, "close" is just the latest line and moves on every run.
    if not fight.get("closing"):
        row.update(odds_columns(fight.get("consensus"), "close"))
        row["closed_at"] = row["current_at"]

    if old:
        if old["A_ufcal_id"] == row["B_ufcal_id"] and old["B_ufcal_id"] == row["A_ufcal_id"]:
            old = swap_corners(old)
        if (old["A_ufcal_id"], old["B_ufcal_id"]) == (row["A_ufcal_id"], row["B_ufcal_id"]):
            # First opening line we saw wins; never blank out odds we already have.
            if old["A_open"]:
                for k in ("A_open", "B_open", "A_open_prob", "B_open_prob", "opened_at"):
                    row[k] = old[k]
            for k in FIELDS[FIELDS.index("A_open"):-1]:
                if row[k] == "":
                    row[k] = old[k]
        else:
            print(f"  Matchup changed: {old['A']} vs {old['B']} -> {row['A']} vs {row['B']}")
    return row


def main():
    refresh = "--events" in sys.argv[1:]
    if refresh:
        try:
            load_events(True)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            sys.exit(f"Could not fetch events, nothing changed: {exc}")
        return
    matcher = Matcher()
    rows = {r["fight_id"]: r for r in read_csv(OUTPUT)}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        events = load_events(False)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        sys.exit(f"Could not fetch events, nothing changed: {exc}")

    if "--next" in sys.argv[1:]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
        events = sorted((e for e in events
                         if (e.get("starts_at") or "") >= cutoff
                         and e.get("status") not in ("cancelled", "postponed")),
                        key=lambda e: e["starts_at"])[:1]
        if not events:
            sys.exit("No upcoming card in the saved list; run with --events.")

    # A past card is only worth a request if we tracked it and still lack a final result.
    today = datetime.now(timezone.utc).date().isoformat()
    pending = {r["event_slug"] for r in rows.values()
               if r["status"] not in ("completed", "no_contest", "cancelled", "removed")}
    events = [e for e in events
              if (e.get("starts_at") or "9999") >= today or e["slug"] in pending]

    failed = 0
    for event in events:
        if event.get("status") in ("cancelled", "postponed"):
            for r in rows.values():
                if r["event_slug"] == event["slug"]:
                    r["status"] = event["status"]
            continue
        try:
            reply = get(f"/events/{urllib.parse.quote(event['slug'])}/odds")
            raw = DATA / "ufcal_raw"       # keep a copy so a paid request is never lost
            raw.mkdir(parents=True, exist_ok=True)
            (raw / f"{event['slug']}.json").write_text(json.dumps(reply), encoding="utf-8")
            fights = reply["data"]["fights"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            print(f"  Skipped {event['slug']}: {exc}")
            failed += 1
            if getattr(exc, "code", None) in (401, 429):
                break                      # bad key or out of quota: stop spending calls
            continue
        seen = set()
        for fight in fights:
            fid = str(fight["fight_id"])
            rows[fid] = build_row(event, fight, rows.get(fid), matcher, now)
            seen.add(fid)
        if fights:                         # an empty reply must not wipe a card
            for fid, r in rows.items():
                if r["event_slug"] == event["slug"] and fid not in seen:
                    r["status"] = "removed"
        print(f"{event.get('title')}: {len(fights)} fights")

    DATA.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT, FIELDS, sorted(rows.values(),
                                     key=lambda r: (r["event_start_utc"], r["event_slug"])))
    write_csv(FIGHTER_MAP, MAP_FIELDS, matcher.map.values())
    unmatched = sum(not r["fighter_id"] for r in matcher.map.values())
    print(f"\nSaved {len(rows)} fights to {OUTPUT}")
    print(f"{unmatched} fighters unmatched (see {FIGHTER_MAP.name}); {failed} events failed")


if __name__ == "__main__":
    main()
