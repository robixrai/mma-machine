from pathlib import Path
from collections import defaultdict
from tempfile import NamedTemporaryFile
import hashlib
import re
import unicodedata
import numpy as np
import pandas as pd

ROOT = None  # Example for a custom path on Windows: Path(r"C:\path\to\mma-machine")
WRITE_OUTPUTS = True
DEV_END = pd.Timestamp("2026-03-28")
OLD_END = pd.Timestamp("2021-03-20")
TRAIN_END = pd.Timestamp("2021-12-31")
FIRST_ML_DAY = pd.Timestamp("2010-03-21")
# Add only verified name variants here, using the official spelling on the right.
# If two different people share a name, leave it unresolved and check IDs by fight.
ALIASES = {
    "da un jung": "da woon jung",
    "da-un jung": "da woon jung",
    "alessandro ricci": "alex ricci",
    "an ying wang": "anying wang",
    "brianna van buren": "brianna fortino",
    "chanmi jeon": "chan-mi jeon",
    "danaa batgerel": "batgerel danaa",
    "elizeu dos santos": "elizeu zaleski dos santos",
    "emily peters kagan": "emily kagan",
    "grigorii popov": "grigory popov",
    "heili alateng": "alatengheili",
    "jimmy wallhead": "jim wallhead",
    "joe gigliotti": "joseph gigliotti",
    "juan puig": "juan manuel puig",
    "junior hernandez": "ramiro hernandez",
    "kai kara france": "kai kara-france",
    "leonardo augusto leleco": "leonardo guimaraes",
    "mizuki inoue": "mizuki",
    "montserrat rendon": "montse rendon",
    "raphael pessoa nunes": "raphael pessoa",
    "rocco martin": "anthony rocco martin",
    "roldan sangcha-an": "roldan sangcha'an",
    "rong zhu": "rongzhu",
    "wendell oliveira": "wendell oliveira marques",
    "alekander volkov": "alexander volkov",
    "alex munoz": "alexander munoz",
    "ali qaisi": "ali alqaisi",
    "aori qileng": "aoriqileng",
    "caludia gadelha": "claudia gadelha",
    "caludio puelles": "claudio puelles",
    "cheyanne buys": "cheyanne vlismas",
    "derrick": "derrick krantz",
    "humberto brown": "humberto brown morrison",
    "isabela de pauda": "isabela de padua",
    "jim crute": "jimmy crute",
    "joshua culibao": "josh culibao",
    "jun yong park": "junyong park",
    "kalinn williams": "khaos williams",
    "krzystof jotko": "krzysztof jotko",
    "luci pudilova": "lucie pudilova",
    "luiz garagorri": "eduardo garagorri",
    "montserrat conejo": "montserrat conejo ruiz",
    "na liang": "liang na",
    "ode obsourne": "ode osbourne",
    "omar antonio morales ferrer": "omar morales",
    "peter yan": "petr yan",
    "philip rowe": "phil rowe",
    "phillip hawes": "phil hawes",
    "rodolfo rubio": "rodolfo rubio perez",
    "vernon ramos": "vernon ramos ho",
    "vincente luque": "vicente luque",
    "youssef zalel": "youssef zalal",
    "zhalgas zhamagulov": "zhalgas zhumagulov",
    "zu anyanwu": "azunna anyanwu",
}
# Optional per-bout override, with the 16-character codes from the UFCStats URLs.
# Example format: {("fight_code", "fighter name"): "fighter_code"}
BOUT_IDS = {
    # bruno silva: 294aa7... is the 5'4" flyweight, 12ebd7... is the 6'0" middleweight
    ("57ff0eb2351979c4", "bruno silva"): "294aa73dbf37d281",
    ("1a2d13834696c4ab", "bruno silva"): "294aa73dbf37d281",
    ("dbb5d682a2d7f584", "bruno silva"): "294aa73dbf37d281",
    ("55bf7f19a132e0fc", "bruno silva"): "294aa73dbf37d281",
    ("b381dc272b32ce03", "bruno silva"): "294aa73dbf37d281",
    ("c3af2b6ab1262fef", "bruno silva"): "294aa73dbf37d281",
    ("94541dd979e0b4bd", "bruno silva"): "294aa73dbf37d281",
    ("1a635a5e4551e7d5", "bruno silva"): "294aa73dbf37d281",
    ("b6a87389bdc36a00", "bruno silva"): "294aa73dbf37d281",
    ("668a44403a130043", "bruno silva"): "294aa73dbf37d281",
    ("fc9168fd102e2e66", "bruno silva"): "294aa73dbf37d281",
    ("20d74ed23d3e9b3a", "bruno silva"): "294aa73dbf37d281",
    ("c9ebf0a49e7c2d75", "bruno silva"): "294aa73dbf37d281",
    ("bb1ac382e0277b3f", "bruno silva"): "12ebd7d157e91701",
    ("fefa96b6d939ffea", "bruno silva"): "12ebd7d157e91701",
    ("9039762cb9f4abdb", "bruno silva"): "12ebd7d157e91701",
    ("226884e46a10865d", "bruno silva"): "12ebd7d157e91701",
    ("38b6ef176439c39b", "bruno silva"): "12ebd7d157e91701",
    ("d00d5ef4ae0ac01b", "bruno silva"): "12ebd7d157e91701",
    ("9124740fe7816d70", "bruno silva"): "12ebd7d157e91701",
    ("539732694ab2c8d6", "bruno silva"): "12ebd7d157e91701",
    ("77992b8727382373", "bruno silva"): "12ebd7d157e91701",
    ("bde635a4f345bc3e", "bruno silva"): "12ebd7d157e91701",
    ("6ecfa439ef900bcc", "bruno silva"): "12ebd7d157e91701",
    # jean silva -> the 27-30 year old
    ("0494ebcee93e717b", "jean silva"): "52ef95b5860fb28c",
    ("2b7883b304b3df1c", "jean silva"): "52ef95b5860fb28c",
    ("54de03e04f571735", "jean silva"): "52ef95b5860fb28c",
    ("8ef7723b6a8b45e1", "jean silva"): "52ef95b5860fb28c",
    ("8c540eb4afe8c43e", "jean silva"): "52ef95b5860fb28c",
    ("de1a3734be60e6a1", "jean silva"): "52ef95b5860fb28c",
    ("836a188a90e479a5", "jean silva"): "52ef95b5860fb28c",
    ("034c04e480d87b8f", "jean silva"): "52ef95b5860fb28c",
    # michael mcdonald -> the one aged 20 at his 2011 debut
    ("c67473192bda50d8", "michael mcdonald"): "d0314416a7f26527",
    ("556952a9520d0ae0", "michael mcdonald"): "d0314416a7f26527",
    ("52f77a9f9eb66ab7", "michael mcdonald"): "d0314416a7f26527",
    ("33a93002fef6c89d", "michael mcdonald"): "d0314416a7f26527",
    ("3dbf17b9946d26db", "michael mcdonald"): "d0314416a7f26527",
    ("8e41d022b55277ae", "michael mcdonald"): "d0314416a7f26527",
    ("00566b4d89565373", "michael mcdonald"): "d0314416a7f26527",
    ("a19d619f1b9bee7b", "michael mcdonald"): "d0314416a7f26527",
    ("08c6b88ac22717ed", "michael mcdonald"): "d0314416a7f26527",
    # mike davis -> born 7 Oct 1992, 8 UFC fights ending vs Aliev
    ("c2bcdcc472228768", "mike davis"): "fb3e61720be4690c",
    ("6a0217099efee13f", "mike davis"): "fb3e61720be4690c",
    ("031e6624f96aceb8", "mike davis"): "fb3e61720be4690c",
    ("330506571d2778b1", "mike davis"): "fb3e61720be4690c",
    ("4f20f3ada1489823", "mike davis"): "fb3e61720be4690c",
    ("775788423f5eeb99", "mike davis"): "fb3e61720be4690c",
    ("7f33fbdc35afd721", "mike davis"): "fb3e61720be4690c",
    ("3859314324918eeb", "mike davis"): "fb3e61720be4690c",
    # joey gomez -> born 21 Jul 1986
    ("18cdc16fc7ab7ce1", "joey gomez"): "0778f94eb5d588a5",
    ("187681b2843174b5", "joey gomez"): "0778f94eb5d588a5",
    # singles
    ("64829a32c78ab656", "jose montanha"): "4e30f2761b6bd3b5",       # born 25 Aug 1996
    ("2e7f8d0ad385876d", "victor valenzuela"): "078695e385ec2f57",   # born 9 Feb 1994
    ("041f9b7dd3542fa6", "anthony romero"): "4419acb81e6f0ea4",      # 5'5", southpaw, 66" reach
}
# Automatic identity reconciliation (section 1a). A legacy/UFCStats name pair is merged
# without review only with at least this many distinct dates AND distinct opponents,
# and no contradictory evidence. Fewer matches always go to the review queue.
AUTO_MIN_DATES = 3
AUTO_MIN_OPPONENTS = 3
# Pairs a person has checked and found to be DIFFERENT fighters, so they stop resurfacing.
# Example: {("name one", "name two")}  (order does not matter)
NOT_SAME_PERSON = set()

if ROOT is None:
    here = Path.cwd().resolve()
    ROOT = next((p for p in [here, *here.parents] if (p/"data/raw/ufcstats").is_dir()), None)
    if ROOT is None:
        raise FileNotFoundError(f"Started in {here}. Set ROOT above to your mma-machine folder.")
ROOT = Path(ROOT).expanduser().resolve()
SRC = ROOT/"data/raw/ufcstats"
PROC = ROOT/"data/processed"
print("Reading", SRC)
print("pandas", pd.__version__)

def load_csv(path):
    df = pd.read_csv(path, dtype="string", encoding="utf-8-sig", keep_default_na=False,
                     on_bad_lines="error", low_memory=False)
    if not isinstance(df.index, pd.RangeIndex) or len(df.columns) < 2:
        raise ValueError(f"Unexpected columns in {path.name}. Check separators and CSV quoting.")
    return df

def header(s):
    return re.sub(r"[^A-Z0-9]+", "", s.upper().replace("%", "PCT"))

keys = ["event_details", "fight_details", "fight_results", "fight_stats", "fighter_details", "fighter_tott"]
files = [p for p in SRC.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"]
tables, catalog = {}, []
for key in keys:
    filename = "ufc_" + key + ".csv"
    paths = [p for p in files if p.name.lower() == filename]
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one {filename} under {SRC}. Found {paths}")
    data = load_csv(paths[0])
    print(f"\n{filename}   {len(data):,} rows × {data.shape[1]} columns")
    print(" | ".join(data.columns))
    names = [header(c) for c in data.columns]
    if len(names) != len(set(names)):
        raise ValueError(f"Ambiguous headers in {filename}. Inspect the list above.")
    for col, canonical in zip(data.columns, names):
        s = data[col].str.strip()
        blank = s.isna() | s.str.fullmatch(r"(?i)(?:|-+|n/?a|null|none|nan)")
        samples = s[~blank].drop_duplicates().tail(2)
        catalog.append((filename, col, canonical, len(data), int(blank.sum()),
                        round(100*blank.mean(), 1), " | ".join(samples)[:110]))
        data[col] = s.mask(blank)
    data.columns = names
    tables[key] = data
schema = pd.DataFrame(catalog, columns=["file","header","internal","rows","missing","missing_pct","examples"])
print("\nColumn inventory")
for filename, group in schema.groupby("file", sort=False):
    print("\n", filename)
    print(group[["header","missing_pct","examples"]].to_string(index=False))

events, details, results, rounds, people, tape = [tables[k].copy() for k in keys]
required = [
    "EVENT DATE URL LOCATION", "EVENT BOUT URL",
    "EVENT BOUT OUTCOME URL WEIGHTCLASS METHOD ROUND TIME TIMEFORMAT",
    "EVENT BOUT ROUND FIGHTER SIGSTR TD KD SUBATT CTRL",
    "FIRST LAST URL", "FIGHTER DOB URL"
]
for key, need in zip(keys, required):
    missing = set(need.split()) - set(tables[key])
    if missing:
        raise ValueError(f"Check {key}. Required columns absent: {sorted(missing)}")
for col in ["HEIGHT","REACH","STANCE"]:
    if col not in tape:
        tape[col] = pd.NA
def norm(x):
    if pd.isna(x):
        return ""
    text = unicodedata.normalize("NFKD", str(x).casefold().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())

alias_map = {norm(k):norm(v) for k,v in ALIASES.items()}
def name(x):
    n = norm(x)
    return alias_map.get(n, n)
def ids(series, kind):
    return series.str.lower().str.extract(r"/"+kind+r"-details/([0-9a-f]{16})(?:[/?#]|$)", expand=False)
def dates(series):
    # Parse English month names even if Windows uses another language.
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    def convert(v):
        m = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", str(v).strip())
        if m and m[1][:3].lower() in months:
            return f"{m[3]}-{1+months.index(m[1][:3].lower()):02d}-{int(m[2]):02d}"
        return v
    return pd.to_datetime(series.map(convert), format="mixed", errors="coerce").dt.normalize()
def pair_keys(t, a, b):
    t["lo"] = np.where(t[a].le(t[b]), t[a], t[b])
    t["hi"] = np.where(t[a].le(t[b]), t[b], t[a])
def bout_keys(t):
    t["event_key"] = t.EVENT.map(norm)
    parts = t.BOUT.fillna("").str.split(r"(?i)\s+vs\.?\s+", n=1, expand=True).reindex(columns=[0,1])
    t["one"] = parts[0].map(name)
    t["two"] = parts[1].map(name)
    pair_keys(t, "one", "two")


# Identity reconciliation: names -> permanent UFCStats fighter IDs.
def alias_to(n):
    return alias_map.get(n, n)

def add_aliases(new):
    # Keep alias_map one level deep: earlier targets are re-pointed at the newest
    # canonical name, and a person's manual ALIASES entry always wins.
    for k, v in alias_map.items():
        alias_map[k] = new.get(v, v)
    for k, v in new.items():
        alias_map.setdefault(k, v)

# Rule 1: names that belong to one unique UFCStats fighter ID.
raw_ids = pd.concat([
    pd.DataFrame({"person": tape.FIGHTER.map(name), "fighter_id": ids(tape.URL, "fighter"), "rank": 0}),
    pd.DataFrame({"person": (people.FIRST.fillna("") + " " + people.LAST.fillna("")).map(name),
                  "fighter_id": ids(people.URL, "fighter"), "rank": 1})], ignore_index=True)
raw_ids = raw_ids.dropna(subset=["fighter_id"])
raw_ids = raw_ids[raw_ids.person.ne("")].sort_values("rank", kind="stable")
raw_ids = raw_ids.drop_duplicates(["person", "fighter_id"])
per_name = raw_ids.groupby("person").fighter_id.nunique()
shared_names = set(per_name[per_name > 1].index)          # one name, several IDs
solo = raw_ids[~raw_ids.person.isin(shared_names)]
name_id = solo.drop_duplicates("person").set_index("person").fighter_id.to_dict()
id_name = solo.drop_duplicates("fighter_id").set_index("fighter_id").person.to_dict()
add_aliases({n: id_name[i] for n, i in name_id.items() if id_name[i] != n})
ledger_parts = [pd.DataFrame({"name_variant": list(name_id), "fighter_id": list(name_id.values())})
                .assign(canonical_name=lambda t: t.fighter_id.map(id_name), method="ufcstats_id",
                        dates=pd.array([pd.NA]*len(name_id), dtype="Int64"),
                        opponents=pd.array([pd.NA]*len(name_id), dtype="Int64"))]

# Fights as (date, name, name) from both sources, using only names so the evidence is traceable.
ev = events.assign(event_key=events.EVENT.map(norm), date=dates(events.DATE))
ev = ev[ev.date.notna() & ev.event_key.ne("")].drop_duplicates(["event_key", "date"])
ev = ev[~ev.event_key.duplicated(False)]
rs = results.assign(event_key=results.EVENT.map(norm), bout_id=ids(results.URL, "fight"))
parts = rs.BOUT.fillna("").str.split(r"(?i)\s+vs\.?\s+", n=1, expand=True).reindex(columns=[0, 1])
rs["a"], rs["b"] = parts[0].map(name), parts[1].map(name)
rs = rs.merge(ev[["event_key", "date"]], on="event_key", how="inner")
rs = rs[rs.a.ne("") & rs.b.ne("") & rs.a.ne(rs.b)].reset_index(drop=True)
old_raw = load_csv(PROC/"ufc_clean.csv")
if not {"fight_id", "date", "R_fighter", "B_fighter", "target"}.issubset(old_raw):
    raise ValueError("Check ufc_clean.csv. Expected the same columns used by notebook 05.")
lg = pd.DataFrame({"date": dates(old_raw.date), "a": old_raw.R_fighter.map(name), "b": old_raw.B_fighter.map(name)})
lg = lg[lg.date.notna() & lg.a.ne("") & lg.b.ne("") & lg.a.ne(lg.b)].reset_index(drop=True)

def long_form(t):
    return pd.concat([t[["date", "a", "b"]].set_axis(["date", "person", "opponent"], axis=1),
                      t[["date", "b", "a"]].set_axis(["date", "person", "opponent"], axis=1)], ignore_index=True)
def with_pair(t):
    t = t.copy()
    t["a"], t["b"] = t.a.map(alias_to), t.b.map(alias_to)
    t["lo"] = np.where(t.a <= t.b, t.a, t.b)
    t["hi"] = np.where(t.a <= t.b, t.b, t.a)
    return t
def dates_of(t):
    return t.groupby("person").date.agg(set).to_dict()
rejected_pairs = {(norm(x), norm(y)) for x, y in NOT_SAME_PERSON}
rejected_pairs |= {(y, x) for x, y in rejected_pairs}
FLAGS = ["ids_differ", "shared_name", "rival", "same_day", "no_id"]

def gather():
    U, L = with_pair(rs), with_pair(lg)
    seen_in_ufc = pd.MultiIndex.from_frame(U[["date", "lo", "hi"]])
    wanted = L[~pd.MultiIndex.from_frame(L[["date", "lo", "hi"]]).isin(seen_in_ufc)]
    key = ["date", "opponent"]
    x, y = long_form(wanted), long_form(U)
    x, y = x[~x.duplicated(key, False)], y[~y.duplicated(key, False)]
    j = x.merge(y, on=key, suffixes=("_legacy", "_ufc"), validate="one_to_one")
    j = j[j.person_legacy.ne(j.person_ufc)]
    cols = ["legacy_name", "ufc_name", "dates", "opponents", "first", "last", "strength", "fighter_id",
            "alias_name", "canonical_name", "action", "why"] + FLAGS
    if j.empty:
        return pd.DataFrame(columns=cols), U, L
    cand = (j.groupby(["person_legacy", "person_ufc"], as_index=False)
            .agg(dates=("date", "nunique"), opponents=("opponent", "nunique"),
                 first=("date", "min"), last=("date", "max"))
            .rename(columns={"person_legacy": "legacy_name", "person_ufc": "ufc_name"}))
    cand["strength"] = cand[["dates", "opponents"]].min(axis=1)
    id_l, id_u = cand.legacy_name.map(name_id), cand.ufc_name.map(name_id)
    du, dl = dates_of(long_form(U)), dates_of(long_form(L))
    cand["ids_differ"] = (id_l.notna() & id_u.notna() & id_l.ne(id_u)).to_numpy()
    cand["shared_name"] = (cand.legacy_name.isin(shared_names) | cand.ufc_name.isin(shared_names)).to_numpy()
    cand["rival"] = (cand.groupby("legacy_name").ufc_name.transform("nunique").gt(1) |
                     cand.groupby("ufc_name").legacy_name.transform("nunique").gt(1)).to_numpy()
    cand["same_day"] = [bool(du.get(l, set()) & du.get(u, set())) or bool(dl.get(l, set()) & dl.get(u, set()))
                        for l, u in zip(cand.legacy_name, cand.ufc_name)]
    cand["no_id"] = (id_l.isna() & id_u.isna()).to_numpy()
    cand["fighter_id"] = id_u.fillna(id_l)
    cand["alias_name"] = np.where(id_u.notna(), cand.legacy_name, cand.ufc_name)
    cand["canonical_name"] = cand.fighter_id.map(id_name)
    is_rejected = np.array([(l, u) in rejected_pairs for l, u in zip(cand.legacy_name, cand.ufc_name)], dtype=bool)
    firm = (cand.dates.ge(AUTO_MIN_DATES) & cand.opponents.ge(AUTO_MIN_OPPONENTS)).to_numpy()
    blocked = cand[FLAGS].any(axis=1).to_numpy()
    cand["action"] = np.select([is_rejected, blocked, firm], ["rejected", "investigate", "auto"], default="review")
    cand["why"] = [", ".join(f for f in FLAGS if row[f]) for row in cand[FLAGS].to_dict("records")]
    return cand[cols].sort_values(["action", "strength", "dates"], ascending=[True, False, False]), U, L

accepted = []
for round_no in range(1, 5):
    cand, U, L = gather()
    auto = cand[cand.action.eq("auto")].drop_duplicates("alias_name", keep=False)
    if auto.empty:
        break
    add_aliases(dict(zip(auto.alias_name, auto.canonical_name)))
    accepted.append(auto.assign(round=round_no))
else:
    cand, U, L = gather()
if accepted:
    got = pd.concat(accepted, ignore_index=True)
    ledger_parts.append(pd.DataFrame({"name_variant": got.alias_name, "fighter_id": got.fighter_id,
                                      "canonical_name": got.canonical_name, "method": "evidence",
                                      "dates": got.dates.astype("Int64"), "opponents": got.opponents.astype("Int64")}))
alias_ledger = (pd.concat(ledger_parts, ignore_index=True)
                .drop_duplicates(["name_variant", "fighter_id"]).sort_values(["fighter_id", "name_variant"], ignore_index=True))
alias_review = cand[cand.action.isin(["review", "investigate", "auto"])].reset_index(drop=True)

# Rule 5: names carried by several IDs are never merged. Show each bout with the age every ID would have.
dob_by_id = dict(zip(ids(tape.URL, "fighter"), dates(tape.DOB)))
cands_for = raw_ids[raw_ids.person.isin(shared_names)].groupby("person").fighter_id.agg(list).to_dict()
overridden = {(str(i).lower(), name(n)) for i, n in BOUT_IDS}
share_rows = []
for r in rs.itertuples():
    for who, other in ((r.a, r.b), (r.b, r.a)):
        if who in shared_names:
            cid = cands_for[who]
            ages = [f"{(r.date - dob_by_id[i]).days/365.25:.0f}" if pd.notna(dob_by_id.get(i)) else "?" for i in cid]
            share_rows.append((r.date, r.bout_id, who, other, ", ".join(cid), ", ".join(ages), (r.bout_id, who) in overridden))
shared_name_review = pd.DataFrame(share_rows, columns=["date", "bout_id", "name", "opponent", "candidate_ids",
                                                      "age_at_fight", "has_BOUT_IDS_override"])
shared_name_review = shared_name_review.sort_values(["name", "date"], ignore_index=True)

print("Fighter IDs with a ledger entry", alias_ledger.fighter_id.nunique(),
      "| names merged by ID", int((alias_ledger.method.eq("ufcstats_id") & alias_ledger.name_variant.ne(alias_ledger.canonical_name)).sum()))
print("Aliases accepted from fight evidence", sum(len(a) for a in accepted),
      "in", len(accepted), "round(s)")
print("Still waiting for a person")
print(alias_review.action.value_counts().to_string() if len(alias_review) else "  nothing")
print("Names shared by several IDs", len(shared_names), "| bouts to settle with BOUT_IDS",
      int((~shared_name_review.has_BOUT_IDS_override).sum()) if len(shared_name_review) else 0)
if (alias_review.action == "auto").any():
    print("Warning: more automatic merges were found after 4 rounds. Run again or inspect alias_review.")
if len(alias_review):
    print(alias_review[["legacy_name", "ufc_name", "dates", "opponents", "action", "why"]].head(12).to_string(index=False))
if WRITE_OUTPUTS:
    alias_ledger.to_csv(PROC/"fighter_identity.csv", index=False, encoding="utf-8-sig")
    alias_review.to_csv(PROC/"fighter_identity_review.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print("Wrote fighter_identity.csv and fighter_identity_review.csv to", PROC)


events["event_key"] = events.EVENT.map(norm)
events["event_id"] = ids(events.URL, "event")
events["date"] = dates(events.DATE)
events = events.drop_duplicates(["event_key","event_id","date"])
good_event = (~events.event_key.duplicated(False) & events.event_key.ne("") &
              events.date.notna() & events.event_id.notna() & ~events.event_id.duplicated(False))
event_review = events[~good_event].copy()
for t in [results, details, rounds]:
    bout_keys(t)
for t in [results, details]:
    t["bout_id"] = ids(t.URL, "fight")
bk = ["event_key","lo","hi"]
df = results.merge(events.loc[good_event,["event_key","date","event_id","LOCATION"]],
                   on="event_key", how="left", validate="many_to_one")
detail_keys = details.loc[details.bout_id.notna() & ~details.bout_id.duplicated(False), ["bout_id"]+bk]
df = df.merge(detail_keys.assign(detail_ok=True), how="left", on=["bout_id"]+bk, validate="many_to_one")
df["problem"] = np.select([
    df.date.isna(), df.bout_id.isna(), df.bout_id.duplicated(False),
    df.lo.eq("") | df.lo.eq(df.hi), df.duplicated(bk, keep=False),
    df.detail_ok.isna() & df.bout_id.isin(details.bout_id.dropna())
], ["event/date", "invalid fight URL", "duplicate fight URL", "invalid names",
    "ambiguous event and pairing", "conflict with fight_details"], default="")
source_review = df[df.problem.ne("")].copy()
f = df[df.problem.eq("")].copy().sort_values(["date","bout_id"]).reset_index(drop=True)
if f.empty:
    raise ValueError("No usable fights. Review the headers, EVENT, BOUT and URL samples above.")
extra_details = details[~details.bout_id.isin(results.bout_id.dropna())].copy()
f["round_end"] = pd.to_numeric(f.ROUND.str.extract(r"(\d+)", expand=False), errors="coerce").astype("Int64")
f["outcome"] = f.OUTCOME.fillna("").str.upper().str.replace(r"\s+", "", regex=True)
f["winner"] = pd.Series(pd.NA, index=f.index, dtype="string")
for code, col in [("W/L","one"),("L/W","two")]:
    take = f.outcome.eq(code)
    f.loc[take,"winner"] = f.loc[take,col]
f["split"] = np.select([f.date.lt(FIRST_ML_DAY), f.date.le(TRAIN_END), f.date.le(DEV_END)],
                       ["warmup","train","development"], default="holdout")
print("Usable source fights",len(f),"from",f.date.min().date(),"through",f.date.max().date())
print("Event rows to check",len(event_review),"| fight rows to check",len(source_review))
print("Details without results",len(extra_details),"| Results without confirmed details",f.detail_ok.isna().sum())
print("Outcome codes through March 2026")
print(f.loc[f.date.le(DEV_END),"outcome"].value_counts().to_string())
print("New fights after the old processed cutoff",f.date.gt(DEV_END).sum())
if f.date.max() <= OLD_END:
    raise ValueError("The new results do not extend your old history. Check the CSV versions.")

people["fighter_id"] = ids(people.URL, "fighter")
people["person"] = (people.FIRST.fillna("") + " " + people.LAST.fillna("")).map(name)
tape["fighter_id"] = ids(tape.URL, "fighter")
tape["person"] = tape.FIGHTER.map(name)
roster = pd.concat([t[["person","fighter_id"]] for t in [tape,people]], ignore_index=True)
roster = roster.dropna().drop_duplicates()
roster = roster[roster.person.ne("")]
unique_roster = roster[~roster.person.duplicated(False)].set_index("person").fighter_id.to_dict()
manual_ids = {(str(i).lower(),name(n)):str(v).lower() for (i,n),v in BOUT_IDS.items()}
if not set(manual_ids.values()).issubset(set(roster.fighter_id)):
    raise ValueError("Unknown fighter code in BOUT_IDS.")
for side in ("one","two"):
    f[side+"_id"] = pd.Series([manual_ids.get((bid,n), unique_roster.get(n))
                               for bid,n in zip(f.bout_id, f[side])], dtype="string")
f["ids_ok"] = (f.one_id.notna() & f.two_id.notna() & f.one_id.ne(f.two_id)).fillna(False)
id_review = f.loc[~f.ids_ok,["date","bout_id","one","one_id","two","two_id"]].copy()
amb_names = set(roster.loc[roster.person.duplicated(False),"person"])
def why_unresolved(row):
    notes = [f"{side}: " + ("name shared by several IDs" if row[side] in amb_names
                           else "name not in fighter directory")
             for side in ("one","two") if pd.isna(row[side+"_id"])]
    return "; ".join(notes) or "same ID on both sides"
id_review["reason"] = [why_unresolved(r) for r in id_review.to_dict("records")]
print("Bouts needing fighter ID review",len(id_review))
print("Ambiguous names in the fighter directory",roster.loc[roster.person.duplicated(False),"person"].nunique())
if len(id_review):
    print(id_review.reason.value_counts().to_string())
    print(id_review.head(8).to_string(index=False))

legacy_path = PROC/"ufc_clean.csv"
old = load_csv(legacy_path)
if not {"fight_id","date","R_fighter","B_fighter","target"}.issubset(old):
    raise ValueError("Check ufc_clean.csv. Expected the same columns used by notebook 05.")
if not old.fight_id.is_unique or old.fight_id.str.strip().eq("").any():
    raise ValueError("The older export needs unique, nonempty fight_id values.")
legacy = pd.DataFrame({"legacy_fight_id":old.fight_id, "date":dates(old.date),
                       "red":old.R_fighter.map(name), "blue":old.B_fighter.map(name),
                       "old_target":pd.to_numeric(old.target,errors="coerce")})
if not legacy.old_target.isin([0,1]).all() or legacy.date.isna().any():
    raise ValueError("Check dates and binary targets in ufc_clean.csv.")
pair_keys(legacy,"red","blue")
legacy["recorded_winner"] = np.where(legacy.old_target.eq(1),legacy.red,legacy.blue)
legacy["expected_winner"] = legacy.recorded_winner
for day, won, lost in [("2019-12-07","Virna Jandiroba","Mallory Martin"),
                        ("2021-01-20","Mike Davis","Mason Jones")]:
    lo,hi = sorted([name(won),name(lost)])
    hit = legacy.date.eq(day) & legacy.lo.eq(lo) & legacy.hi.eq(hi)
    legacy.loc[hit,"expected_winner"] = name(won)

match_key = ["date","lo","hi"]
def unique_pairs(t):
    return t.loc[~t.duplicated(match_key,keep=False) & t.lo.ne("") & t.lo.ne(t.hi)]
dev = f[f.date.le(DEV_END)]
lookup = unique_pairs(dev)[match_key+["bout_id","winner","ids_ok"]]
links = legacy.merge(lookup, how="left", on=match_key, validate="many_to_one")
ambiguous = (legacy.duplicated(match_key,keep=False) |
             pd.MultiIndex.from_frame(legacy[match_key]).isin(
                 pd.MultiIndex.from_frame(dev.loc[dev.duplicated(match_key,False),match_key])))
links["link"] = np.select([ambiguous, links.bout_id.isna(), links.winner.isna(),
                           links.expected_winner.ne(links.winner).fillna(False).to_numpy(dtype=bool)],
                          ["ambiguous","unmatched","no decisive result","winner conflict"],default="agrees")
ok_links = links[links.link.eq("agrees")][["bout_id","legacy_fight_id","red"]]
# Update by key so rerunning this cell cannot create red_x / red_y columns.
by_bout = ok_links.set_index("bout_id")
if not by_bout.index.is_unique or not f["bout_id"].is_unique:
    raise ValueError("Expected one record per bout ID before linking the old fight IDs.")
for field in ["red", "legacy_fight_id"]:
    f[field] = f["bout_id"].map(by_bout[field])
conflicts = links.loc[links.link.isin(["winner conflict","ambiguous"]),"bout_id"].dropna()
f["disputed"] = f.bout_id.isin(conflicts)
def sides(t, a, b):
    return pd.concat([t[["date",x,y]].rename(columns={x:"person",y:"opponent"})
                      for x,y in [(a,b),(b,a)]],ignore_index=True)
def suggest(left, right):
    key = ["date","opponent"]
    x = left[~left.duplicated(key,False)]
    y = right[~right.duplicated(key,False)]
    joined = x.merge(y,on=key,validate="one_to_one",suffixes=("_old","_new"))
    joined = joined[joined.person_old.ne(joined.person_new)]
    return (joined.groupby(["person_old","person_new"],as_index=False)
            .agg(days=("date","nunique"),opponents=("opponent","nunique"),
                 first=("date","min"),last=("date","max")).sort_values("days",ascending=False))
wanted = links[links.link.eq("unmatched")]
candidates = suggest(sides(wanted,"red","blue"), sides(dev,"one","two"))
print("Previous fight IDs grouped by match status")
print(links.link.value_counts().to_string())
print("Alias candidates left after automatic reconciliation",len(candidates))
if len(candidates):
    print(candidates.head(12).to_string(index=False))

s = rounds.merge(f[bk+["bout_id","round_end"]], how="left", on=bk, validate="many_to_one")
s["person"] = s.FIGHTER.map(name)
s["rnd"] = pd.to_numeric(s.ROUND.str.extract(r"(?i)^(?:round\s*)?(\d+)(?:\.0)?$", expand=False),
                          errors="coerce").astype("Int64")
summary_row = s.ROUND.fillna("").str.fullmatch(r"(?i)totals?|all rounds")
round_review = s[s.bout_id.isna() | (s.rnd.isna() & ~summary_row)].copy()
s = s[s.bout_id.notna() & ~summary_row].copy()
s["bad_row"] = (~(s.person.eq(s.lo) | s.person.eq(s.hi)) | s.rnd.isna() |
                ~s.rnd.between(1,s.round_end) | s.duplicated(["bout_id","person","rnd"],False)).fillna(True)
check = s.groupby("bout_id").agg(observed=("person","size"),bad=("bad_row","max"))
f["observed_rows"] = f.bout_id.map(check.observed).fillna(0).astype(int)
f["rounds_ok"] = (f.round_end.gt(0) & f.observed_rows.eq(2*f.round_end)
                  & f.bout_id.map(check.bad).eq(False)).fillna(False)
s = s[s.bout_id.isin(f.loc[f.rounds_ok,"bout_id"])].copy()
if s.empty:
    raise ValueError("No complete rounds matched. Inspect rounds[['EVENT','BOUT','ROUND','FIGHTER']].head() and round_review.")
metrics = []
for src, stem in [("SIGSTR","sig"),("TD","td"),("TOTALSTR","total"),("HEAD","head"),
                  ("BODY","body"),("LEG","leg"),("DISTANCE","distance"),
                  ("CLINCH","clinch"),("GROUND","ground")]:
    if src not in s:
        continue
    pair = s[src].str.extract(r"(?i)^\s*(\d+)\s*(?:of|/)\s*(\d+)\s*$").astype(float)
    valid = pair[0].le(pair[1])
    for j, label in enumerate(["landed","attempted"]):
        col = stem+"_"+label
        s[col] = pair[j].where(valid)
        metrics.append(col)
for src,col in [("KD","kd"),("SUBATT","sub_att"),("REV","reversals")]:
    if src in s:
        x = pd.to_numeric(s[src],errors="coerce").astype(float)
        s[col] = x.where(x.ge(0) & x.mod(1).eq(0))
        metrics.append(col)
def clock(v):
    m = v.str.extract(r"^(\d+):([0-5]\d)$").astype(float)
    return m[0]*60 + m[1]
s["ctrl_sec"] = clock(s.CTRL)
metrics.append("ctrl_sec")
by_person = s.groupby(["bout_id","person"])[metrics]
totals = by_person.sum().where(by_person.count().eq(by_person.size(), axis=0)).reset_index()
assert not totals.duplicated(["bout_id","person"]).any()
assert len(totals) == 2 * f.rounds_ok.sum()

# Parse actual elapsed time only for known formats. Some older cards had overtime.
def elapsed(fmt, rnd, seconds):
    if pd.isna(rnd) or pd.isna(seconds) or rnd < 1:
        return np.nan
    if str(fmt).lower() == "no time limit" and rnd == 1:
        return seconds
    match = re.search(r"\(([\d -]+)\)",str(fmt))
    if not match:
        return np.nan
    lengths = [60*int(x) for x in re.findall(r"\d+", match[1])]
    if rnd > len(lengths) or seconds > lengths[rnd-1]:
        return np.nan
    return sum(lengths[:rnd-1]) + seconds
f["elapsed_sec"] = [elapsed(*row) for row in zip(f.TIMEFORMAT, f.round_end, clock(f.TIME))]
f["scheduled_rounds"] = pd.to_numeric(f.TIMEFORMAT.str.extract(r"(?i)^(\d+)\s*rnd",expand=False),
                                       errors="coerce")
f["is_title"] = f.WEIGHTCLASS.str.contains(r"(?i)\btitle\b",na=False).astype(int)
f["division"] = (f.WEIGHTCLASS.str.replace(r"(?i)^UFC\s+(?:Interim\s+)?","",regex=True)
                 .str.replace(r"(?i)\s+(?:Title\s+)?Bout$","",regex=True).str.strip())
f["finish_group"] = np.select(
    [f.METHOD.str.contains(p,case=False,na=False).to_numpy(bool)
     for p in ("decision","KO|stoppage","submission")],
    ["decision","ko_tko","submission"], default="other")
core = ["sig_landed","sig_attempted","td_landed","td_attempted"]
both_ok = totals[core].notna().all(axis=1).groupby(totals.bout_id).all()
f["core_ok"] = f.rounds_ok & f.bout_id.map(both_ok).eq(True)
# Recompute the coverage fields in place, including on repeated runs.
by_bout_coverage = f.set_index("bout_id")
if not by_bout_coverage.index.is_unique:
    raise ValueError("Duplicate bout IDs in round coverage.")
for field in ["rounds_ok", "core_ok"]:
    links[field] = links["bout_id"].map(by_bout_coverage[field])
recent = links[links.date.gt(OLD_END) & links.date.le(DEV_END)]
print("Core coverage on the old processed fights after March 2021")
print("Total",len(recent),"| agree on winner",recent.link.eq("agrees").sum(),
      "| agree with complete striking and TD", (recent.link.eq("agrees") & recent.core_ok.eq(True)).sum())
print("Unlinked or unknown round rows",len(round_review),"| incomplete or invalid bouts",(~f.rounds_ok).sum())
print("Missing fighter totals by stat")
print(totals[metrics].isna().sum().to_string())

tape["dob"] = dates(tape.DOB)
profiles = tape[tape.fighter_id.notna() & ~tape.fighter_id.duplicated(False)].set_index("fighter_id")
def inches(x):
    m = re.fullmatch(r"""(\d+)\s*['′]\s*(\d+)\s*["″]?""", str(x))
    if m:
        return 12*int(m[1])+int(m[2])
    m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*["″]?',str(x))
    return float(m[1]) if m else np.nan
profiles["height_cm"] = profiles.HEIGHT.map(inches)*2.54
profiles["reach_cm"] = profiles.REACH.map(inches)*2.54
snapshot = profiles[["FIGHTER","dob","height_cm","reach_cm","STANCE"]].reset_index()
birth = profiles.dob.to_dict()

# A/B are neutral slots. A stable, outcome-independent choice prevents a source
# that lists winners first from turning row order into a predictive feature.
def first_slot(bid, n1, n2):
    bit = hashlib.sha256(bid.encode("utf-8")).digest()[0] % 2
    return sorted([n1,n2])[bit]
f["A"] = [first_slot(*row) for row in zip(f.bout_id,f.one,f.two)]
f["B"] = np.where(f.A.eq(f.one),f.two,f.one)
for who in ["A","B"]:
    f[who+"_id"] = f.one_id.where(f[who].eq(f.one),f.two_id)
f["eligible"] = f.ids_ok & f.winner.notna() & ~f.disputed
f["A_is_legacy_red"] = f["A"].eq(f["red"]).where(f["red"].notna()).astype("boolean")
f["target_A_win"] = f.winner.eq(f.A).astype("Int64").where(f.eligible)
f["target_inside_distance"] = f.finish_group.isin(["ko_tko","submission"]).astype("Int64").where(
    f.eligible & f.finish_group.ne("other"))
f = f.sort_values(["date","bout_id"]).reset_index(drop=True)
stats_index = totals.set_index(["bout_id","person"])[core+["ctrl_sec","kd","sub_att"]].to_dict("index")
def divide(x,y):
    return x/y if y > 0 else np.nan

def build_history(frame, stats):
    state = defaultdict(lambda: defaultdict(float, elo=1500.0))
    result = []
    def snapshot_before(who, date):
        a = state[who]
        age = (date-birth.get(who,pd.NaT)).days/365.2425
        return dict(age_years=age if 15 <= age <= 65 else np.nan,
                    prior_wins=a["wins"],prior_losses=a["losses"],prior_elo=a["elo"],
                    days_since_last=(date-a["last"]).days if "last" in a else np.nan,
                    prior_ko_wins=a["ko_wins"],prior_sub_wins=a["sub_wins"],
                    prior_core_fights=a["covered"],prior_core_minutes=a["secs"]/60,
                    sig_landed_min=divide(60*a["sig_landed"],a["secs"]),
                    sig_absorbed_min=divide(60*a["opp_sig_landed"],a["secs"]),
                    sig_accuracy=divide(a["sig_landed"],a["sig_attempted"]),
                    sig_defence=1-divide(a["opp_sig_landed"],a["opp_sig_attempted"]),
                    td_landed_15=divide(900*a["td_landed"],a["secs"]),
                    td_accuracy=divide(a["td_landed"],a["td_attempted"]),
                    td_defence=1-divide(a["opp_td_landed"],a["opp_td_attempted"]),
                    control_share=divide(a["ctrl_sec"],a["ctrl_sec_time"]),
                    kd_15=divide(900*a["kd"],a["kd_time"]),
                    sub_attempts_15=divide(900*a["sub_att"],a["sub_att_time"]))
    for date, group in frame[frame.eligible].groupby("date",sort=True):
        changes = defaultdict(float)
        rows = list(group.itertuples(index=False))
        for row in rows:
            out = {"bout_id":row.bout_id}
            for slot, who in [("A",row.A_id),("B",row.B_id)]:
                pre = snapshot_before(who,date)
                out.update({slot+"_"+k:v for k,v in pre.items()})
                assert "last" not in state[who] or state[who]["last"] < date
            prob = 1/(1+10**((out["B_prior_elo"]-out["A_prior_elo"])/400))
            change = 24*(int(row.target_A_win)-prob)
            changes[row.A_id] += change
            changes[row.B_id] -= change
            result.append(out)
        for row in rows:
            secs = row.elapsed_sec
            for who, fighter, other in [(row.A_id,row.A,row.B),(row.B_id,row.B,row.A)]:
                a = state[who]
                win = row.winner == fighter
                a["wins" if win else "losses"] += 1
                a["ko_wins"] += int(win and row.finish_group=="ko_tko")
                a["sub_wins"] += int(win and row.finish_group=="submission")
                a["last"] = date
                if not row.rounds_ok or not (secs > 0):
                    continue
                mine = stats[row.bout_id,fighter]
                opp = stats[row.bout_id,other]
                if row.core_ok:
                    a["covered"] += 1
                    a["secs"] += secs
                    for col in core:
                        a[col] += mine[col]
                        a["opp_"+col] += opp[col]
                for col in ["ctrl_sec","kd","sub_att"]:
                    if pd.notna(mine[col]) and (col!="ctrl_sec" or mine[col] <= secs):
                        a[col] += mine[col]
                        a[col+"_time"] += secs
        for who, delta in changes.items():
            state[who]["elo"] += delta
    if not result:
        raise ValueError("No usable winner and fighter-ID pairs. Inspect id_review and source_review.")
    return pd.DataFrame(result)

prior = build_history(f,stats_index)
assert prior.bout_id.is_unique and len(prior)==f.eligible.sum()
sample = f[f.eligible & f.date.ge(FIRST_ML_DAY)].copy()
pre_cols = ["bout_id","date","split","division","scheduled_rounds","is_title"]
prefight = sample[pre_cols].merge(prior,on="bout_id",validate="one_to_one")
label_cols = ["bout_id","winner","target_A_win","target_inside_distance","finish_group","METHOD",
              "round_end","TIME","elapsed_sec"]
labels = sample[label_cols].copy()
index_cols = ["bout_id","event_id","EVENT","BOUT","date","LOCATION","split","A","B","A_id","B_id",
              "legacy_fight_id","A_is_legacy_red","URL"]
fight_index = sample[index_cols].copy()
assert len(prefight)==len(labels)==len(sample)
assert prefight.bout_id.tolist()==labels.bout_id.tolist()
assert not (set(prefight) & (set(labels)-{"bout_id"}))
assert labels.target_A_win.isin([0,1]).all()
for slot in ["A","B"]:
    assert (prior[slot+"_prior_core_fights"] <= prior[slot+"_prior_wins"]+prior[slot+"_prior_losses"]).all()
print("Model inputs",len(prefight.columns)-3,"excluding ID, date and split")
print("Pre-fight columns",prefight.columns.tolist())
print("Outcome columns",labels.columns.tolist())

coverage = (f.assign(year=f.date.dt.year,decisive=f.winner.notna(),linked=f.legacy_fight_id.notna(),
                     ml=f.bout_id.isin(prefight.bout_id))
            .groupby("year").agg(fights=("bout_id","size"),decisive=("decisive","sum"),
                    matched_old=("linked","sum"),complete_rounds=("rounds_ok","sum"),
                    complete_sig_td=("core_ok","sum"),resolved_ids=("ids_ok","sum"),ml_rows=("ml","sum")))
print("Yearly coverage")
print(coverage.tail(10).to_string())
print("Split sizes")
print(prefight.split.value_counts().to_string())
print("Source through",f.date.max().date(),"| last linked legacy date",links.loc[links.link.eq("agrees"),"date"].max())
if not prefight.empty:
    print("Most recent model row",prefight.date.max().date())
print("New model rows after 28 March 2026",prefight.split.eq("holdout").sum())
print("Linked legacy fights still missing a model row",
      (links.link.eq("agrees") & ~links.bout_id.isin(prefight.bout_id)).sum())
audit = {
    "headers":schema, "yearly_coverage":coverage.reset_index(), "legacy_links":links,
    "alias_candidates":candidates, "alias_ledger":alias_ledger,
    "alias_review":alias_review, "shared_name_review":shared_name_review, "identity_review":id_review, "source_review":source_review,
    "event_review":event_review, "missing_results":extra_details, "round_review":round_review,
    "incomplete_fights":f[~f.core_ok | ~f.rounds_ok], "profile_snapshot":snapshot,
    "fighter_totals":totals, "all_bouts":f
}
print("Review tables in memory", list(audit))
if not source_review.empty:
    print("Source rows set aside, by reason")
    print(source_review["problem"].value_counts().to_string())
if not id_review.empty:
    print("Most frequent unresolved fighter names")
    missing_ids = pd.concat([id_review.loc[id_review[col+"_id"].isna(), col]
                             for col in ["one","two"]])
    print(missing_ids.value_counts().head(12).to_string())

# A fixed list prevents new source columns from silently becoming model inputs.
fighter_fields = (
    "age_years prior_wins prior_losses prior_elo days_since_last prior_ko_wins "
    "prior_sub_wins prior_core_fights prior_core_minutes sig_landed_min "
    "sig_absorbed_min sig_accuracy sig_defence td_landed_15 td_accuracy "
    "td_defence control_share kd_15 sub_attempts_15"
).split()
FEATURE_COLS = ["division", "scheduled_rounds", "is_title"] + [
    f"{side}_{field}" for side in ("A", "B") for field in fighter_fields
]
TARGET = "target_A_win"
key = "bout_id"
meta_cols = [key, "date", "split", "event_id", "EVENT", "LOCATION", "A", "B", "A_id", "B_id"]
reference_cols = [key, "BOUT", "legacy_fight_id", "A_is_legacy_red", "URL"]
if len(set(FEATURE_COLS)) != 41 or set(FEATURE_COLS) & (set(labels) | set(fight_index)):
    raise ValueError("Check the pre-fight feature list for duplicate or outcome fields.")

# No merge between predictors and results. Source references stay with the labels.
inputs = (fight_index[meta_cols]
          .merge(prefight[[key]+FEATURE_COLS], on=key, validate="one_to_one")
          .sort_values(["date",key], ignore_index=True))
outcomes = labels.merge(fight_index[reference_cols], on=key, validate="one_to_one")
if (inputs.empty or len(inputs) != len(sample) or inputs[key].isna().any()
        or not inputs[key].is_unique or not outcomes[key].is_unique
        or set(inputs[key]) != set(outcomes[key]) or set(inputs) & set(outcomes) != {key}
        or outcomes[TARGET].isna().any() or not outcomes[TARGET].isin([0,1]).all()):
    raise ValueError("The two exports need one row per eligible bout and only bout_id in common.")
if not inputs.split.eq("holdout").eq(inputs.date.gt(DEV_END)).all():
    raise ValueError("Check the holdout dates.")
outcomes = outcomes.set_index(key).loc[inputs[key]].reset_index()

def model_inputs(features, results, split):
    view = features.set_index(key)
    answers = results.set_index(key)
    if not view.index.is_unique or not answers.index.is_unique:
        raise ValueError("Duplicate bout_id in the features or labels.")
    if view.index.hasnans or answers.index.hasnans:
        raise ValueError("Missing bout_id in the features or labels.")
    X = view.loc[view.split.eq(split), FEATURE_COLS].copy()
    y = answers.loc[X.index, TARGET].astype(int)
    return X, y

X_train, y_train = model_inputs(inputs, outcomes, "train")
X_dev, y_dev = model_inputs(inputs, outcomes, "development")
print("Training inputs", X_train.shape, "| development inputs", X_dev.shape)
print("Matching fights in each file", len(inputs))
print("Outcome fields present in the pre-fight file", sorted(set(inputs) & (set(outcomes)-{key})))

from shutil import copyfile

PREFIGHT_PATH = PROC / "ufc_prefight.csv"
LABELS_PATH = PROC / "ufc_labels.csv"

def save_pair(features, results):
    # Stage and read back both CSVs before replacing either one. Close temporary
    # files first for Windows. Roll back the first change if the second fails.
    exports = [(PREFIGHT_PATH, features), (LABELS_PATH, results)]
    if (features.columns.tolist() != meta_cols + FEATURE_COLS
            or set(features) & set(results) != {key}
            or not features[key].is_unique or features[key].isna().any()
            or features[key].tolist() != results[key].tolist()):
        raise ValueError("Check feature columns and bout IDs before saving.")
    staged, backups, installed = {}, {}, []
    def temporary_path():
        with NamedTemporaryFile(dir=PROC, prefix=".ufc_", suffix=".tmp", delete=False) as fp:
            return Path(fp.name)
    try:
        for path, table in exports:
            if path.exists():
                headers = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
                if headers != table.columns.tolist():
                    raise ValueError(f"Unexpected columns in {path}. Existing files preserved.")
            tmp = staged[path] = temporary_path()
            table.to_csv(tmp, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
            verify = pd.read_csv(tmp, encoding="utf-8-sig", dtype={key:"string"})
            if (verify.columns.tolist() != table.columns.tolist()
                    or verify[key].tolist() != features[key].tolist()
                    or (path == PREFIGHT_PATH and verify.split.tolist() != features.split.tolist())
                    or (path == LABELS_PATH and verify[TARGET].tolist() != results[TARGET].tolist())):
                raise ValueError(f"CSV verification failed for {path.name}.")
        for path, _ in exports:
            if path.exists():
                backups[path] = temporary_path()
                copyfile(path, backups[path])
        for path, _ in exports:
            staged[path].replace(path)
            installed.append(path)
        # Verify the final files while backups are still available for rollback.
        for path, table in exports:
            check_cols = [key, "split"] if path == PREFIGHT_PATH else [key, TARGET]
            disk = pd.read_csv(path, encoding="utf-8-sig", usecols=check_cols, dtype={key:"string"})
            if (not disk[key].is_unique or disk[key].isna().any()
                    or any(disk[c].tolist() != table[c].tolist() for c in check_cols)):
                raise ValueError(f"Could not verify {path.name} after saving.")
    except Exception:
        for path in reversed(installed):
            if path in backups:
                original = backups.pop(path)
                try:
                    original.replace(path)
                except OSError as exc:
                    raise RuntimeError(f"Could not restore {path}. Previous copy retained at {original}") from exc
            else:
                path.unlink(missing_ok=True)
        raise
    finally:
        for tmp in [*staged.values(), *backups.values()]:
            tmp.unlink(missing_ok=True)

if WRITE_OUTPUTS:
    try:
        save_pair(inputs, outcomes)
    except PermissionError as exc:
        raise PermissionError("Close the CSVs in other apps and check write access before retrying.") from exc
    print("Predictor file", PREFIGHT_PATH)
    print("Results file  ", LABELS_PATH)
    print(f"Verified both CSVs on disk | {len(inputs):,} matching bout IDs | {len(FEATURE_COLS)} model inputs")
else:
    print("Preview only. No files written.")