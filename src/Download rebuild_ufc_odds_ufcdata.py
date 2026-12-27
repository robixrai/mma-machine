import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import shutil
import unicodedata

ROOT = Path.cwd()
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

ODDS_PATH = PROC / "ufc_odds.csv"
PREFIGHT_PATH = PROC / "ufc_prefight.csv"
MASTER_PATH = RAW / "ufc-master.csv"


def norm(name):
    if pd.isna(name):
        return ""

    return "".join(
        c for c in unicodedata.normalize(
            "NFKD", str(name).casefold()
        )
        if c.isalnum()
    )


def implied_probability(odds):
    if odds < 0:
        return -odds / (-odds + 100)

    return 100 / (odds + 100)


# Load files
odds = pd.read_csv(ODDS_PATH, dtype={"bout_id": str})
prefight = pd.read_csv(PREFIGHT_PATH, dtype={"bout_id": str})
master = pd.read_csv(MASTER_PATH)

# Validate IDs
for name, df in [("odds", odds), ("prefight", prefight)]:
    if df["bout_id"].isna().any() or df["bout_id"].duplicated().any():
        raise ValueError(f"Invalid bout IDs in {name}")

if set(odds.bout_id) != set(prefight.bout_id):
    raise ValueError("Odds and prefight fight IDs do not match")

# Prepare dates
prefight["date"] = pd.to_datetime(prefight["date"]).dt.normalize()
master["date"] = pd.to_datetime(master["date"]).dt.normalize()

# Restrict master to 2010-2013
master = master[
    master["date"].dt.year.between(2010, 2013)
].copy()

# Normalise fighter names
prefight["A_norm"] = prefight["A"].map(norm)
prefight["B_norm"] = prefight["B"].map(norm)

master["R_norm"] = master["R_fighter"].map(norm)
master["B_norm"] = master["B_fighter"].map(norm)

# Match independently of corner ordering
def fight_key(date, fighter1, fighter2):
    return (
        date,
        tuple(sorted([fighter1, fighter2]))
    )


prefight["key"] = [
    fight_key(d, a, b)
    for d, a, b in zip(
        prefight["date"],
        prefight["A_norm"],
        prefight["B_norm"]
    )
]

master["key"] = [
    fight_key(d, r, b)
    for d, r, b in zip(
        master["date"],
        master["R_norm"],
        master["B_norm"]
    )
]

# Exclude ambiguous source matches
master_counts = master["key"].value_counts()
master = master[
    master["key"].map(master_counts).eq(1)
].copy()

master = master.set_index("key")

# Prepare output
odds = odds.set_index("bout_id")
prefight = prefight.set_index("bout_id")

restored = []
missing = []
skipped = []

for bout_id, fight in prefight.iterrows():

    year = fight["date"].year

    if not 2014 <= year <= 2025:
        continue

    # Never overwrite existing closing odds
    if pd.notna(odds.at[bout_id, "A_close_prob"]):
        continue

    key = fight["key"]

    if key not in master.index:
        missing.append(bout_id)
        continue

    source = master.loc[[key]].iloc[0]

    red_odds = pd.to_numeric(source["R_odds"], errors="coerce")
    blue_odds = pd.to_numeric(source["B_odds"], errors="coerce")

    if (
        not np.isfinite(red_odds)
        or not np.isfinite(blue_odds)
        or abs(red_odds) < 100
        or abs(blue_odds) < 100
    ):
        skipped.append(bout_id)
        continue

    # Determine A/B orientation
    if (
        fight["A_norm"] == source["R_norm"]
        and fight["B_norm"] == source["B_norm"]
    ):
        A_odds = red_odds
        B_odds = blue_odds

    elif (
        fight["A_norm"] == source["B_norm"]
        and fight["B_norm"] == source["R_norm"]
    ):
        A_odds = blue_odds
        B_odds = red_odds

    else:
        skipped.append(bout_id)
        continue

    # Convert to implied probabilities
    A_prob = implied_probability(A_odds)
    B_prob = implied_probability(B_odds)

    # Remove bookmaker margin
    total = A_prob + B_prob

    A_close = A_prob / total
    B_close = B_prob / total

    # Restore closing odds
    odds.at[bout_id, "A_odds"] = A_odds
    odds.at[bout_id, "B_odds"] = B_odds

    odds.at[bout_id, "A_close_prob"] = A_close
    odds.at[bout_id, "B_close_prob"] = B_close

    odds.at[bout_id, "close_source"] = "ufc-master.csv"
    odds.at[bout_id, "price_kind"] = "existing_assumed_close"

    restored.append((bout_id, year))


# Report
print("\n========== RESTORATION REPORT ==========\n")

print("Total restored:", len(restored))
print("No matching master fight:", len(missing))
print("Invalid/missing source odds:", len(skipped))

restored_df = pd.DataFrame(
    restored,
    columns=["bout_id", "year"]
)

print("\nRestored by year:")

if not restored_df.empty:
    print(
        restored_df.groupby("year")
        .size()
        .to_string()
    )

# Final coverage
coverage = prefight[["date"]].copy()

coverage["has_close"] = odds[
    ["A_close_prob", "B_close_prob"]
].notna().all(axis=1)

coverage["year"] = coverage["date"].dt.year

print("\nClosing odds coverage 2010-2013:")

summary = coverage[
    coverage["year"].between(2014, 2025)
].groupby("year")["has_close"].agg(["sum", "count"])

summary["missing"] = summary["count"] - summary["sum"]

print(summary.to_string())

# Backup current odds
backup = PROC / (
    "ufc_odds_before_early_restore_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".csv"
)

shutil.copy2(ODDS_PATH, backup)

# Save
odds.reset_index().to_csv(ODDS_PATH, index=False)

print("\nBackup:", backup)
print("Updated:", ODDS_PATH)
print("\nDone.")