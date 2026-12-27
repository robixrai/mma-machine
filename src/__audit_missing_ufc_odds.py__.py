import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import unicodedata
import shutil

ROOT = Path.cwd()
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

ODDS_PATH = PROC / "ufc_odds.csv"
PREFIGHT_PATH = PROC / "ufc_prefight.csv"
UFC_DATA_PATH = RAW / "ufcdata" / "ufc_all_fights_wide.csv"
MASTER_PATH = RAW / "ufc-master.csv"

START_YEAR = 2014
END_YEAR = 2025


def norm(value):
    if pd.isna(value):
        return ""

    return "".join(
        c for c in unicodedata.normalize(
            "NFKD", str(value).casefold()
        )
        if c.isalnum()
    )


def american_probability(price):
    if price < 0:
        return -price / (100 - price)

    return 100 / (100 + price)


def fair_odds(prob):
    if prob >= 0.5:
        return -100 * prob / (1 - prob)

    return 100 * (1 - prob) / prob


def fight_key(date, fighter1, fighter2):
    return (
        date,
        tuple(sorted((norm(fighter1), norm(fighter2))))
    )


# ============================================================
# LOAD DATA
# ============================================================

odds = pd.read_csv(
    ODDS_PATH,
    dtype={"bout_id": str}
)

prefight = pd.read_csv(
    PREFIGHT_PATH,
    dtype={
        "bout_id": str,
        "A_id": str,
        "B_id": str
    }
)

ufcdata = pd.read_csv(
    UFC_DATA_PATH,
    dtype={
        "fight_id": str,
        "f1_id": str,
        "f2_id": str
    },
    low_memory=False
)

master = pd.read_csv(
    MASTER_PATH,
    low_memory=False
)

# Validate identifiers
for name, df in [
    ("odds", odds),
    ("prefight", prefight)
]:
    if (
        df["bout_id"].isna().any()
        or df["bout_id"].duplicated().any()
    ):
        raise ValueError(f"Invalid bout IDs in {name}")

if set(odds.bout_id) != set(prefight.bout_id):
    raise ValueError("Odds and prefight IDs do not match")

# Dates
prefight["date"] = pd.to_datetime(
    prefight["date"], errors="coerce"
).dt.normalize()

ufcdata["event_date"] = pd.to_datetime(
    ufcdata["event_date"], errors="coerce"
).dt.normalize()

master["date"] = pd.to_datetime(
    master["date"], errors="coerce"
).dt.normalize()

# Index datasets
odds = odds.set_index("bout_id")
prefight = prefight.set_index("bout_id")

# Normalised names
prefight["A_norm"] = prefight["A"].map(norm)
prefight["B_norm"] = prefight["B"].map(norm)

ufcdata["f1_norm"] = ufcdata["f1_name"].map(norm)
ufcdata["f2_norm"] = ufcdata["f2_name"].map(norm)

master["R_norm"] = master["R_fighter"].map(norm)
master["B_norm"] = master["B_fighter"].map(norm)

# ============================================================
# BUILD SOURCE LOOKUPS
# ============================================================

# UFCdata by fight ID
ufc_lookup = defaultdict(list)

for j, row in ufcdata.iterrows():
    if pd.notna(row["fight_id"]):
        ufc_lookup[str(row["fight_id"]).lower()].append(j)

# Master by date and fighter names
master_lookup = defaultdict(list)

for j, row in master.iterrows():

    key = fight_key(
        row["date"],
        row["R_fighter"],
        row["B_fighter"]
    )

    master_lookup[key].append(j)


# ============================================================
# RECOVERY
# ============================================================

ufc_recovered = []
master_recovered = []
rejected = []

for bout_id, fight in prefight.iterrows():

    year = fight["date"].year

    if not START_YEAR <= year <= END_YEAR:
        continue

    missing_open = pd.isna(
        odds.at[bout_id, "A_open_prob"]
    )

    missing_close = pd.isna(
        odds.at[bout_id, "A_close_prob"]
    )

    if not missing_open and not missing_close:
        continue

    recovered_from_ufc = False
    reason = ""

    # ========================================================
    # A. UFCdata RECOVERY
    # ========================================================

    candidates = ufc_lookup.get(bout_id.lower(), [])

    if len(candidates) == 1:

        source = ufcdata.loc[candidates[0]]

        same_date = (
            source["event_date"] == fight["date"]
        )

        A_id = str(fight["A_id"]).lower()
        B_id = str(fight["B_id"]).lower()

        f1_id = str(source["f1_id"]).lower()
        f2_id = str(source["f2_id"]).lower()

        # Require BOTH fighter IDs to match.
        forward = (
            f1_id == A_id
            and f2_id == B_id
        )

        reverse = (
            f1_id == B_id
            and f2_id == A_id
        )

        # Additional name check to catch corrupted identities.
        if forward:
            name_agrees = (
                source["f1_norm"] == fight["A_norm"]
                or source["f2_norm"] == fight["B_norm"]
            )

        elif reverse:
            name_agrees = (
                source["f1_norm"] == fight["B_norm"]
                or source["f2_norm"] == fight["A_norm"]
            )

        else:
            name_agrees = False

        if not same_date:
            reason = "UFCdata date conflict"

        elif not (forward or reverse):
            reason = "UFCdata fighter ID conflict"

        elif not name_agrees:
            reason = "UFCdata fighter names conflict"

        else:

            for phase in ["open", "close"]:

                if phase == "open" and not missing_open:
                    continue

                if phase == "close" and not missing_close:
                    continue

                p1 = pd.to_numeric(
                    source[f"f1_{phase}_prob_novig"],
                    errors="coerce"
                )

                p2 = pd.to_numeric(
                    source[f"f2_{phase}_prob_novig"],
                    errors="coerce"
                )

                if not (
                    np.isfinite(p1)
                    and np.isfinite(p2)
                    and 0 < p1 < 1
                    and 0 < p2 < 1
                    and abs(p1 + p2 - 1) < 0.005
                ):
                    continue

                if forward:
                    A_prob, B_prob = p1, p2
                else:
                    A_prob, B_prob = p2, p1

                total = A_prob + B_prob

                A_prob /= total
                B_prob /= total

                odds.at[
                    bout_id, f"A_{phase}_prob"
                ] = A_prob

                odds.at[
                    bout_id, f"B_{phase}_prob"
                ] = B_prob

                odds.at[
                    bout_id, f"{phase}_source"
                ] = "ufcdata"

                recovered_from_ufc = True

                # Maintain existing odds-column conventions.
                if phase == "close":

                    if (
                        pd.isna(odds.at[bout_id, "A_odds"])
                        and pd.isna(odds.at[bout_id, "B_odds"])
                    ):

                        odds.at[bout_id, "A_odds"] = fair_odds(
                            A_prob
                        )

                        odds.at[bout_id, "B_odds"] = fair_odds(
                            B_prob
                        )

                        odds.at[
                            bout_id, "price_kind"
                        ] = "fair_equivalent_only"

            if recovered_from_ufc:
                ufc_recovered.append((bout_id, year))

    elif len(candidates) > 1:
        reason = "Duplicate UFCdata fight IDs"

    else:
        reason = "No UFCdata fight ID match"

    # ========================================================
    # B. MASTER CLOSING ODDS FALLBACK
    # ========================================================

    missing_close = pd.isna(
        odds.at[bout_id, "A_close_prob"]
    )

    if missing_close:

        key = fight_key(
            fight["date"],
            fight["A"],
            fight["B"]
        )

        matches = master_lookup.get(key, [])

        if len(matches) == 1:

            source = master.loc[matches[0]]

            red = pd.to_numeric(
                source["R_odds"], errors="coerce"
            )

            blue = pd.to_numeric(
                source["B_odds"], errors="coerce"
            )

            valid = (
                np.isfinite(red)
                and np.isfinite(blue)
                and abs(red) >= 100
                and abs(blue) >= 100
            )

            if valid:

                if (
                    fight["A_norm"] == source["R_norm"]
                    and fight["B_norm"] == source["B_norm"]
                ):

                    A_odds = red
                    B_odds = blue

                elif (
                    fight["A_norm"] == source["B_norm"]
                    and fight["B_norm"] == source["R_norm"]
                ):

                    A_odds = blue
                    B_odds = red

                else:
                    A_odds = None
                    B_odds = None

                if A_odds is not None:

                    A_prob = american_probability(A_odds)
                    B_prob = american_probability(B_odds)

                    total = A_prob + B_prob

                    odds.at[
                        bout_id, "A_close_prob"
                    ] = A_prob / total

                    odds.at[
                        bout_id, "B_close_prob"
                    ] = B_prob / total

                    # Never replace existing American prices.
                    if (
                        pd.isna(odds.at[bout_id, "A_odds"])
                        and pd.isna(odds.at[bout_id, "B_odds"])
                    ):

                        odds.at[bout_id, "A_odds"] = A_odds
                        odds.at[bout_id, "B_odds"] = B_odds

                        odds.at[
                            bout_id, "price_kind"
                        ] = "existing_assumed_close"

                    odds.at[
                        bout_id, "close_source"
                    ] = "ufc-master.csv"

                    master_recovered.append((bout_id, year))

                    missing_close = False

                else:
                    reason += "; master orientation conflict"

            else:
                reason += "; master odds missing/invalid"

        elif len(matches) > 1:
            reason += "; duplicate master matches"

        else:
            reason += "; no exact master match"

    # ========================================================
    # C. REMAINING MISSING DATA
    # ========================================================

    still_missing_open = pd.isna(
        odds.at[bout_id, "A_open_prob"]
    )

    still_missing_close = pd.isna(
        odds.at[bout_id, "A_close_prob"]
    )

    if still_missing_open or still_missing_close:

        rejected.append({
            "year": year,
            "date": fight["date"].date(),
            "A": fight["A"],
            "B": fight["B"],
            "bout_id": bout_id,
            "missing_open": still_missing_open,
            "missing_close": still_missing_close,
            "reason": reason or "Source odds unavailable"
        })


# ============================================================
# REPORT
# ============================================================

print("\n========== ODDS RECOVERY REPORT ==========\n")

print("UFCdata fights recovered:", len(ufc_recovered))
print("Master closing odds recovered:", len(master_recovered))

for label, records in [
    ("UFCdata", ufc_recovered),
    ("Master", master_recovered)
]:

    print(f"\n{label} recoveries by year:")

    if records:

        recovered_df = pd.DataFrame(
            records,
            columns=["bout_id", "year"]
        )

        print(
            recovered_df.groupby("year")
            .size()
            .to_string()
        )

    else:
        print("None")


# ============================================================
# FINAL COVERAGE
# ============================================================

coverage = prefight[["date"]].copy()

coverage["year"] = coverage["date"].dt.year

coverage["has_open"] = odds[
    ["A_open_prob", "B_open_prob"]
].notna().all(axis=1)

coverage["has_close"] = odds[
    ["A_close_prob", "B_close_prob"]
].notna().all(axis=1)

coverage = coverage[
    coverage["year"].between(START_YEAR, END_YEAR)
]

summary = coverage.groupby("year").agg(
    total=("has_close", "size"),
    opening=("has_open", "sum"),
    closing=("has_close", "sum")
)

summary["missing_open"] = (
    summary["total"] - summary["opening"]
)

summary["missing_close"] = (
    summary["total"] - summary["closing"]
)

print("\n========== FINAL COVERAGE ==========\n")
print(summary.to_string())


# ============================================================
# PRINT REMAINING ANOMALIES
# ============================================================

print("\n========== REMAINING MISSING FIGHTS ==========\n")

if rejected:

    rejected_df = pd.DataFrame(rejected)

    print(
        rejected_df.to_string(index=False)
    )

else:
    print("No missing odds remaining in selected years.")


# ============================================================
# BACKUP AND SAVE
# ============================================================

backup = PROC / (
    "ufc_odds_before_recovery_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    + ".csv"
)

shutil.copy2(ODDS_PATH, backup)

# Remove temporary columns from prefight only.
# The odds dataframe retains its original columns.
odds.reset_index().to_csv(
    ODDS_PATH,
    index=False
)

print("\nBackup:", backup)
print("Updated:", ODDS_PATH)
print("\nDone.")