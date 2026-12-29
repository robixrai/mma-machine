import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

ODDS_PATH = DATA / "ufc_odds.csv"
FIGHTS_PATH = DATA / "ufc_features.csv"

MIN_POSITIVE_MARGIN = 15.0

# ============================================================
# LOAD DATA
# ============================================================

odds = pd.read_csv(ODDS_PATH)
fights = pd.read_csv(FIGHTS_PATH)

required_odds = ["bout_id", "A_odds", "B_odds"]
required_fights = ["bout_id", "date", "A", "B"]

for col in required_odds:
    if col not in odds.columns:
        raise ValueError(f"Missing odds column: {col}")

for col in required_fights:
    if col not in fights.columns:
        raise ValueError(
            f"Missing fight column: {col}\n"
            f"Available columns: {fights.columns.tolist()}"
        )

# ============================================================
# JOIN FIGHT DETAILS FOR DISPLAY ONLY
# ============================================================

details = fights[
    ["bout_id", "date", "A", "B"]
].drop_duplicates("bout_id")

df = odds.merge(
    details,
    on="bout_id",
    how="left",
    validate="many_to_one"
)

# ============================================================
# ODDS FUNCTIONS
# ============================================================

def american_to_decimal(value):
    if pd.isna(value):
        return np.nan

    value = float(value)

    if value >= 100:
        return 1 + value / 100

    if value <= -100:
        return 1 + 100 / abs(value)

    return np.nan


def margin_percent(a, b):
    da = american_to_decimal(a)
    db = american_to_decimal(b)

    if not np.isfinite(da) or not np.isfinite(db):
        return np.nan

    return 100 * (1 / da + 1 / db - 1)


def fmt(value):
    if pd.isna(value):
        return "MISSING"

    return f"{int(value):+d}"


# ============================================================
# SAVE ONLY ODDS
# ============================================================

def save():
    editable = odds.columns.tolist()

    updated = df[editable].copy()

    updated.to_csv(
        ODDS_PATH,
        index=False
    )

    print("Saved to:", ODDS_PATH)


# ============================================================
# FIND SUSPICIOUS MARGINS
# ============================================================

def suspicious_indices():

    margins = df.apply(
        lambda r: margin_percent(
            r["A_odds"],
            r["B_odds"]
        ),
        axis=1
    )

    flagged = (
        (margins < 0)
        | (margins >= MIN_POSITIVE_MARGIN)
    )

    return df.index[flagged].tolist()


# ============================================================
# DISPLAY FIGHT
# ============================================================

def show_fight(idx, position=None, total=None):

    r = df.loc[idx]

    print("\n" + "=" * 70)

    if position is not None:
        print(f"FIGHT {position}/{total}")

    print("=" * 70)

    print("Date:", r["date"])
    print("Fight:", r["A"], "vs", r["B"])
    print("Bout ID:", r["bout_id"])

    print(
        f"\nA: {r['A']} "
        f"| {fmt(r['A_odds'])}"
    )

    print(
        f"B: {r['B']} "
        f"| {fmt(r['B_odds'])}"
    )

    print(
        f"\nBookmaker margin: "
        f"{margin_percent(r['A_odds'], r['B_odds']):.2f}%"
    )


# ============================================================
# EDIT ODDS
# ============================================================

def input_odds(name, current):

    while True:

        text = input(
            f"{name} odds [{fmt(current)}] "
            "(Enter = keep): "
        ).strip()

        if text == "":
            return current

        try:
            value = int(text)

            if -99 <= value <= 99:
                print("Invalid American odds.")
                continue

            return value

        except ValueError:
            print("Enter odds like -250 or +180.")


def edit_fight(idx):

    show_fight(idx)

    a = input_odds(
        df.at[idx, "A"],
        df.at[idx, "A_odds"]
    )

    b = input_odds(
        df.at[idx, "B"],
        df.at[idx, "B_odds"]
    )

    df.at[idx, "A_odds"] = a
    df.at[idx, "B_odds"] = b

    save()

    print(
        f"New margin: "
        f"{margin_percent(a, b):.2f}%"
    )


# ============================================================
# REVIEW
# ============================================================

def review():

    indices = suspicious_indices()

    if not indices:
        print("No suspicious margins found.")
        return

    pos = 0

    while True:

        if pos >= len(indices):
            print("Review complete.")
            return

        idx = indices[pos]

        show_fight(idx, pos + 1, len(indices))

        print("\n1. Edit odds")
        print("2. Next fight")
        print("3. Previous fight")
        print("4. Jump to fight")
        print("5. Main menu")

        choice = input("Choose: ").strip()

        if choice == "1":
            edit_fight(idx)

        elif choice == "2":
            pos += 1

        elif choice == "3":
            pos = max(0, pos - 1)

        elif choice == "4":
            try:
                number = int(input("Fight number: "))

                if 1 <= number <= len(indices):
                    pos = number - 1
            except ValueError:
                pass

        elif choice == "5":
            return


# ============================================================
# SUMMARY
# ============================================================

def summary():

    margins = df.apply(
        lambda r: margin_percent(
            r["A_odds"],
            r["B_odds"]
        ),
        axis=1
    ).dropna()

    print("\n=== MARGIN SUMMARY ===")
    print("Total fights:", len(df))
    print("Valid odds pairs:", len(margins))
    print("Negative margins:", (margins < 0).sum())
    print(
        f"Margins >= {MIN_POSITIVE_MARGIN}%:",
        (margins >= MIN_POSITIVE_MARGIN).sum()
    )
    print("Average margin:", round(margins.mean(), 2), "%")


# ============================================================
# MAIN MENU
# ============================================================

def main():

    global MIN_POSITIVE_MARGIN

    while True:

        print("\n" + "=" * 70)
        print("UFC ODDS MARGIN EDITOR")
        print("=" * 70)

        print(
            f"Positive margin threshold: "
            f"{MIN_POSITIVE_MARGIN}%"
        )

        print("\n1. Review suspicious fights")
        print("2. Show summary")
        print("3. Change positive margin threshold")
        print("4. Exit")

        choice = input("Choose: ").strip()

        if choice == "1":
            review()

        elif choice == "2":
            summary()

        elif choice == "3":

            try:
                value = float(
                    input("New threshold (%): ")
                )

                if np.isfinite(value) and value >= 0:
                    MIN_POSITIVE_MARGIN = value
                else:
                    print("Invalid threshold.")

            except ValueError:
                print("Invalid threshold.")

        elif choice == "4":
            break


def apply_bookmaker_margins():

    def implied(american):
        if pd.isna(american):
            return np.nan

        american = float(american)

        if american >= 100:
            return 100 / (american + 100)

        if american <= -100:
            return abs(american) / (abs(american) + 100)

        return np.nan

    def to_american(prob):
        if not np.isfinite(prob) or not 0 < prob < 1:
            return np.nan

        if prob >= 0.5:
            return -100 * prob / (1 - prob)

        return 100 * (1 - prob) / prob

    updated = 0
    skipped = 0

    for idx, row in df.iterrows():

        kind = row["price_kind"]

        if kind not in [
            "fair_equivalent_only",
            "existing_assumed_close"
        ]:
            continue

        pa = implied(row["A_odds"])
        pb = implied(row["B_odds"])

        if not np.isfinite(pa) or not np.isfinite(pb):
            skipped += 1
            continue

        current_total = pa + pb

        target_total = 1.04

        new_pa = pa * target_total / current_total
        new_pb = pb * target_total / current_total

        if new_pa >= 1 or new_pb >= 1:
            skipped += 1
            continue

        df.at[idx, "A_odds"] = to_american(new_pa)
        df.at[idx, "B_odds"] = to_american(new_pb)

        updated += 1

    save()

    print(f"\nUpdated fights: {updated}")
    print(f"Skipped fights: {skipped}")

if __name__ == "__main__":
    apply_bookmaker_margins()
    main()
