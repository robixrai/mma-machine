"""Menu for Hybrid V1 predictions and value picks on upcoming cards.

Put in ufc_pipeline/ and run from the project root:  python ufc_pipeline/predict_upcoming.py
"""
import contextlib, io, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "notebooks"))        # same modules the model was saved with
from save_hybrid_v1 import predict

# Set a weight class by hand if needed, e.g. {"12345": "Heavyweight"} (fight_id: division)
DIVISIONS = {}
HEAVY = {"Heavyweight", "Light Heavyweight"}
DEAD = ["completed", "no_contest", "cancelled", "postponed", "removed"]


def load_history():
    """Run rebuild_history.py without letting it write any files."""
    source = (ROOT / "ufc_pipeline" / "rebuild_history.py").read_text(encoding="utf-8")
    if "WRITE_OUTPUTS = True" not in source and "WRITE_OUTPUTS = False" not in source:
        sys.exit("Cannot find WRITE_OUTPUTS in rebuild_history.py")
    history = {"__file__": str(ROOT / "ufc_pipeline" / "rebuild_history.py")}
    print("Building fighter histories...")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source.replace("WRITE_OUTPUTS = True", "WRITE_OUTPUTS = False"), history)
    f = history["f"]
    print(f"Fight history runs to {f.loc[f.eligible, 'date'].max().date()}")
    return f, history["stats_index"], history["build_history"]


def load_upcoming():
    up = pd.read_csv(PROC / "ufc_upcoming.csv", dtype="string")
    starts = pd.to_datetime(up.event_start_utc, utc=True, errors="coerce")
    keep = (starts > datetime.now(timezone.utc)) & ~up.status.fillna("").isin(DEAD)
    up, starts = up[keep].copy(), starts[keep]
    # Group by event name if the file has one, otherwise by date (US time)
    day = (starts - pd.Timedelta(hours=8)).dt.strftime("%Y-%m-%d")
    name_col = next((c for c in ["event_name", "event"] if c in up.columns), None)
    up["card"] = day
    if name_col:
        first_day = day.groupby(up[name_col]).transform("min")
        up["card"] = (first_day + "  " + up[name_col]).fillna(day)
    return up


def check_history(f, prior):
    """Count past fights whose rebuilt stats differ from the training file."""
    saved = pd.read_csv(PROC / "ufc_prefight.csv", encoding="utf-8-sig",
                        dtype={"bout_id": "string"}).set_index("bout_id")
    both = saved.index.intersection(prior.index)
    for col in ["A_control_share", "A_prior_core_minutes"]:
        same = np.isclose(saved.loc[both, col].astype(float), prior.loc[both, col].astype(float),
                          equal_nan=True)
        if not same.all():
            print(f"Warning: {col} differs from ufc_prefight.csv on {(~same).sum()} fights")


def run_model(history, up):
    """Predict every fight in `up` that has what the model needs."""
    f, stats, build_history = history
    past = f[f.eligible].sort_values("date")
    known = set(past.A_id) | set(past.B_id)
    latest = {}                                    # fighter_id -> most recent weight class
    for row in past.itertuples():
        latest[row.A_id] = latest[row.B_id] = row.division

    ready, skipped = [], []
    for r in up.to_dict("records"):
        label = f"{r['A']} vs {r['B']}"
        if pd.isna(r["A_id"]) or pd.isna(r["B_id"]):
            skipped.append((r["card"], label, "fighter unmatched"))
            continue
        if pd.isna(r["A_open_prob"]) or pd.isna(r["A_current_prob"]):
            skipped.append((r["card"], label, "missing opening or current odds"))
            continue
        division = DIVISIONS.get(r["fight_id"])
        if not division:
            a, b = latest.get(r["A_id"]), latest.get(r["B_id"])
            a, b = a or b, b or a                  # debutant takes the opponent's class
            if not a:
                skipped.append((r["card"], label, "both debuting; add to DIVISIONS"))
                continue
            if a != b and ({a, b} & HEAVY):
                skipped.append((r["card"], label, f"weight class unclear ({a} / {b}); add to DIVISIONS"))
                continue
            division = a
        debut = [r[s] for s in ("A", "B") if r[f"{s}_id"] not in known]
        ready.append({**r, "division": division, "debut": ", ".join(debut)})
    if not ready:
        return [], skipped

    # Add the upcoming fights after all history, so each gets the stats going into it
    last_date = past.date.max()
    future = pd.DataFrame([{
        "bout_id": "next_" + r["fight_id"], "date": last_date + pd.Timedelta(days=365),
        "A_id": r["A_id"], "B_id": r["B_id"], "A": "a", "B": "b", "winner": "a",
        "target_A_win": 0, "finish_group": "other", "elapsed_sec": np.nan,
        "eligible": True, "rounds_ok": False, "core_ok": False} for r in ready])
    prior = build_history(pd.concat([f, future], ignore_index=True), stats).set_index("bout_id")
    x = prior.loc[future.bout_id]
    check_history(f, prior)

    m = np.minimum(x.A_prior_core_minutes, x.B_prior_core_minutes).to_numpy(float)
    diff = (x.A_control_share - x.B_control_share).to_numpy(float)
    control = np.where(m > 0, diff * m / (m + 30), 0.0)      # no history = no control effect
    p = np.array([[float(r["A_open_prob"]), float(r["A_current_prob"])] for r in ready])
    odds = np.log(p / (1 - p))                               # [opening, current], as log-odds
    probs = predict(control, odds, [r["division"] for r in ready],
                    path=ROOT / "models" / "hybrid_v1.npz")
    for r, prob in zip(ready, probs):
        r["A_prob"] = float(prob)

    out = pd.DataFrame({"fight_id": [r["fight_id"] for r in ready], "A": [r["A"] for r in ready],
                        "A_prob": np.round(probs, 4)})
    out.to_csv(PROC / "ufc_model_probs.csv", index=False, encoding="utf-8")
    return ready, skipped


def choose_card(up):
    cards = sorted(up.card.dropna().unique())
    if not cards:
        print("No upcoming cards in ufc_upcoming.csv")
        return None
    print("\nUpcoming cards:")
    for i, card in enumerate(cards, 1):
        print(f"  {i}. {card} ({(up.card == card).sum()} fights)")
    pick = input("Card number (Enter to go back): ").strip()
    if pick.isdecimal() and 1 <= int(pick) <= len(cards):
        return cards[int(pick) - 1]
    return None


def show_predictions(card, ready, skipped):
    print(f"\n=== Predictions: {card} ===")
    for r in ready:
        if r["card"] == card:
            p = r["A_prob"]
            note = f"  [debut: {r['debut']}]" if r["debut"] else ""
            print(f"{r['A']} {p:.0%} vs {r['B']} {1 - p:.0%}  ({r['division']}){note}")
    for c, label, why in skipped:
        if c == card:
            print(f"Skipped {label}: {why}")


def value_picks(card, ready, min_edge):
    """Fighters whose model probability beats the current market probability."""
    picks = []
    for r in ready:
        if r["card"] != card:
            continue
        a_market = float(r["A_current_prob"])
        b_market = r.get("B_current_prob")
        b_market = 1 - a_market if b_market is None or pd.isna(b_market) else float(b_market)
        for side, other, model, market in [("A", "B", r["A_prob"], a_market),
                                           ("B", "A", 1 - r["A_prob"], b_market)]:
            if model - market > min_edge:
                picks.append((model - market, r[side], r[other], model, market, r["debut"]))
    print(f"\n=== Value picks: {card} (edge over {min_edge:.1%}) ===")
    if not picks:
        print("None")
    for edge, name, opp, model, market, debut in sorted(picks, key=lambda v: v[0], reverse=True):
        note = "  [debut fight]" if debut else ""
        print(f"{name} (vs {opp}): model {model:.0%}, market {market:.0%}, "
              f"edge {edge:+.1%}, fair odds {1 / model:.2f}{note}")


def main():
    history = None
    min_edge = 0.02
    while True:
        print("\n1. Predict an upcoming card\n2. Value picks on a card"
              f"\n3. Set minimum edge (now {min_edge:.1%})\n4. Quit")
        choice = input("Choose: ").strip()
        if choice == "4":
            break
        if choice == "3":
            try:
                value = float(input("Minimum edge in percentage points, e.g. 5: ")) / 100
                if not 0 <= value < 1:
                    raise ValueError
                min_edge = value
            except ValueError:
                print("Enter a number from 0 to 99")
            continue
        if choice not in ("1", "2"):
            print("Choose 1-4")
            continue
        up = load_upcoming()                       # re-read so new odds are picked up
        card = choose_card(up)
        if card is None:
            continue
        history = history or load_history()        # slow, so only done once
        ready, skipped = run_model(history, up)
        if choice == "1":
            show_predictions(card, ready, skipped)
            if input("\nShow value picks for this card? (y/n): ").strip().lower() == "y":
                value_picks(card, ready, min_edge)
        else:
            value_picks(card, ready, min_edge)


if __name__ == "__main__":
    main()