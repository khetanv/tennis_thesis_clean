"""
diagnose_signal_map.py — find where the model has real predictive signal.

Reads existing predictions (no retraining), bins them by tour x surface x odds band x
edge threshold, and reports calibration gap (actual win rate vs Bet365 implied).

We do NOT compute betting ROI here. The point is to identify cells where the
model is correctly more accurate than Bet365, then commit to ONE primary betting
test based on that finding.
"""

import os
import numpy as np
import pandas as pd

TABLES_DIR = "outputs/tables"
WTA_PRED = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED = os.path.join(TABLES_DIR, "atp_predictions.csv")
OUT_PATH = os.path.join(TABLES_DIR, "signal_map.csv")

# Odds bands to test (lower bound inclusive, upper exclusive except last)
ODDS_BANDS = [
    (1.01, 1.30),
    (1.30, 1.50),
    (1.50, 2.00),
    (2.00, 3.00),
    (3.00, 5.00),
    (1.01, 5.00),  # all
]

EDGE_THRESHOLDS = [0.00, 0.01, 0.02, 0.03, 0.05]
SURFACES = ["Hard", "Clay", "Grass", "All"]
SIDES = ["fav", "dog"]


def cell_metrics(preds, side, surface, odds_lo, odds_hi, threshold):
    """Compute calibration metrics for one cell."""
    df = preds.copy()

    if surface != "All":
        df = df[df["Surface"] == surface]

    if side == "fav":
        # Bet on favourite when edge >= threshold and fav_odds in band
        df = df[(df["edge"] >= threshold) &
                (df["fav_odds"] >= odds_lo) & (df["fav_odds"] < odds_hi)]
        actual_win_rate = df["fav_wins"].mean() if len(df) else np.nan
        bet365_implied  = df["b365_prob_fav"].mean() if len(df) else np.nan
        model_pred      = df["model_prob"].mean() if len(df) else np.nan
        avg_odds        = df["fav_odds"].mean() if len(df) else np.nan
    else:
        # Bet on underdog when edge <= -threshold and dog_odds in band
        df = df[(df["edge"] <= -threshold) &
                (df["dog_odds"] >= odds_lo) & (df["dog_odds"] < odds_hi)]
        # Underdog wins when fav loses
        actual_win_rate = (1 - df["fav_wins"]).mean() if len(df) else np.nan
        bet365_implied  = (1 - df["b365_prob_fav"]).mean() if len(df) else np.nan
        model_pred      = (1 - df["model_prob"]).mean() if len(df) else np.nan
        avg_odds        = df["dog_odds"].mean() if len(df) else np.nan

    n = len(df)
    if n < 30:
        return None

    calibration_gap = actual_win_rate - bet365_implied
    model_correctness = actual_win_rate - model_pred

    # Simple "expected ROI" sanity check from win rate and avg odds (NOT actual ROI)
    expected_roi = actual_win_rate * (avg_odds - 1) - (1 - actual_win_rate)

    # Signal strength: scale calibration gap by sqrt(n) for stability
    signal_strength = calibration_gap * np.sqrt(n) if not np.isnan(calibration_gap) else 0

    return {
        "n": n,
        "actual_win_rate": round(actual_win_rate, 4),
        "bet365_implied": round(bet365_implied, 4),
        "model_predicted": round(model_pred, 4),
        "calibration_gap": round(calibration_gap, 4),
        "model_calibration_error": round(model_correctness, 4),
        "avg_odds": round(avg_odds, 4),
        "expected_roi": round(expected_roi, 4),
        "signal_strength": round(signal_strength, 4),
    }


def build_signal_map(preds_path, tour_name):
    print(f"\n── {tour_name} signal map ──")
    preds = pd.read_csv(preds_path, low_memory=False)
    # Walk-forward only — cleaner than mixing static + walk-forward
    preds = preds[preds["split_type"] == "walkforward"].copy()
    print(f"  walk-forward predictions loaded: {len(preds)}")

    rows = []
    for surface in SURFACES:
        for side in SIDES:
            for odds_lo, odds_hi in ODDS_BANDS:
                for thr in EDGE_THRESHOLDS:
                    m = cell_metrics(preds, side, surface, odds_lo, odds_hi, thr)
                    if m is None:
                        continue
                    rows.append({
                        "tour": tour_name,
                        "surface": surface,
                        "side": side,
                        "odds_band": f"[{odds_lo:.2f}-{odds_hi:.2f})",
                        "edge_threshold": thr,
                        **m,
                    })
    return pd.DataFrame(rows)


# Build maps for both tours
wta_map = build_signal_map(WTA_PRED, "WTA")
atp_map = build_signal_map(ATP_PRED, "ATP")
all_map = pd.concat([wta_map, atp_map], ignore_index=True)
all_map.to_csv(OUT_PATH, index=False)

# ── Show the strongest signal cells ─────────────────────────────
print("\n" + "=" * 90)
print("TOP 15 CELLS BY SIGNAL STRENGTH (calibration_gap * sqrt(n))")
print("With minimum sample size of 200 to avoid tiny-cell noise")
print("=" * 90)

big_enough = all_map[all_map["n"] >= 200].copy()
top = big_enough.sort_values("signal_strength", ascending=False).head(15)
print(top[["tour", "surface", "side", "odds_band", "edge_threshold",
           "n", "actual_win_rate", "bet365_implied", "calibration_gap",
           "expected_roi", "signal_strength"]].to_string(index=False))

print("\n" + "=" * 90)
print("WORST 5 CELLS (where Bet365 beats the model)")
print("=" * 90)
worst = big_enough.sort_values("signal_strength", ascending=True).head(5)
print(worst[["tour", "surface", "side", "odds_band", "edge_threshold",
             "n", "actual_win_rate", "bet365_implied", "calibration_gap",
             "expected_roi", "signal_strength"]].to_string(index=False))

print("\n" + "=" * 90)
print("BREAKDOWN BY TOUR (overall signal direction)")
print("=" * 90)
for tour in ["WTA", "ATP"]:
    sub = big_enough[big_enough["tour"] == tour]
    pos = (sub["calibration_gap"] > 0).sum()
    neg = (sub["calibration_gap"] < 0).sum()
    mean_gap = sub["calibration_gap"].mean()
    print(f"  {tour}: {len(sub)} cells, {pos} positive, {neg} negative, mean gap {mean_gap:+.4f}")

print(f"\nFull signal map saved to: {OUT_PATH}")
print(f"Total cells: {len(all_map)}")
print(f"Cells with n >= 200: {len(big_enough)}")
