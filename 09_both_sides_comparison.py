

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

TABLES_DIR  = "outputs/tables"
FIGURES_DIR = "outputs/figures"

WTA_PRED = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED = os.path.join(TABLES_DIR, "atp_predictions.csv")

PRIMARY_THRESHOLDS = [0.02, 0.05,0.07,0.1,0.12,0.15]
MIN_ODDS = 1.01
MAX_ODDS = 5.00

WTA_COLOR = "#1f77b4"
ATP_COLOR = "#d62728"


def metrics(profit, won):
    n = len(profit)
    if n < 10:
        return None
    mean_p = profit.mean()
    std_p  = profit.std(ddof=1) if n > 1 else 0
    t_stat, p_val = stats.ttest_1samp(profit, 0) if std_p > 0 else (np.nan, np.nan)
    return {
        "bets": n,
        "hit_rate": round(won.mean(), 4),
        "roi": round(mean_p, 4),
        "std_profit": round(std_p, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }


def xgb_fav_only(preds, threshold):
    df = preds[
        (preds["edge"] >= threshold) &
        (preds["fav_odds"] >= MIN_ODDS) &
        (preds["fav_odds"] <= MAX_ODDS)
    ]
    if len(df) < 10:
        return None
    won = (df["fav_wins"] == 1).astype(int)
    profit = np.where(won == 1, df["fav_odds"].values - 1.0, -1.0)
    return metrics(profit, won)


def xgb_both_sides(preds, threshold):
    """Bet favourite if edge >= +thr, bet underdog if edge <= -thr. Same odds band."""
    # Favourite bets
    fav_mask = (
        (preds["edge"] >= threshold) &
        (preds["fav_odds"] >= MIN_ODDS) &
        (preds["fav_odds"] <= MAX_ODDS)
    )
    # Underdog bets
    dog_mask = (
        (preds["edge"] <= -threshold) &
        (preds["dog_odds"] >= MIN_ODDS) &
        (preds["dog_odds"] <= MAX_ODDS) &
        ~fav_mask  # can't bet both sides of same match
    )

    fav = preds[fav_mask]
    dog = preds[dog_mask]

    fav_won = (fav["fav_wins"] == 1).astype(int)
    fav_profit = np.where(fav_won == 1, fav["fav_odds"].values - 1.0, -1.0)

    dog_won = (dog["fav_wins"] == 0).astype(int)
    dog_profit = np.where(dog_won == 1, dog["dog_odds"].values - 1.0, -1.0)

    all_profit = np.concatenate([fav_profit, dog_profit])
    all_won = pd.concat([fav_won, dog_won], ignore_index=True)

    overall = metrics(all_profit, all_won)
    fav_stats = metrics(fav_profit, fav_won) if len(fav_profit) >= 10 else None
    dog_stats = metrics(dog_profit, dog_won) if len(dog_profit) >= 10 else None

    return overall, fav_stats, dog_stats







print("Loading walk-forward predictions...")
wta = pd.read_csv(WTA_PRED, low_memory=False)
atp = pd.read_csv(ATP_PRED, low_memory=False)
wta_wf = wta[wta["split_type"] == "walkforward"].copy()
atp_wf = atp[atp["split_type"] == "walkforward"].copy()
print(f"  WTA walk-forward: {len(wta_wf)}")
print(f"  ATP walk-forward: {len(atp_wf)}")





rows = []
side_diagnostic = []

for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    print(f"\n── {tour_name} ──")
    for thr in PRIMARY_THRESHOLDS:
        # XGBoost favourite-only (headline)
        fav_only = xgb_fav_only(preds, thr)
        if fav_only:
            rows.append({"strategy": "XGBoost fav-only", "tour": tour_name,
                         "threshold": thr, **fav_only})
            print(f"  thr={thr:.2f}  XGB fav-only:  n={fav_only['bets']:>5d}  "
                  f"hit={fav_only['hit_rate']:.4f}  roi={fav_only['roi']:+.4f}  p={fav_only['p_value']:.4f}")

        # XGBoost both-sides
        both, fav_side, dog_side = xgb_both_sides(preds, thr)
        if both:
            rows.append({"strategy": "XGBoost both-sides", "tour": tour_name,
                         "threshold": thr, **both})
            print(f"  thr={thr:.2f}  XGB both-sides: n={both['bets']:>5d}  "
                  f"hit={both['hit_rate']:.4f}  roi={both['roi']:+.4f}  p={both['p_value']:.4f}")
            if fav_side:
                print(f"    fav side: n={fav_side['bets']:>5d}  hit={fav_side['hit_rate']:.4f}  roi={fav_side['roi']:+.4f}")
                side_diagnostic.append({"strategy": "XGBoost fav side",
                                         "tour": tour_name, "threshold": thr, **fav_side})
            if dog_side:
                print(f"    dog side: n={dog_side['bets']:>5d}  hit={dog_side['hit_rate']:.4f}  roi={dog_side['roi']:+.4f}")
                side_diagnostic.append({"strategy": "XGBoost dog side",
                                         "tour": tour_name, "threshold": thr, **dog_side})




























naive = pd.read_csv(os.path.join(TABLES_DIR, "naive_divergence_results.csv"))
for _, r in naive.iterrows():
    rows.append({
        "strategy": "Naive divergence both-sides",
        "tour": r["tour"],
        "threshold": r["edge_threshold"],
        "bets": r["bets"], "hit_rate": r["hit_rate"],
        "roi": r["roi"], "std_profit": r.get("std_profit", np.nan),
        "t_stat": r.get("t_stat", np.nan), "p_value": r["p_value"],
    })

comparison = pd.DataFrame(rows)
comparison = comparison[["strategy", "tour", "threshold", "bets", "hit_rate",
                          "roi", "t_stat", "p_value"]]
comparison = comparison.sort_values(["tour", "threshold", "strategy"]).reset_index(drop=True)
comparison.to_csv(os.path.join(TABLES_DIR, "strategy_comparison.csv"), index=False)

side_df = pd.DataFrame(side_diagnostic)
if len(side_df):
    side_df.to_csv(os.path.join(TABLES_DIR, "xgb_side_diagnostic.csv"), index=False)



print("\n" + "=" * 100)
print("FULL STRATEGY COMPARISON — walk-forward, primary thresholds")
print("=" * 100)
print(comparison.to_string(index=False))












print("\nBuilding comparison figure...")
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
strategies = ["XGBoost fav-only", "XGBoost both-sides", "Naive divergence both-sides"]
x = np.arange(len(PRIMARY_THRESHOLDS))
width = 0.25

for ax, tour_name, color in [(axes[0], "WTA", WTA_COLOR), (axes[1], "ATP", ATP_COLOR)]:
    for i, strat in enumerate(strategies):
        vals = []
        for thr in PRIMARY_THRESHOLDS:
            row = comparison[(comparison["tour"] == tour_name) &
                             (comparison["threshold"] == thr) &
                             (comparison["strategy"] == strat)]
            vals.append(row["roi"].values[0] if len(row) else 0)
        alpha = [1.0, 0.65, 0.35][i]
        ax.bar(x + (i - 1) * width, vals, width, label=strat, color=color, alpha=alpha)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(t*100)}%" for t in PRIMARY_THRESHOLDS])
    ax.set_xlabel("Edge threshold")
    ax.set_ylabel("ROI per unit staked")
    ax.set_title(tour_name)
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("XGBoost favourite-only vs both-sides vs naive divergence",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "strategy_comparison.png"),
            dpi=150, bbox_inches="tight")
plt.close()

print(f"\nTables  → {TABLES_DIR}/strategy_comparison.csv")
print(f"          {TABLES_DIR}/xgb_side_diagnostic.csv")
print(f"Figure  → {FIGURES_DIR}/strategy_comparison.png")
