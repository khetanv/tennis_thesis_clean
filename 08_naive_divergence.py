

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"
FIGURES_DIR   = "outputs/figures"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

WTA_FEAT = os.path.join(PROCESSED_DIR, "wta_features.csv")
ATP_FEAT = os.path.join(PROCESSED_DIR, "atp_bestof3_features.csv")

WALKFWD_TEST_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
PRIMARY_THRESHOLDS = [0.02, 0.05]
MIN_ODDS = 1.01
MAX_ODDS = 5.00

WTA_COLOR = "#1f77b4"
ATP_COLOR = "#d62728"


def simulate_naive(df, threshold):
    """
    Naïve divergence rule:
      favourite bet if divergence >= +threshold
      underdog  bet if divergence <= -threshold
    divergence is already pinn_prob_fav - b365_prob_fav in the feature file.
    """
    bets = []
    fav_mask = (
        (df["divergence"] >= threshold) &
        (df["fav_odds"] >= MIN_ODDS) &
        (df["fav_odds"] <= MAX_ODDS)
    )
    dog_mask = (
        (df["divergence"] <= -threshold) &
        (df["dog_odds"] >= MIN_ODDS) &
        (df["dog_odds"] <= MAX_ODDS) &
        ~fav_mask  # can't bet both sides on the same match
    )

    fav_bets = df[fav_mask].copy()
    fav_bets["side"] = "fav"
    fav_bets["odds"] = fav_bets["fav_odds"]
    fav_bets["won"] = (fav_bets["fav_wins"] == 1).astype(int)
    fav_bets["profit"] = np.where(fav_bets["won"] == 1, fav_bets["odds"] - 1.0, -1.0)

    dog_bets = df[dog_mask].copy()
    dog_bets["side"] = "dog"
    dog_bets["odds"] = dog_bets["dog_odds"]
    dog_bets["won"] = (dog_bets["fav_wins"] == 0).astype(int)
    dog_bets["profit"] = np.where(dog_bets["won"] == 1, dog_bets["odds"] - 1.0, -1.0)

    return pd.concat([fav_bets, dog_bets], ignore_index=True)


def metrics(bets):
    if bets is None or len(bets) < 10:
        return None
    profit = bets["profit"].values
    n = len(profit)
    mean_p = profit.mean()
    std_p = profit.std(ddof=1) if n > 1 else 0
    t_stat, p_val = stats.ttest_1samp(profit, 0) if std_p > 0 else (np.nan, np.nan)
    return {
        "bets": n,
        "hit_rate": round(bets["won"].mean(), 4),
        "roi": round(mean_p, 4),
        "std_profit": round(std_p, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "total_profit": round(profit.sum(), 2),
    }


def evaluate_tour(path, tour_name):
    print(f"\n── {tour_name} naïve divergence ──")
    df = pd.read_csv(path, low_memory=False)
    # Restrict to same walk-forward test years as XGBoost for fair comparison
    df = df[df["year"].isin(WALKFWD_TEST_YEARS)].copy()
    print(f"  test-year rows loaded: {len(df)}")

    results = []
    for thr in PRIMARY_THRESHOLDS:
        bets = simulate_naive(df, thr)
        m = metrics(bets)
        if m is None:
            print(f"  threshold {thr}: insufficient bets")
            continue
        # Also split by side for diagnostic visibility
        fav_m = metrics(bets[bets["side"] == "fav"])
        dog_m = metrics(bets[bets["side"] == "dog"])

        print(f"  threshold {thr}: n={m['bets']:>5d}  hit={m['hit_rate']:.4f}  "
              f"roi={m['roi']:+.4f}  p={m['p_value']:.4f}")
        if fav_m:
            print(f"    fav side:   n={fav_m['bets']:>5d}  hit={fav_m['hit_rate']:.4f}  "
                  f"roi={fav_m['roi']:+.4f}")
        if dog_m:
            print(f"    dog side:   n={dog_m['bets']:>5d}  hit={dog_m['hit_rate']:.4f}  "
                  f"roi={dog_m['roi']:+.4f}")

        results.append({
            "classifier": "NaiveDivergence",
            "tour": tour_name,
            "edge_threshold": thr,
            **m,
            "fav_bets": fav_m["bets"] if fav_m else 0,
            "fav_roi": fav_m["roi"] if fav_m else np.nan,
            "dog_bets": dog_m["bets"] if dog_m else 0,
            "dog_roi": dog_m["roi"] if dog_m else np.nan,
        })
    return results


# ─── Run both
all_results = []
all_results.extend(evaluate_tour(WTA_FEAT, "WTA"))
all_results.extend(evaluate_tour(ATP_FEAT, "ATP"))

naive_df = pd.DataFrame(all_results)
naive_df.to_csv(os.path.join(TABLES_DIR, "naive_divergence_results.csv"), index=False)







# ─── Compare to XGBoost headline ────────────────────────────────
print("\n" + "=" * 90)
print("COMPARISON: NAIVE DIVERGENCE vs XGBOOST (walk-forward, primary thresholds)")
print("=" * 90)

xgb_headline = pd.read_csv(os.path.join(TABLES_DIR, "headline_results.csv"))
xgb_slim = xgb_headline[["tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]].copy()
xgb_slim["strategy"] = "XGBoost (fav only)"

naive_slim = naive_df[["tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]].copy()
naive_slim["strategy"] = "Naive divergence (both sides)"

combined = pd.concat([xgb_slim, naive_slim], ignore_index=True)
combined = combined[["strategy", "tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]]
combined = combined.sort_values(["tour", "edge_threshold", "strategy"])
print("\n" + combined.to_string(index=False))

# Also include a favourite-only naïve version for the cleanest XGB comparison
print("\n" + "=" * 90)
print("ALSO: NAIVE DIVERGENCE, FAVOURITE-ONLY (matches XGBoost bet construction)")
print("=" * 90)
fav_only_rows = []
for path, tour_name in [(WTA_FEAT, "WTA"), (ATP_FEAT, "ATP")]:
    df = pd.read_csv(path, low_memory=False)
    df = df[df["year"].isin(WALKFWD_TEST_YEARS)].copy()
    for thr in PRIMARY_THRESHOLDS:
        bets = simulate_naive(df, thr)
        fav_only = bets[bets["side"] == "fav"]
        m = metrics(fav_only)
        if m:
            fav_only_rows.append({
                "strategy": "Naive divergence (fav only)",
                "tour": tour_name,
                "edge_threshold": thr,
                **m,
            })
fav_only_df = pd.DataFrame(fav_only_rows)
print(fav_only_df[["strategy", "tour", "edge_threshold", "bets",
                   "hit_rate", "roi", "p_value"]].to_string(index=False))

# ───  side-by-side bar chart
print("\nBuilding comparison figure...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
strategies = ["XGBoost", "Naive div (fav only)", "Naive div (both sides)"]
x = np.arange(len(PRIMARY_THRESHOLDS))
width = 0.25

for ax, tour_name, color in [(axes[0], "WTA", WTA_COLOR), (axes[1], "ATP", ATP_COLOR)]:
    xgb_vals = [xgb_slim[(xgb_slim["tour"] == tour_name) &
                          (xgb_slim["edge_threshold"] == t)]["roi"].values[0]
                for t in PRIMARY_THRESHOLDS]
    naive_fav_vals = [fav_only_df[(fav_only_df["tour"] == tour_name) &
                                    (fav_only_df["edge_threshold"] == t)]["roi"].values[0]
                       for t in PRIMARY_THRESHOLDS]
    naive_both_vals = [naive_slim[(naive_slim["tour"] == tour_name) &
                                    (naive_slim["edge_threshold"] == t)]["roi"].values[0]
                        for t in PRIMARY_THRESHOLDS]

    ax.bar(x - width, xgb_vals,      width, label="XGBoost (fav only)",  color=color, alpha=1.0)
    ax.bar(x,         naive_fav_vals, width, label="Naive div (fav only)", color=color, alpha=0.6)
    ax.bar(x + width, naive_both_vals, width, label="Naive div (both sides)", color=color, alpha=0.3)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(t*100)}%" for t in PRIMARY_THRESHOLDS])
    ax.set_xlabel("Edge threshold")
    ax.set_ylabel("ROI per unit staked")
    ax.set_title(f"{tour_name}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("XGBoost vs Naive divergence baseline — walk-forward",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "naive_vs_xgboost.png"),
            dpi=150, bbox_inches="tight")
plt.close()

print(f"\nTables  → {TABLES_DIR}/naive_divergence_results.csv")
print(f"Figure  → {FIGURES_DIR}/naive_vs_xgboost.png")
