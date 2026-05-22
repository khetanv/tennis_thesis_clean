"""
05_primary_test.py — run the pre-registered primary test and supporting comparisons.

PRIMARY HEADLINE TEST (committed before seeing ROI):
    WTA, walk-forward, HARD court, favourites only,
    odds 1.01-5.00, edge threshold 0.03

Supporting comparisons (NOT the headline):
    - WTA All surfaces, same rules
    - ATP equivalent (negative control — market efficiency comparison)
    - Surface breakdown (Hard / Clay / Grass) for WTA
    - WTA year-by-year stability check on primary test
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

TABLES_DIR = "outputs/tables"
WTA_PRED = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED = os.path.join(TABLES_DIR, "atp_predictions.csv")

# Pre-registered primary test parameters
MIN_ODDS = 1.01
MAX_ODDS = 5.00
EDGE_THRESHOLD = 0.03


def simulate_favourite_bets(preds, min_odds, max_odds, edge_thr, surface=None):
    """Simulate betting only on favourites with given filters."""
    df = preds.copy()
    if surface is not None:
        df = df[df["Surface"] == surface]
    df = df[
        (df["edge"] >= edge_thr) &
        (df["fav_odds"] >= min_odds) &
        (df["fav_odds"] <= max_odds)
    ].copy()
    if len(df) == 0:
        return None
    df["won"] = (df["fav_wins"] == 1).astype(int)
    df["profit"] = np.where(df["won"] == 1, df["fav_odds"] - 1.0, -1.0)
    return df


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
        "mean_profit": round(mean_p, 4),
        "std_profit": round(std_p, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "total_profit": round(profit.sum(), 2),
    }


def format_row(label, m):
    if m is None:
        return f"  {label:45s} NO BETS"
    sig = "***" if m["p_value"] < 0.01 else "**" if m["p_value"] < 0.05 else "*" if m["p_value"] < 0.10 else " "
    return (f"  {label:45s} "
            f"n={m['bets']:>5d}  hit={m['hit_rate']:.4f}  "
            f"ROI={m['roi']:+.4f}  t={m['t_stat']:+.2f}  p={m['p_value']:.4f}{sig}")


# Load predictions — walk-forward only
wta = pd.read_csv(WTA_PRED, low_memory=False)
atp = pd.read_csv(ATP_PRED, low_memory=False)
wta_wf = wta[wta["split_type"] == "walkforward"].copy()
atp_wf = atp[atp["split_type"] == "walkforward"].copy()

print("=" * 90)
print("PRIMARY HEADLINE TEST (pre-registered before seeing results)")
print("=" * 90)
print(f"Configuration: WTA walk-forward, HARD court, favourites only,")
print(f"               odds [{MIN_ODDS}, {MAX_ODDS}], edge threshold {EDGE_THRESHOLD}")
print()

primary_bets = simulate_favourite_bets(wta_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD, surface="Hard")
primary_m = metrics(primary_bets)
print(format_row("★ PRIMARY: WTA Hard fav 1.01-5.00 edge>=3%", primary_m))

print()
print("=" * 90)
print("SUPPORTING RESULTS (for context, not the headline)")
print("=" * 90)

# WTA all surfaces
m = metrics(simulate_favourite_bets(wta_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD))
print(format_row("WTA All surfaces fav 1.01-5.00 edge>=3%", m))

# WTA by surface
for surface in ["Hard", "Clay", "Grass"]:
    m = metrics(simulate_favourite_bets(wta_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD, surface=surface))
    print(format_row(f"WTA {surface} fav 1.01-5.00 edge>=3%", m))

# ATP equivalent (negative control)
print()
m = metrics(simulate_favourite_bets(atp_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD, surface="Hard"))
print(format_row("ATP Hard fav 1.01-5.00 edge>=3% (control)", m))
m = metrics(simulate_favourite_bets(atp_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD))
print(format_row("ATP All fav 1.01-5.00 edge>=3% (control)", m))

# Different edge thresholds on WTA Hard (sensitivity)
print()
print("Edge threshold sensitivity on WTA Hard favourites:")
for thr in [0.00, 0.01, 0.02, 0.03, 0.05]:
    m = metrics(simulate_favourite_bets(wta_wf, MIN_ODDS, MAX_ODDS, thr, surface="Hard"))
    marker = " ★" if thr == EDGE_THRESHOLD else "  "
    print(format_row(f"{marker}WTA Hard fav edge>={thr:.2f}", m))

# Year-by-year stability on primary test
print()
print("=" * 90)
print("YEAR-BY-YEAR STABILITY CHECK — PRIMARY TEST")
print("=" * 90)
primary_wf = simulate_favourite_bets(wta_wf, MIN_ODDS, MAX_ODDS, EDGE_THRESHOLD, surface="Hard")
if primary_wf is not None:
    for yr in sorted(primary_wf["test_year"].unique()):
        yr_bets = primary_wf[primary_wf["test_year"] == yr]
        m = metrics(yr_bets)
        if m:
            print(format_row(f"WTA Hard fav {int(yr)}", m))

# Save headline to file
if primary_m is not None:
    headline_df = pd.DataFrame([{
        "test": "PRIMARY",
        "tour": "WTA",
        "split_type": "walkforward",
        "surface": "Hard",
        "side": "favourite",
        "min_odds": MIN_ODDS,
        "max_odds": MAX_ODDS,
        "edge_threshold": EDGE_THRESHOLD,
        **primary_m,
    }])
    headline_df.to_csv(os.path.join(TABLES_DIR, "primary_test_result.csv"), index=False)
    print(f"\nHeadline result saved to: {os.path.join(TABLES_DIR, 'primary_test_result.csv')}")

print("\n" + "=" * 90)
print("INTERPRETATION GUIDE")
print("=" * 90)
if primary_m:
    roi = primary_m["roi"]
    p = primary_m["p_value"]
    if roi > 0 and p < 0.05:
        print("  → PRIMARY TEST POSITIVE AND SIGNIFICANT.")
        print("    You have a defensible headline finding.")
    elif roi > 0 and p < 0.15:
        print("  → PRIMARY TEST POSITIVE BUT MARGINAL.")
        print("    Directionally consistent with hypothesis; needs careful framing.")
    elif roi > 0:
        print("  → PRIMARY TEST POSITIVE BUT NOT SIGNIFICANT.")
        print("    Report as directional finding only.")
    else:
        print("  → PRIMARY TEST NOT POSITIVE.")
        print("    Pivot to honest negative-result framing.")
