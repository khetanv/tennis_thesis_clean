"""
06_kelly_test.py — test whether proportional staking rescues the primary test.

Same bet population as primary test. Only the STAKING RULE changes:
    1. Flat (baseline, 1 unit per bet)
    2. Quarter-Kelly (fractional Kelly, standard conservative approach)
    3. Edge-weighted (simple linear scaling by edge magnitude)

Also tests the signal-map cell with the largest calibration gap:
    WTA favourites at odds 1.01-1.30 (where Bet365 underprices by ~4 pp)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

TABLES_DIR = "outputs/tables"
WTA_PRED = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED = os.path.join(TABLES_DIR, "atp_predictions.csv")

# Kelly cap for safety — never stake more than 5% of bankroll on a single bet
KELLY_CAP = 0.05
KELLY_FRACTION = 0.25  # quarter-Kelly


def select_bets(preds, min_odds, max_odds, edge_thr, surface=None):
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
    df["odds"] = df["fav_odds"]
    return df


def flat_stake(bets):
    """Baseline: 1 unit per bet."""
    bets = bets.copy()
    bets["stake"] = 1.0
    bets["profit"] = np.where(bets["won"] == 1, bets["odds"] - 1.0, -1.0)
    return bets


def kelly_stake(bets, fraction=0.25, cap=0.05):
    """
    Quarter-Kelly staking.
    f* = (p*b - q) / b  where p=model_prob, q=1-p, b=odds-1
    stake = fraction * f*, capped at `cap` (fraction of unit bankroll)
    """
    bets = bets.copy()
    p = bets["model_prob"].values
    b = bets["odds"].values - 1.0
    q = 1.0 - p
    kelly_f = (p * b - q) / b
    kelly_f = np.where(kelly_f < 0, 0, kelly_f)  # never bet with negative Kelly
    stake = fraction * kelly_f
    stake = np.minimum(stake, cap)
    bets["stake"] = stake
    bets["profit"] = np.where(bets["won"] == 1, stake * (bets["odds"] - 1.0), -stake)
    return bets


def edge_weighted_stake(bets, cap=0.05):
    """
    Linear scaling by edge magnitude.
    stake = (edge / max_edge_in_population) * cap
    """
    bets = bets.copy()
    max_edge = bets["edge"].max()
    if max_edge <= 0:
        bets["stake"] = 0.0
        bets["profit"] = 0.0
        return bets
    stake = (bets["edge"] / max_edge) * cap
    stake = np.minimum(stake, cap)
    bets["stake"] = stake
    bets["profit"] = np.where(bets["won"] == 1, stake * (bets["odds"] - 1.0), -stake)
    return bets


def metrics(bets, label):
    """Return key metrics for a staked bet set."""
    if bets is None or len(bets) == 0 or bets["stake"].sum() == 0:
        return None
    profit = bets["profit"].values
    stake  = bets["stake"].values
    n = len(profit)
    total_staked = stake.sum()
    total_profit = profit.sum()
    roi_per_bet  = profit.mean()                                   # mean profit per bet
    roi_per_unit = total_profit / total_staked if total_staked > 0 else np.nan  # per unit staked
    hit_rate = bets["won"].mean()
    std_profit = profit.std(ddof=1) if n > 1 else 0
    t_stat, p_val = stats.ttest_1samp(profit, 0) if std_profit > 0 else (np.nan, np.nan)
    return {
        "label": label,
        "bets": n,
        "hit_rate": round(hit_rate, 4),
        "total_staked": round(total_staked, 2),
        "total_profit": round(total_profit, 2),
        "roi_per_bet": round(roi_per_bet, 4),
        "roi_per_unit_staked": round(roi_per_unit, 4),
        "mean_stake": round(stake.mean(), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }


def print_row(m):
    if m is None:
        return
    sig = "***" if m["p_value"] < 0.01 else "**" if m["p_value"] < 0.05 else "*" if m["p_value"] < 0.10 else " "
    print(f"  {m['label']:45s} n={m['bets']:>5d}  "
          f"hit={m['hit_rate']:.4f}  "
          f"staked={m['total_staked']:>8.1f}  "
          f"profit={m['total_profit']:>+7.2f}  "
          f"ROI/unit={m['roi_per_unit_staked']:+.4f}  "
          f"t={m['t_stat']:+.2f}  p={m['p_value']:.4f}{sig}")


# ─────────────────────────────────────────────────────────────
# Load predictions
# ─────────────────────────────────────────────────────────────
wta = pd.read_csv(WTA_PRED, low_memory=False)
atp = pd.read_csv(ATP_PRED, low_memory=False)
wta_wf = wta[wta["split_type"] == "walkforward"].copy()
atp_wf = atp[atp["split_type"] == "walkforward"].copy()

# ─────────────────────────────────────────────────────────────
# Population 1: the PRIMARY TEST cell — WTA Hard, edge≥3%, 1.01-5.00
# ─────────────────────────────────────────────────────────────
print("=" * 100)
print("POPULATION 1: PRIMARY TEST — WTA Hard fav, odds 1.01-5.00, edge >= 3%")
print("=" * 100)
pop1 = select_bets(wta_wf, 1.01, 5.00, 0.03, surface="Hard")
print_row(metrics(flat_stake(pop1), "Flat staking"))
print_row(metrics(kelly_stake(pop1, KELLY_FRACTION, KELLY_CAP), f"Quarter-Kelly (cap {KELLY_CAP:.0%})"))
print_row(metrics(edge_weighted_stake(pop1, KELLY_CAP), f"Edge-weighted (cap {KELLY_CAP:.0%})"))

# ─────────────────────────────────────────────────────────────
# Population 2: WTA All surfaces, edge≥3%, 1.01-5.00
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 100)
print("POPULATION 2: WTA ALL surfaces fav, odds 1.01-5.00, edge >= 3%")
print("=" * 100)
pop2 = select_bets(wta_wf, 1.01, 5.00, 0.03, surface=None)
print_row(metrics(flat_stake(pop2), "Flat staking"))
print_row(metrics(kelly_stake(pop2, KELLY_FRACTION, KELLY_CAP), f"Quarter-Kelly (cap {KELLY_CAP:.0%})"))
print_row(metrics(edge_weighted_stake(pop2, KELLY_CAP), f"Edge-weighted (cap {KELLY_CAP:.0%})"))

# ─────────────────────────────────────────────────────────────
# Population 3: WTA short odds (1.01-1.30) — max signal gap cell
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 100)
print("POPULATION 3: WTA ALL surfaces fav, odds 1.01-1.30, edge >= 0% (max signal cell)")
print("=" * 100)
pop3 = select_bets(wta_wf, 1.01, 1.30, 0.00, surface=None)
print_row(metrics(flat_stake(pop3), "Flat staking"))
print_row(metrics(kelly_stake(pop3, KELLY_FRACTION, KELLY_CAP), f"Quarter-Kelly (cap {KELLY_CAP:.0%})"))
print_row(metrics(edge_weighted_stake(pop3, KELLY_CAP), f"Edge-weighted (cap {KELLY_CAP:.0%})"))

# ─────────────────────────────────────────────────────────────
# Population 4: WTA Hard short odds (1.01-1.30) — strongest cell combo
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 100)
print("POPULATION 4: WTA HARD fav, odds 1.01-1.30, edge >= 0%")
print("=" * 100)
pop4 = select_bets(wta_wf, 1.01, 1.30, 0.00, surface="Hard")
print_row(metrics(flat_stake(pop4), "Flat staking"))
print_row(metrics(kelly_stake(pop4, KELLY_FRACTION, KELLY_CAP), f"Quarter-Kelly (cap {KELLY_CAP:.0%})"))
print_row(metrics(edge_weighted_stake(pop4, KELLY_CAP), f"Edge-weighted (cap {KELLY_CAP:.0%})"))

# ─────────────────────────────────────────────────────────────
# Population 5: ATP control — ATP Hard, edge≥3%, 1.01-5.00
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 100)
print("POPULATION 5: ATP Hard fav, odds 1.01-5.00, edge >= 3% (negative control)")
print("=" * 100)
pop5 = select_bets(atp_wf, 1.01, 5.00, 0.03, surface="Hard")
print_row(metrics(flat_stake(pop5), "Flat staking"))
print_row(metrics(kelly_stake(pop5, KELLY_FRACTION, KELLY_CAP), f"Quarter-Kelly (cap {KELLY_CAP:.0%})"))
print_row(metrics(edge_weighted_stake(pop5, KELLY_CAP), f"Edge-weighted (cap {KELLY_CAP:.0%})"))

print("\n" + "=" * 100)
print("HOW TO READ THIS")
print("=" * 100)
print("  ROI/unit = total profit / total staked (what you actually earn per £1 at risk)")
print("  For Kelly and edge-weighted, bets with higher edge get larger stakes.")
print("  If ROI/unit flips positive under Kelly or edge-weighted but stays negative under flat,")
print("    it means the model's high-confidence bets are actually profitable")
print("    but the average bet is not.")
