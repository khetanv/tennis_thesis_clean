
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

TABLES_DIR  = "outputs/tables"
FIGURES_DIR = "outputs/figures"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

WTA_PRED = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED = os.path.join(TABLES_DIR, "atp_predictions.csv")


PRIMARY_THRESHOLDS     = [0.02, 0.05]


SENSITIVITY_THRESHOLDS = [0.00, 0.01, 0.03, 0.08, 0.10]
ALL_THRESHOLDS         = sorted(set(PRIMARY_THRESHOLDS + SENSITIVITY_THRESHOLDS))
MIN_ODDS = 1.01      # data quality lower bound


MAX_ODDS = 5.00      # data quality upper bound
ALPHA = 0.05
KELLY_FRACTION = 0.25
KELLY_CAP = 0.05

WTA_COLOR = "#1f77b4"
ATP_COLOR = "#d62728"


# Bet construction and metrics
def select_fav_bets(preds, edge_thr, surface=None):
    df = preds.copy()
    if surface is not None:
        df = df[df["Surface"] == surface]
    df = df[
        (df["edge"] >= edge_thr) &
        (df["fav_odds"] >= MIN_ODDS) &
        (df["fav_odds"] <= MAX_ODDS)
    ].copy()
    if len(df) == 0:
        return None
    df["won"] = (df["fav_wins"] == 1).astype(int)
    df["odds"] = df["fav_odds"]
    df["profit"] = np.where(df["won"] == 1, df["odds"] - 1.0, -1.0)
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








def kelly_bets(bets):
    """Apply quarter-Kelly staking to an existing bet set."""
    b = bets.copy()
    p = b["model_prob"].values
    odds = b["odds"].values
    kelly_f = (p * (odds - 1) - (1 - p)) / (odds - 1)
    kelly_f = np.where(kelly_f < 0, 0, kelly_f)
    stake = KELLY_FRACTION * kelly_f
    stake = np.minimum(stake, KELLY_CAP)
    b["stake"] = stake
    b["profit"] = np.where(b["won"] == 1, stake * (odds - 1), -stake)
    return b







def kelly_metrics(bets):
    """Metrics specifically for Kelly-staked bets, reporting ROI per unit staked."""
    if bets is None or len(bets) == 0 or bets["stake"].sum() == 0:
        return None
    profit = bets["profit"].values
    stake = bets["stake"].values
    n = len(profit)
    total_staked = stake.sum()
    total_profit = profit.sum()
    roi_per_unit = total_profit / total_staked if total_staked > 0 else np.nan
    std_profit = profit.std(ddof=1) if n > 1 else 0
    t_stat, p_val = stats.ttest_1samp(profit, 0) if std_profit > 0 else (np.nan, np.nan)
    return {
        "bets": n,
        "hit_rate": round(bets["won"].mean(), 4),
        "total_staked": round(total_staked, 2),
        "total_profit": round(total_profit, 2),
        "roi_per_unit_staked": round(roi_per_unit, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }


# Load predictions alk-forward only 

print("Loading predictions...")
wta = pd.read_csv(WTA_PRED, low_memory=False)
atp = pd.read_csv(ATP_PRED, low_memory=False)
wta["Date"] = pd.to_datetime(wta["Date"])
atp["Date"] = pd.to_datetime(atp["Date"])

wta_wf = wta[wta["split_type"] == "walkforward"].copy()
atp_wf = atp[atp["split_type"] == "walkforward"].copy()
print(f"  WTA walk-forward: {len(wta_wf)} rows")
print(f"  ATP walk-forward: {len(atp_wf)} rows")


#  Headline table─

print("\nBuilding headline results...")
headline_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for thr in PRIMARY_THRESHOLDS:
        bets = select_fav_bets(preds, thr)
        m = metrics(bets)
        if m is None:
            continue
        headline_rows.append({
            "tour": tour_name, "split_type": "walkforward",
            "edge_threshold": thr, "min_odds": MIN_ODDS, "max_odds": MAX_ODDS,
            **m,
        })
headline_df = pd.DataFrame(headline_rows)
headline_df.to_csv(os.path.join(TABLES_DIR, "headline_results.csv"), index=False)


# Full threshold 

print("Building threshold sensitivity...")
sensitivity_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for thr in ALL_THRESHOLDS:
        bets = select_fav_bets(preds, thr)
        m = metrics(bets)
        if m is None:
            continue
        sensitivity_rows.append({
            "tour": tour_name, "edge_threshold": thr, **m,
            "is_primary": thr in PRIMARY_THRESHOLDS,
        })
sensitivity_df = pd.DataFrame(sensitivity_rows)
sensitivity_df.to_csv(os.path.join(TABLES_DIR, "threshold_sensitivity.csv"), index=False)


# ─── Surface breakdown

print("Building surface breakdown...")
surface_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for thr in PRIMARY_THRESHOLDS:
        for surface in ["Hard", "Clay", "Grass"]:
            bets = select_fav_bets(preds, thr, surface=surface)
            m = metrics(bets)
            if m is None:
                continue
            surface_rows.append({
                "tour": tour_name, "edge_threshold": thr, "surface": surface, **m,
            })
surface_df = pd.DataFrame(surface_rows)
surface_df.to_csv(os.path.join(TABLES_DIR, "surface_breakdown.csv"), index=False)


# Year-by-year stability 

print("Building year stability...")
year_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for yr in sorted(preds["test_year"].unique()):
        yr_preds = preds[preds["test_year"] == yr]
        bets = select_fav_bets(yr_preds, 0.02)
        m = metrics(bets)
        if m is None:
            continue
        year_rows.append({
            "tour": tour_name, "year": int(yr), "edge_threshold": 0.02, **m,
        })
year_df = pd.DataFrame(year_rows)
year_df.to_csv(os.path.join(TABLES_DIR, "year_stability.csv"), index=False)


#Kelly staking

print("Building Kelly sensitivity...")
kelly_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for thr in PRIMARY_THRESHOLDS:
        flat_bets = select_fav_bets(preds, thr)
        if flat_bets is None:
            continue
        flat_m = metrics(flat_bets)
        kelly_m = kelly_metrics(kelly_bets(flat_bets))
        kelly_rows.append({
            "tour": tour_name, "edge_threshold": thr, "staking": "flat",
            "bets": flat_m["bets"], "hit_rate": flat_m["hit_rate"],
            "roi_per_unit": flat_m["roi"], "p_value": flat_m["p_value"],
        })
        if kelly_m:
            kelly_rows.append({
                "tour": tour_name, "edge_threshold": thr, "staking": "quarter_kelly",
                "bets": kelly_m["bets"], "hit_rate": kelly_m["hit_rate"],
                "roi_per_unit": kelly_m["roi_per_unit_staked"],
                "p_value": kelly_m["p_value"],
            })
kelly_df = pd.DataFrame(kelly_rows)
kelly_df.to_csv(os.path.join(TABLES_DIR, "kelly_sensitivity.csv"), index=False)


# ─── Save bet-level files for both tours at primary thresholds ─

print("Saving bet-level files...")
for tour_name, preds, out_name in [("WTA", wta_wf, "wta_bets.csv"),
                                    ("ATP", atp_wf, "atp_bets.csv")]:
    all_bets = []
    for thr in PRIMARY_THRESHOLDS:
        b = select_fav_bets(preds, thr)
        if b is not None:
            b = b.copy()
            b["threshold"] = thr
            all_bets.append(b)
    if all_bets:
        combined = pd.concat(all_bets, ignore_index=True)
        keep = ["tour", "Date", "year", "Tournament", "Round", "Surface",
                "Winner", "Loser", "fav_name", "dog_name",
                "fav_odds", "model_prob", "b365_prob_fav", "edge",
                "won", "profit", "threshold", "test_year"]
        keep = [c for c in keep if c in combined.columns]
        combined[keep].to_csv(os.path.join(TABLES_DIR, out_name), index=False)




plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

#Figure 1:
print("\nBuilding figures...")
print("  Figure 1: cumulative profit...")
fig, ax = plt.subplots(figsize=(10, 6))
for tour_name, preds, color in [("WTA", wta_wf, WTA_COLOR), ("ATP", atp_wf, ATP_COLOR)]:
    bets = select_fav_bets(preds, 0.02)
    if bets is None:
        continue
    bets = bets.sort_values("Date")
    ax.plot(bets["Date"], bets["profit"].cumsum(),
            label=f"{tour_name} (n={len(bets)})", color=color, linewidth=1.5)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative profit (flat-stake units)")
ax.set_title("Cumulative profit over time — walk-forward, edge ≥ 2%, odds 1.01–5.00")
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "cumulative_profit.png"), dpi=150)
plt.close()


# Figure 2

print("  Figure 2: ROI by threshold...")
fig, ax = plt.subplots(figsize=(10, 6))
for tour_name, color in [("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]:
    sub = sensitivity_df[sensitivity_df["tour"] == tour_name].sort_values("edge_threshold")
    ax.plot(sub["edge_threshold"], sub["roi"], marker="o", color=color,
            label=tour_name, linewidth=2, markersize=7)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
# Mark primary thresholds
for thr in PRIMARY_THRESHOLDS:
    ax.axvline(thr, color="grey", linestyle=":", alpha=0.5)
ax.set_xlabel("Edge threshold")
ax.set_ylabel("ROI per unit staked (flat staking)")
ax.set_title("ROI vs edge threshold — walk-forward favourite-side bets")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "roi_by_threshold.png"), dpi=150)
plt.close()


# Figure 

print("  Figure 3: hit rate by threshold...")
fig, ax = plt.subplots(figsize=(10, 6))
for tour_name, color in [("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]:
    sub = sensitivity_df[sensitivity_df["tour"] == tour_name].sort_values("edge_threshold")
    ax.plot(sub["edge_threshold"], sub["hit_rate"], marker="s", color=color,
            label=tour_name, linewidth=2, markersize=7)
ax.set_xlabel("Edge threshold")
ax.set_ylabel("Hit rate")
ax.set_title("Hit rate vs edge threshold — model confidence is predictive")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "hit_rate_by_threshold.png"), dpi=150)
plt.close()

print("  Figure 4: calibration gap by odds band...")
ODDS_BINS = [(1.01, 1.30), (1.30, 1.50), (1.50, 2.00), (2.00, 3.00), (3.00, 5.00)]
bin_labels = [f"[{lo:.2f}-{hi:.2f})" for lo, hi in ODDS_BINS]

gap_rows = []
for tour_name, preds in [("WTA", wta_wf), ("ATP", atp_wf)]:
    for lo, hi in ODDS_BINS:
        sub = preds[(preds["fav_odds"] >= lo) & (preds["fav_odds"] < hi)]
        if len(sub) < 30:
            gap_rows.append({"tour": tour_name, "band": f"[{lo:.2f}-{hi:.2f})",
                             "n": len(sub), "gap": np.nan})
            continue
        actual  = sub["fav_wins"].mean()
        implied = sub["b365_prob_fav"].mean()
        gap_rows.append({"tour": tour_name, "band": f"[{lo:.2f}-{hi:.2f})",
                         "n": len(sub), "gap": actual - implied})
gap_df = pd.DataFrame(gap_rows)
gap_df.to_csv(os.path.join(TABLES_DIR, "calibration_gap_by_odds.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(bin_labels))
width = 0.35
for i, (tour_name, color) in enumerate([("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]):
    sub = gap_df[gap_df["tour"] == tour_name].set_index("band").reindex(bin_labels)
    bars = ax.bar(x + (i - 0.5) * width, sub["gap"].fillna(0) * 100,
                  width, label=tour_name, color=color)
    for j, bar in enumerate(bars):
        n = int(sub["n"].iloc[j]) if not pd.isna(sub["n"].iloc[j]) else 0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"n={n}", ha="center",
                va="bottom" if bar.get_height() >= 0 else "top", fontsize=8)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(bin_labels)
ax.set_xlabel("Favourite odds band")
ax.set_ylabel("Calibration gap (actual − Bet365 implied), percentage points")
ax.set_title("Bet365 calibration gap by odds band — walk-forward sample")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "calibration_gap_by_odds.png"), dpi=150)
plt.close()





print("  Figure 5: year stability...")
fig, ax = plt.subplots(figsize=(10, 6))
for tour_name, color in [("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]:
    sub = year_df[year_df["tour"] == tour_name].sort_values("year")
    ax.plot(sub["year"], sub["roi"], marker="o", color=color,
            label=tour_name, linewidth=2, markersize=8)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.set_xlabel("Test year")
ax.set_ylabel("ROI per unit staked (flat)")
ax.set_title("Year-by-year ROI — walk-forward, edge ≥ 2%, odds 1.01–5.00")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "year_stability.png"), dpi=150)
plt.close()


# more figues?

print("  Figure 6: WTA vs ATP comparison...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, metric_col, title, ylabel in [
    (axes[0], "roi", "Flat-stake ROI by tour and threshold", "ROI per unit staked"),
    (axes[1], "hit_rate", "Hit rate by tour and threshold", "Hit rate"),
]:
    x = np.arange(len(PRIMARY_THRESHOLDS))
    width = 0.35
    for i, (tour_name, color) in enumerate([("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]):
        sub = headline_df[headline_df["tour"] == tour_name].sort_values("edge_threshold")
        ax.bar(x + (i - 0.5) * width, sub[metric_col], width,
               label=tour_name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(t*100)}%" for t in PRIMARY_THRESHOLDS])
    ax.set_xlabel("Edge threshold")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0 if metric_col == "roi" else sub["hit_rate"].mean(),
               color="grey", linestyle="--", linewidth=0.8)
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "wta_vs_atp.png"), dpi=150)
plt.close()







print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)
print("\nHEADLINE RESULTS (walk-forward, flat staking, favourite-side)")
print(headline_df[["tour", "edge_threshold", "bets", "hit_rate",
                   "roi", "t_stat", "p_value"]].to_string(index=False))

print(f"\nTables  → {TABLES_DIR}/")
for f in ["headline_results", "threshold_sensitivity", "surface_breakdown",
          "year_stability", "kelly_sensitivity", "calibration_gap_by_odds",
          "wta_bets", "atp_bets"]:
    print(f"  {f}.csv")
print(f"\nFigures → {FIGURES_DIR}/")
for f in ["cumulative_profit", "roi_by_threshold", "hit_rate_by_threshold",
          "calibration_gap_by_odds", "year_stability", "wta_vs_atp"]:
    print(f"  {f}.png")
