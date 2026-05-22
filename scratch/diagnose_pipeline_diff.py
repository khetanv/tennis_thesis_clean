"""
diagnose_pipeline_diff.py — find the exact point where old and new pipelines diverge.

Runs BOTH pipelines side-by-side on the same raw WTA file and compares at every step.
"""

import os
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

warnings.filterwarnings("ignore")

RAW_FILE = "data/raw/wta_odds_2015_2024.csv"

FEATURE_COLS = [
    "pinn_prob_fav", "b365_prob_fav", "divergence",
    "rank_diff", "log_rank_ratio", "surface_code",
    "pinn_vig", "fav_roll_avg",
]

MODEL_PARAMS_OLD = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="logloss",
    random_state=42, verbosity=0
)
MODEL_PARAMS_NEW = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    objective="binary:logistic", eval_metric="logloss",
    random_state=42, n_jobs=-1, verbosity=0
)

SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2}
WALK_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]


# ───────────────────────────────────────────────────────────────
# OLD pipeline — exact copy from unified_backtest_compare.py
# ───────────────────────────────────────────────────────────────
def load_old(path):
    df = pd.read_csv(path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["year"] = df["Date"].dt.year
    df = df.dropna(subset=["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"])
    df = df[
        (pd.to_numeric(df["PSW"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["PSL"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["B365W"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["B365L"], errors="coerce") > 1.01)
    ].copy()
    for col in ["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"]).copy()

    df["fav_wins"] = (df["B365W"] < df["B365L"]).astype(int)
    df["fav_odds"] = np.where(df["fav_wins"] == 1, df["B365W"], df["B365L"])
    df["dog_odds"] = np.where(df["fav_wins"] == 1, df["B365L"], df["B365W"])
    df["pinn_fav"] = np.where(df["fav_wins"] == 1, df["PSW"], df["PSL"])
    df["pinn_dog"] = np.where(df["fav_wins"] == 1, df["PSL"], df["PSW"])

    pinn_imp_f = 1 / df["pinn_fav"]
    pinn_imp_d = 1 / df["pinn_dog"]
    pinn_total = pinn_imp_f + pinn_imp_d
    df["pinn_prob_fav"] = pinn_imp_f / pinn_total
    df["pinn_vig"] = pinn_total - 1

    b365_imp_f = 1 / df["fav_odds"]
    b365_imp_d = 1 / df["dog_odds"]
    b365_total = b365_imp_f + b365_imp_d
    df["b365_prob_fav"] = b365_imp_f / b365_total

    # OLD: b365 - pinn
    df["divergence"] = df["b365_prob_fav"] - df["pinn_prob_fav"]

    df["fav_rank"] = np.where(df["fav_wins"] == 1, df["WRank"], df["LRank"]).clip(1, 1000)
    df["dog_rank"] = np.where(df["fav_wins"] == 1, df["LRank"], df["WRank"]).clip(1, 1000)
    df["rank_diff"] = df["dog_rank"] - df["fav_rank"]
    df["log_rank_ratio"] = np.log(df["dog_rank"] / df["fav_rank"].replace(0, 1))

    df["surface_code"] = df["Surface"].map(SURFACE_MAP)
    df = df.dropna(subset=["surface_code"]).copy()
    df["surface_code"] = df["surface_code"].astype(int)

    df = df.sort_values("Date").reset_index(drop=True)
    player_hist = {}
    roll_avgs = []
    for _, row in df.iterrows():
        winner = str(row["Winner"])
        loser = str(row["Loser"])
        fav_player = winner if row["fav_wins"] == 1 else loser
        hist = player_hist.get(fav_player, [])
        # OLD: returns 0.0 for cold starts via max(len, 1) denominator
        roll_avg = round(sum(hist[-10:]) / max(len(hist[-10:]), 1), 3)
        roll_avgs.append(roll_avg)
        player_hist[winner] = player_hist.get(winner, []) + [1]
        player_hist[loser] = player_hist.get(loser, []) + [0]
    df["fav_roll_avg"] = roll_avgs

    df = df.dropna(subset=FEATURE_COLS + ["fav_odds", "dog_odds", "fav_wins"]).copy()
    return df


# ───────────────────────────────────────────────────────────────
# NEW pipeline — replicating scripts 01 + 02 inline
# ───────────────────────────────────────────────────────────────
def load_new(path):
    df = pd.read_csv(path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["year"] = df["Date"].dt.year
    df = df[(df["year"] >= 2015) & (df["year"] <= 2024)]

    df = df[df["Surface"].isin(["Hard", "Clay", "Grass"])]

    for col in ["B365W", "B365L", "PSW", "PSL"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["B365W", "B365L", "PSW", "PSL"])
    df = df[(df["B365W"] > 1.01) & (df["B365L"] > 1.01)]
    df = df[(df["PSW"] > 1.01) & (df["PSL"] > 1.01)]

    for col in ["WRank", "LRank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["WRank", "LRank"])

    if "Comment" in df.columns:
        df["Comment"] = df["Comment"].fillna("Completed").astype(str).str.strip()
        df = df[df["Comment"].str.lower().isin(["completed", ""])]

    dup_cols = [c for c in ["Date", "Tournament", "Winner", "Loser", "Round"] if c in df.columns]
    df = df.drop_duplicates(subset=dup_cols).copy()

    # NEW: drop tied odds
    df = df[df["B365W"] != df["B365L"]].copy()
    df["fav_is_winner"] = (df["B365W"] < df["B365L"]).astype(int)
    df["fav_wins"] = df["fav_is_winner"]
    df["fav_odds"] = np.where(df["fav_is_winner"] == 1, df["B365W"], df["B365L"])
    df["dog_odds"] = np.where(df["fav_is_winner"] == 1, df["B365L"], df["B365W"])
    df["pinn_fav"] = np.where(df["fav_is_winner"] == 1, df["PSW"], df["PSL"])
    df["pinn_dog"] = np.where(df["fav_is_winner"] == 1, df["PSL"], df["PSW"])

    pinn_imp_f = 1.0 / df["pinn_fav"]
    pinn_imp_d = 1.0 / df["pinn_dog"]
    pinn_total = pinn_imp_f + pinn_imp_d
    df["pinn_prob_fav"] = pinn_imp_f / pinn_total
    df["pinn_vig"] = pinn_total - 1.0

    b365_imp_f = 1.0 / df["fav_odds"]
    b365_imp_d = 1.0 / df["dog_odds"]
    b365_total = b365_imp_f + b365_imp_d
    df["b365_prob_fav"] = b365_imp_f / b365_total

    # NEW: pinn - b365 (flipped sign)
    df["divergence"] = df["pinn_prob_fav"] - df["b365_prob_fav"]

    df["fav_rank"] = np.where(df["fav_is_winner"] == 1, df["WRank"], df["LRank"]).clip(1, 1500)
    df["dog_rank"] = np.where(df["fav_is_winner"] == 1, df["LRank"], df["WRank"]).clip(1, 1500)
    df["rank_diff"] = df["dog_rank"] - df["fav_rank"]
    df["log_rank_ratio"] = np.log(df["dog_rank"] / df["fav_rank"])

    df["surface_code"] = df["Surface"].map(SURFACE_MAP).astype(int)

    df = df.sort_values("Date").reset_index(drop=True)
    player_hist = {}
    roll_avgs = []
    for _, row in df.iterrows():
        winner = str(row["Winner"])
        loser = str(row["Loser"])
        fav_player = winner if row["fav_is_winner"] == 1 else loser
        hist = player_hist.get(fav_player, [])
        # NEW: 0.5 for cold starts
        if len(hist) == 0:
            roll_avgs.append(0.5)
        else:
            recent = hist[-10:]
            roll_avgs.append(sum(recent) / len(recent))
        player_hist[winner] = player_hist.get(winner, []) + [1]
        player_hist[loser] = player_hist.get(loser, []) + [0]
    df["fav_roll_avg"] = roll_avgs

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_COLS + ["fav_odds", "dog_odds", "fav_wins"]).copy()
    return df


# ───────────────────────────────────────────────────────────────
# Walk-forward fit + simulate bets at 2% threshold, 1.50-3.70 odds
# ───────────────────────────────────────────────────────────────
def run_walkforward_and_bet(df, label, model_params, exclude_2020=False):
    all_preds = []
    for test_year in WALK_YEARS:
        if exclude_2020:
            train = df[(df["year"] < test_year) & (df["year"] != 2020)].copy()
        else:
            train = df[df["year"] < test_year].copy()
        test = df[df["year"] == test_year].copy()
        if len(train) < 500 or len(test) < 50:
            continue
        model = xgb.XGBClassifier(**model_params)
        model.fit(train[FEATURE_COLS].fillna(0), train["fav_wins"])
        test = test.copy()
        test["model_prob"] = model.predict_proba(test[FEATURE_COLS].fillna(0))[:, 1]
        test["edge"] = test["model_prob"] - test["b365_prob_fav"]
        test["test_year"] = test_year
        all_preds.append(test)
    preds = pd.concat(all_preds, ignore_index=True)

    # Simulate bets at 2% threshold, odds 1.50-3.70, both sides
    fav_bets = preds[
        (preds["edge"] >= 0.02) & (preds["fav_odds"] >= 1.50) & (preds["fav_odds"] <= 3.70)
    ].copy()
    dog_bets = preds[
        (preds["edge"] <= -0.02) & (preds["dog_odds"] >= 1.50) & (preds["dog_odds"] <= 3.70)
    ].copy()
    fav_bets["won"] = (fav_bets["fav_wins"] == 1).astype(int)
    fav_bets["profit"] = np.where(fav_bets["won"] == 1, fav_bets["fav_odds"] - 1, -1)
    dog_bets["won"] = (dog_bets["fav_wins"] == 0).astype(int)
    dog_bets["profit"] = np.where(dog_bets["won"] == 1, dog_bets["dog_odds"] - 1, -1)

    all_bets = pd.concat([fav_bets, dog_bets], ignore_index=True)
    n = len(all_bets)
    hit = all_bets["won"].mean() if n else np.nan
    roi = all_bets["profit"].mean() if n else np.nan
    _, p = stats.ttest_1samp(all_bets["profit"], 0) if n > 1 else (np.nan, np.nan)

    print(f"  {label:30s} rows={len(df):>6}  preds={len(preds):>6}  "
          f"bets={n:>5}  hit={hit:.4f}  roi={roi:+.4f}  p={p:.4f}")
    return preds, all_bets


# ───────────────────────────────────────────────────────────────
# MAIN — the controlled experiment
# ───────────────────────────────────────────────────────────────
print("\n" + "=" * 85)
print("CONTROLLED EXPERIMENT — WTA walk-forward, 2% threshold, odds 1.50-3.70")
print("=" * 85)
print()

# Baseline: pure old vs pure new
print("STEP 1 — Baselines (as-is)")
df_old = load_old(RAW_FILE)
df_new = load_new(RAW_FILE)

preds_old, bets_old = run_walkforward_and_bet(
    df_old, "OLD pipeline (baseline)", MODEL_PARAMS_OLD, exclude_2020=False
)
preds_new, bets_new = run_walkforward_and_bet(
    df_new, "NEW pipeline (baseline)", MODEL_PARAMS_NEW, exclude_2020=True
)

# Now build "hybrid" versions to isolate each difference
print("\nSTEP 2 — Start from OLD data, apply NEW changes one at a time")

# Hybrid 1: OLD data + exclude 2020 from training
_, _ = run_walkforward_and_bet(
    df_old, "OLD data + exclude 2020 train", MODEL_PARAMS_OLD, exclude_2020=True
)

# Hybrid 2: OLD data + NEW model params
_, _ = run_walkforward_and_bet(
    df_old, "OLD data + NEW model params", MODEL_PARAMS_NEW, exclude_2020=False
)

# Hybrid 3: OLD data + drop tied odds
df_old_no_ties = df_old[df_old["B365W"] != df_old["B365L"]].copy()
_, _ = run_walkforward_and_bet(
    df_old_no_ties, "OLD data + drop tied odds", MODEL_PARAMS_OLD, exclude_2020=False
)

# Hybrid 4: OLD data + drop retirements
df_old_completed = df_old.copy()
# reload raw to get Comment column, then filter OLD df to matches with Comment=Completed
raw_for_comment = pd.read_csv(RAW_FILE, low_memory=False)
raw_for_comment["Date"] = pd.to_datetime(raw_for_comment["Date"], errors="coerce")
raw_for_comment["Comment"] = raw_for_comment["Comment"].fillna("Completed").astype(str).str.strip()
completed_mask = raw_for_comment["Comment"].str.lower().isin(["completed", ""])
# Match on date + winner + loser
raw_completed_keys = set(
    raw_for_comment[completed_mask].apply(
        lambda r: (r["Date"], str(r["Winner"]), str(r["Loser"])), axis=1
    )
)
df_old_completed["_key"] = df_old_completed.apply(
    lambda r: (r["Date"], str(r["Winner"]), str(r["Loser"])), axis=1
)
df_old_completed = df_old_completed[df_old_completed["_key"].isin(raw_completed_keys)].copy()
df_old_completed = df_old_completed.drop(columns=["_key"])
_, _ = run_walkforward_and_bet(
    df_old_completed, "OLD data + completed only", MODEL_PARAMS_OLD, exclude_2020=False
)

# Hybrid 5: ALL new cleaning changes, OLD model params
df_old_all_cleaning = df_old_completed[df_old_completed["B365W"] != df_old_completed["B365L"]].copy()
_, _ = run_walkforward_and_bet(
    df_old_all_cleaning, "OLD + completed + no ties", MODEL_PARAMS_OLD, exclude_2020=False
)

_, _ = run_walkforward_and_bet(
    df_old_all_cleaning, "OLD + completed + no ties + excl2020", MODEL_PARAMS_OLD, exclude_2020=True
)

_, _ = run_walkforward_and_bet(
    df_old_all_cleaning, "OLD + completed + no ties + excl2020 + NEW params", MODEL_PARAMS_NEW, exclude_2020=True
)

print("\n" + "=" * 85)
print("If a row's ROI sign differs from the baseline, that change caused the reversal.")
print("=" * 85)
