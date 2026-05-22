import os
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================
ROOT = os.path.expanduser("~/Desktop/tennis_thesis_clean")
DATA_FILE = os.path.join(ROOT, "data/raw/wta_odds_2015_2024.csv")
OUT_DIR = os.path.join(ROOT, "outputs/unified_compare")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# CONFIG
# ============================================================
MIN_ODDS = 1.50
MAX_ODDS = 3.70
THRESHOLDS = [0.02, 0.05]

STATIC_TRAIN_YEARS = list(range(2015, 2021))
STATIC_TEST_YEARS  = list(range(2021, 2025))

# Skip 2020 in walk-forward testing to match your project logic
WALK_TEST_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]

SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2}
SURFACE_NAMES = {0: "Hard", 1: "Clay", 2: "Grass"}

FEATURE_COLS = [
    "pinn_prob_fav",
    "b365_prob_fav",
    "divergence",
    "rank_diff",
    "log_rank_ratio",
    "surface_code",
    "pinn_vig",
    "fav_roll_avg",
]

MODEL_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0
)

# ============================================================
# HELPERS
# ============================================================
def sig_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.10:
        return "*"
    return ""

def one_sample_pvalue(x):
    if len(x) < 2:
        return np.nan
    _, p = stats.ttest_1samp(x, 0)
    return float(p)

def safe_sharpe(x):
    x = pd.Series(x).dropna()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))

# ============================================================
# DATA LOADING + ENGINEERING
# ONE unified feature pipeline for BOTH methods
# ============================================================
def load_and_engineer(path):
    df = pd.read_csv(path, low_memory=False)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["year"] = df["Date"].dt.year

    # Require key fields for the unified Bet365-vs-Pinnacle setup
    df = df.dropna(subset=["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"])

    # Keep only valid odds
    df = df[
        (pd.to_numeric(df["PSW"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["PSL"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["B365W"], errors="coerce") > 1.01) &
        (pd.to_numeric(df["B365L"], errors="coerce") > 1.01)
    ].copy()

    # Numeric conversion
    for col in ["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["PSW", "PSL", "B365W", "B365L", "WRank", "LRank"]).copy()

    # --------------------------------------------------------
    # Define favourite using Bet365 prices
    # Since B365W/B365L are odds of actual Winner/Loser:
    # if winner had lower odds, favourite won = 1, else 0
    # --------------------------------------------------------
    df["fav_wins"] = (df["B365W"] < df["B365L"]).astype(int)

    # Favourite / underdog odds from Bet365
    df["fav_odds"] = np.where(df["fav_wins"] == 1, df["B365W"], df["B365L"])
    df["dog_odds"] = np.where(df["fav_wins"] == 1, df["B365L"], df["B365W"])

    # Favourite / underdog odds from Pinnacle
    df["pinn_fav"] = np.where(df["fav_wins"] == 1, df["PSW"], df["PSL"])
    df["pinn_dog"] = np.where(df["fav_wins"] == 1, df["PSL"], df["PSW"])

    # --------------------------------------------------------
    # Vig-removed Pinnacle favourite probability
    # --------------------------------------------------------
    pinn_imp_f = 1 / df["pinn_fav"]
    pinn_imp_d = 1 / df["pinn_dog"]
    pinn_total = pinn_imp_f + pinn_imp_d

    df["pinn_prob_fav"] = pinn_imp_f / pinn_total
    df["pinn_vig"] = pinn_total - 1

    # --------------------------------------------------------
    # Vig-removed Bet365 favourite probability
    # --------------------------------------------------------
    b365_imp_f = 1 / df["fav_odds"]
    b365_imp_d = 1 / df["dog_odds"]
    b365_total = b365_imp_f + b365_imp_d

    df["b365_prob_fav"] = b365_imp_f / b365_total

    # Core disagreement signal
    df["divergence"] = df["b365_prob_fav"] - df["pinn_prob_fav"]

    # --------------------------------------------------------
    # Rank features
    # --------------------------------------------------------
    df["fav_rank"] = np.where(df["fav_wins"] == 1, df["WRank"], df["LRank"]).clip(1, 1000)
    df["dog_rank"] = np.where(df["fav_wins"] == 1, df["LRank"], df["WRank"]).clip(1, 1000)

    df["rank_diff"] = df["dog_rank"] - df["fav_rank"]
    df["log_rank_ratio"] = np.log(df["dog_rank"] / df["fav_rank"].replace(0, 1))

    # --------------------------------------------------------
    # Surface
    # --------------------------------------------------------
    df["surface_code"] = df["Surface"].map(SURFACE_MAP)
    df = df.dropna(subset=["surface_code"]).copy()
    df["surface_code"] = df["surface_code"].astype(int)

    # --------------------------------------------------------
    # Rolling favourite win rate over last 10 matches
    # same logic for BOTH methods
    # --------------------------------------------------------
    df = df.sort_values("Date").reset_index(drop=True)

    player_hist = {}
    roll_avgs = []

    for _, row in df.iterrows():
        winner = str(row["Winner"])
        loser = str(row["Loser"])

        fav_player = winner if row["fav_wins"] == 1 else loser
        hist = player_hist.get(fav_player, [])

        # Same as your walk-forward logic:
        # if no prior history -> 0.0
        roll_avg = round(sum(hist[-10:]) / max(len(hist[-10:]), 1), 3)
        roll_avgs.append(roll_avg)

        player_hist[winner] = player_hist.get(winner, []) + [1]
        player_hist[loser] = player_hist.get(loser, []) + [0]

    df["fav_roll_avg"] = roll_avgs

    # Final cleanup
    df = df.dropna(subset=FEATURE_COLS + ["fav_odds", "dog_odds", "fav_wins"]).copy()

    return df

# ============================================================
# MODEL RUNNERS
# ============================================================
def run_static_backtest(df):
    train = df[df["year"].isin(STATIC_TRAIN_YEARS)].copy()
    test  = df[df["year"].isin(STATIC_TEST_YEARS)].copy()

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Static split produced empty train or test set.")

    model = xgb.XGBClassifier(**MODEL_PARAMS)
    model.fit(train[FEATURE_COLS].fillna(0), train["fav_wins"])

    test = test.copy()
    test["model_prob"] = model.predict_proba(test[FEATURE_COLS].fillna(0))[:, 1]
    test["edge"] = test["model_prob"] - test["b365_prob_fav"]
    test["test_year"] = test["year"]
    test["method"] = "Static"

    return test


def run_walkforward_backtest(df):
    preds = []

    for test_year in WALK_TEST_YEARS:
        train = df[df["year"] < test_year].copy()
        test = df[df["year"] == test_year].copy()

        if len(train) < 500 or len(test) < 50:
            print(f"Skipping walk-forward year {test_year} due to insufficient data")
            continue

        model = xgb.XGBClassifier(**MODEL_PARAMS)
        model.fit(train[FEATURE_COLS].fillna(0), train["fav_wins"])

        test = test.copy()
        test["model_prob"] = model.predict_proba(test[FEATURE_COLS].fillna(0))[:, 1]
        test["edge"] = test["model_prob"] - test["b365_prob_fav"]
        test["test_year"] = test_year
        test["method"] = "Walk-forward"
        preds.append(test)

    if not preds:
        raise ValueError("No walk-forward predictions generated.")

    return pd.concat(preds, ignore_index=True)

# ============================================================
# BET SIMULATION
# ============================================================
def simulate_bets(pred_df, threshold):
    rows = []

    for _, row in pred_df.iterrows():
        edge_fav = row["edge"]
        edge_und = -row["edge"]

        bet_side = None
        odds_used = None
        won = None
        used_edge = None

        # Bet favourite
        if edge_fav >= threshold and MIN_ODDS <= row["fav_odds"] <= MAX_ODDS:
            bet_side = "fav"
            odds_used = row["fav_odds"]
            won = (row["fav_wins"] == 1)
            used_edge = edge_fav

        # Bet underdog
        elif edge_und >= threshold and MIN_ODDS <= row["dog_odds"] <= MAX_ODDS:
            bet_side = "und"
            odds_used = row["dog_odds"]
            won = (row["fav_wins"] == 0)
            used_edge = edge_und

        else:
            continue

        rows.append({
            "method": row["method"],
            "year": int(row["test_year"]),
            "surface_code": int(row["surface_code"]),
            "surface_name": SURFACE_NAMES[int(row["surface_code"])],
            "bet_side": bet_side,
            "odds": float(odds_used),
            "edge_used": float(used_edge),
            "won": int(won),
            "profit": (odds_used - 1) if won else -1
        })

    return pd.DataFrame(rows)

# ============================================================
# SUMMARY TABLES
# ============================================================
def summarize_segment(bets_df, method_name, threshold, segment_name, segment_filter=None):
    if segment_filter is not None:
        sub = bets_df[segment_filter].copy()
    else:
        sub = bets_df.copy()

    if len(sub) == 0:
        return {
            "method": method_name,
            "threshold": threshold,
            "segment": segment_name,
            "bets": 0,
            "hit_rate": np.nan,
            "roi": np.nan,
            "p_value": np.nan,
            "sharpe": np.nan
        }

    return {
        "method": method_name,
        "threshold": threshold,
        "segment": segment_name,
        "bets": int(len(sub)),
        "hit_rate": float(sub["won"].mean()),
        "roi": float(sub["profit"].mean()),
        "p_value": float(one_sample_pvalue(sub["profit"])),
        "sharpe": float(safe_sharpe(sub["profit"]))
    }


def build_summary_rows(method_name, bets_df, threshold):
    rows = []

    rows.append(summarize_segment(bets_df, method_name, threshold, "Overall"))
    rows.append(summarize_segment(
        bets_df, method_name, threshold, "Hard",
        bets_df["surface_code"] == 0
    ))
    rows.append(summarize_segment(
        bets_df, method_name, threshold, "Clay",
        bets_df["surface_code"] == 1
    ))
    rows.append(summarize_segment(
        bets_df, method_name, threshold, "Grass",
        bets_df["surface_code"] == 2
    ))
    rows.append(summarize_segment(
        bets_df, method_name, threshold, "Grass excl 2022",
        (bets_df["surface_code"] == 2) & (bets_df["year"] != 2022)
    ))

    return rows


def print_summary_table(rows):
    print("\n" + "=" * 105)
    print(f"{'Method':15s} {'Segment':18s} {'Thr':>5} {'Bets':>6} {'Hit%':>7} {'ROI':>9} {'p-value':>10} {'Sig':>4} {'Sharpe':>8}")
    print("-" * 105)

    for r in rows:
        hit_txt = "" if pd.isna(r["hit_rate"]) else f"{r['hit_rate']*100:6.1f}%"
        roi_txt = "" if pd.isna(r["roi"]) else f"{r['roi']*100:+8.2f}%"
        p_txt = "" if pd.isna(r["p_value"]) else f"{r['p_value']:.4f}"
        sharpe_txt = "" if pd.isna(r["sharpe"]) else f"{r['sharpe']:.3f}"

        print(
            f"{r['method']:15s} "
            f"{r['segment']:18s} "
            f"{int(r['threshold']*100):>4d}% "
            f"{r['bets']:6d} "
            f"{hit_txt:>7s} "
            f"{roi_txt:>9s} "
            f"{p_txt:>10s} "
            f"{sig_stars(r['p_value']):>4s} "
            f"{sharpe_txt:>8s}"
        )

# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading and engineering unified dataset...")
    df = load_and_engineer(DATA_FILE)
    print(f"Rows after engineering: {len(df):,}")

    print("\nRunning STATIC backtest...")
    static_pred = run_static_backtest(df)

    print("Running WALK-FORWARD backtest...")
    walk_pred = run_walkforward_backtest(df)

    all_rows = []
    all_bets = []

    for thr in THRESHOLDS:
        static_bets = simulate_bets(static_pred, thr)
        walk_bets = simulate_bets(walk_pred, thr)

        static_bets["threshold"] = thr
        walk_bets["threshold"] = thr

        all_bets.append(static_bets)
        all_bets.append(walk_bets)

        all_rows.extend(build_summary_rows("Static", static_bets, thr))
        all_rows.extend(build_summary_rows("Walk-forward", walk_bets, thr))

    print_summary_table(all_rows)

    summary_df = pd.DataFrame(all_rows)
    bets_df = pd.concat(all_bets, ignore_index=True)

    summary_path = os.path.join(OUT_DIR, "summary_2pct_5pct.csv")
    bets_path = os.path.join(OUT_DIR, "all_bets_2pct_5pct.csv")

    summary_df.to_csv(summary_path, index=False)
    bets_df.to_csv(bets_path, index=False)

    print(f"\nSaved summary table to: {summary_path}")
    print(f"Saved bet-level data to: {bets_path}")

if __name__ == "__main__":
    main()
