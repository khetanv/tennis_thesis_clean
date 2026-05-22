



import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"
os.makedirs(TABLES_DIR, exist_ok=True)



WTA_FEAT = os.path.join(PROCESSED_DIR, "wta_features.csv")

ATP_FEAT = os.path.join(PROCESSED_DIR, "atp_bestof3_features.csv")

OUT_CSV  = os.path.join(TABLES_DIR, "logreg_verification.csv")


FEATURE_COLS = [
    "pinn_prob_fav", "b365_prob_fav", "divergence",
    "rank_diff", "log_rank_ratio", "surface_code",
    "pinn_vig", "fav_roll_avg",
]

WALKFWD_TEST_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
EXCLUDE_YEAR = 2020
PRIMARY_THRESHOLDS = [0.02, 0.05]
MIN_ODDS = 1.01
MAX_ODDS = 5.00


def run_walkforward(df, tour_name):
    """Run walk-forward logistic regression and return concatenated predictions."""
    print(f"\n  {tour_name} walk-forward with Logistic Regression...")
    all_preds = []
    for test_year in WALKFWD_TEST_YEARS:
        train = df[(df["year"] < test_year) & (df["year"] != EXCLUDE_YEAR)]
        test  = df[df["year"] == test_year]
        if len(train) < 500 or len(test) < 50:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[FEATURE_COLS].values)
        X_test  = scaler.transform(test[FEATURE_COLS].values)
        y_train = train["fav_wins"].values

        model = LogisticRegression(max_iter=500, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        out = test.copy()
        out["model_prob"] = model.predict_proba(X_test)[:, 1]
        out["edge"] = out["model_prob"] - out["b365_prob_fav"]
        out["test_year"] = test_year
        all_preds.append(out)
        print(f"    {test_year}: train={len(train):>5}, test={len(test):>4}, "
              f"mean_edge={out['edge'].mean():+.4f}")

    return pd.concat(all_preds, ignore_index=True)


def simulate(preds, threshold):
    """Favourite-side flat-stake simulation at given edge threshold."""
    df = preds[(preds["edge"] >= threshold) &
               (preds["fav_odds"] >= MIN_ODDS) &
               (preds["fav_odds"] <= MAX_ODDS)].copy()
    if len(df) < 10:
        return None
    df["won"] = (df["fav_wins"] == 1).astype(int)
    df["profit"] = np.where(df["won"] == 1, df["fav_odds"] - 1.0, -1.0)
    profit = df["profit"].values
    mean_p = profit.mean()
    std_p = profit.std(ddof=1)
    t_stat, p_val = stats.ttest_1samp(profit, 0) if std_p > 0 else (np.nan, np.nan)
    return {
        "bets": len(df),
        "hit_rate": round(df["won"].mean(), 4),
        "roi": round(mean_p, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }


# ─── Run both tours ──────────────────────────────────────────────
print("Loading features...")
wta = pd.read_csv(WTA_FEAT, low_memory=False)
atp = pd.read_csv(ATP_FEAT, low_memory=False)

wta_preds = run_walkforward(wta, "WTA")
atp_preds = run_walkforward(atp, "ATP")

# ─── Compute headline



print("\n" + "=" * 80)
print("LOGISTIC REGRESSION VERIFICATION — HEADLINE WALK-FORWARD RESULTS")
print("=" * 80)

rows = []
for tour_name, preds in [("WTA", wta_preds), ("ATP", atp_preds)]:
    for thr in PRIMARY_THRESHOLDS:
        m = simulate(preds, thr)
        if m is None:
            continue
        rows.append({
            "classifier": "LogisticRegression",
            "tour": tour_name,
            "edge_threshold": thr,
            **m,
        })

verify_df = pd.DataFrame(rows)
verify_df.to_csv(OUT_CSV, index=False)

# vs XGBoost headline



xgb_headline = pd.read_csv(os.path.join(TABLES_DIR, "headline_results.csv"))
xgb_headline = xgb_headline[["tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]]
xgb_headline["classifier"] = "XGBoost"

combined = pd.concat([
    xgb_headline[["classifier", "tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]],
    verify_df[["classifier", "tour", "edge_threshold", "bets", "hit_rate", "roi", "p_value"]],
], ignore_index=True)

print("\nSide-by-side: XGBoost vs Logistic Regression")
print(combined.sort_values(["tour", "edge_threshold", "classifier"]).to_string(index=False))






# Pattern check
print("\n" + "=" * 80)

print("ROBUSTNESS CHECK")
print("=" * 80)
for thr in PRIMARY_THRESHOLDS:
    xgb_wta = xgb_headline[(xgb_headline["tour"] == "WTA") &
                            (xgb_headline["edge_threshold"] == thr)]["roi"].values[0]
    xgb_atp = xgb_headline[(xgb_headline["tour"] == "ATP") &
                            (xgb_headline["edge_threshold"] == thr)]["roi"].values[0]
    lr_wta = verify_df[(verify_df["tour"] == "WTA") &
                       (verify_df["edge_threshold"] == thr)]["roi"].values[0]
    lr_atp = verify_df[(verify_df["tour"] == "ATP") &
                       (verify_df["edge_threshold"] == thr)]["roi"].values[0]
    print(f"\n  Threshold {thr}:")
    print(f"    XGBoost:  WTA={xgb_wta:+.4f}  ATP={xgb_atp:+.4f}  "
          f"(WTA - ATP = {xgb_wta - xgb_atp:+.4f})")
    print(f"    LogReg:   WTA={lr_wta:+.4f}  ATP={lr_atp:+.4f}  "
          f"(WTA - ATP = {lr_wta - lr_atp:+.4f})")
    same_sign_wta = (xgb_wta < 0) == (lr_wta < 0)
    same_sign_atp = (xgb_atp < 0) == (lr_atp < 0)
    wta_less_neg  = abs(lr_wta) < abs(lr_atp)
    print(f"    WTA same sign?       {same_sign_wta}")
    print(f"    ATP same sign?       {same_sign_atp}")
    print(f"    WTA loses less?      {wta_less_neg}")


