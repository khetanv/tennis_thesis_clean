

import os
import numpy as np
import pandas as pd
import xgboost as xgb

PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

WTA_FEAT  = os.path.join(PROCESSED_DIR, "wta_features.csv")
ATP_FEAT  = os.path.join(PROCESSED_DIR, "atp_bestof3_features.csv")
WTA_PRED  = os.path.join(TABLES_DIR, "wta_predictions.csv")
ATP_PRED  = os.path.join(TABLES_DIR, "atp_predictions.csv")
RUN_AUDIT = os.path.join(TABLES_DIR, "model_run_audit.csv")

FEATURE_COLS = [
    "pinn_prob_fav", "b365_prob_fav", "divergence",
    "rank_diff", "log_rank_ratio", "surface_code",
    "pinn_vig", "fav_roll_avg",
]

# Locked hyperparameters 
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

STATIC_TRAIN_YEARS = [2015, 2016, 2017, 2018, 2019]
STATIC_TEST_YEARS  = [2021, 2022, 2023, 2024]
WALKFWD_TEST_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
EXCLUDE_YEAR       = 2020


def fit_and_predict(train_df, test_df):
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["fav_wins"].values
    X_test  = test_df[FEATURE_COLS].values

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train)

    out = test_df.copy()
    out["model_prob"] = model.predict_proba(X_test)[:, 1]
    out["edge"]       = out["model_prob"] - out["b365_prob_fav"]
    return out


def run_static(df, tour_name, audit_rows):
    print(f"\n  [static] {tour_name}")
    train = df[df["year"].isin(STATIC_TRAIN_YEARS)].copy()
    test  = df[df["year"].isin(STATIC_TEST_YEARS)].copy()
    print(f"    train: {len(train):>6} rows ({STATIC_TRAIN_YEARS[0]}-{STATIC_TRAIN_YEARS[-1]})")
    print(f"    test:  {len(test):>6} rows ({STATIC_TEST_YEARS[0]}-{STATIC_TEST_YEARS[-1]})")

    pred = fit_and_predict(train, test)
    pred["test_year"]  = pred["year"]
    pred["split_type"] = "static"

    acc = ((pred["model_prob"] >= 0.5).astype(int) == pred["fav_wins"]).mean()
    audit_rows.append({
        "tour": tour_name, "split_type": "static", "test_year": "2021-2024",
        "train_rows": len(train), "test_rows": len(test),
        "mean_model_prob": round(pred["model_prob"].mean(), 4),
        "mean_edge": round(pred["edge"].mean(), 4),
        "accuracy": round(acc, 4),
    })
    return pred


def run_walkforward(df, tour_name, audit_rows):
    print(f"\n  [walk-forward] {tour_name}")
    all_preds = []
    for test_year in WALKFWD_TEST_YEARS:
        train = df[(df["year"] < test_year) & (df["year"] != EXCLUDE_YEAR)].copy()
        test  = df[df["year"] == test_year].copy()
        if len(train) < 500 or len(test) < 50:
            print(f"    {test_year}: skipped (train={len(train)}, test={len(test)})")
            continue

        pred = fit_and_predict(train, test)
        pred["test_year"]  = test_year
        pred["split_type"] = "walkforward"
        all_preds.append(pred)

        acc = ((pred["model_prob"] >= 0.5).astype(int) == pred["fav_wins"]).mean()
        print(f"    {test_year}: train={len(train):>5}  test={len(test):>4}  "
              f"mean_edge={pred['edge'].mean():+.4f}  acc={acc:.4f}")
        audit_rows.append({
            "tour": tour_name, "split_type": "walkforward", "test_year": test_year,
            "train_rows": len(train), "test_rows": len(test),
            "mean_model_prob": round(pred["model_prob"].mean(), 4),
            "mean_edge": round(pred["edge"].mean(), 4),
            "accuracy": round(acc, 4),
        })

    return pd.concat(all_preds, ignore_index=True)


def run_tour(feat_path, tour_name, audit_rows):
    print(f"\n── {tour_name} ──")
    df = pd.read_csv(feat_path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])

    # Favourite/underdog names 
    df["fav_name"] = np.where(df["fav_wins"] == 1, df["Winner"], df["Loser"])
    df["dog_name"] = np.where(df["fav_wins"] == 1, df["Loser"],  df["Winner"])
    df["tour"]     = tour_name

    static_preds  = run_static(df, tour_name, audit_rows)
    walkfwd_preds = run_walkforward(df, tour_name, audit_rows)

    combined = pd.concat([static_preds, walkfwd_preds], ignore_index=True)
    combined = combined.sort_values(["split_type", "Date", "Tournament"]).reset_index(drop=True)

    keep_cols = [
        "tour", "Date", "year", "Tournament", "Round",
        "Surface", "surface_code",
        "Winner", "Loser", "fav_name", "dog_name",
        "fav_odds", "dog_odds",
        "pinn_prob_fav", "b365_prob_fav", "divergence",
        "rank_diff", "log_rank_ratio", "pinn_vig", "fav_roll_avg",
        "model_prob", "edge", "fav_wins",
        "test_year", "split_type",
    ]
    keep_cols = [c for c in keep_cols if c in combined.columns]
    return combined[keep_cols]


# Run both tours
audit_rows = []
wta_preds = run_tour(WTA_FEAT, "WTA", audit_rows)
atp_preds = run_tour(ATP_FEAT, "ATP", audit_rows)

# Save predictions and run audit
wta_preds.to_csv(WTA_PRED, index=False)
atp_preds.to_csv(ATP_PRED, index=False)
pd.DataFrame(audit_rows).to_csv(RUN_AUDIT, index=False)

# Summary
print("\n" + "=" * 60)
print("MODEL RUN COMPLETE")
print("=" * 60)
print(f"WTA predictions:  {len(wta_preds):>6} rows  →  {WTA_PRED}")
print(f"ATP predictions:  {len(atp_preds):>6} rows  →  {ATP_PRED}")
print(f"Run audit:                       →  {RUN_AUDIT}")

# Per-split summary
for tour_name, preds in [("WTA", wta_preds), ("ATP", atp_preds)]:
    print(f"\n{tour_name} prediction summary:")
    for split_name, g in preds.groupby("split_type"):
        acc = ((g["model_prob"] >= 0.5).astype(int) == g["fav_wins"]).mean()
        print(
            f"  {split_name:12s}  "
            f"n={len(g):>6}  "
            f"mean_model_prob={g['model_prob'].mean():.4f}  "
            f"mean_edge={g['edge'].mean():+.4f}  "
            f"accuracy={acc:.4f}"
        )
