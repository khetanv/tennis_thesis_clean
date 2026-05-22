

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
import xgboost as xgb

warnings.filterwarnings("ignore")

PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"
FIGURES_DIR   = "outputs/figures"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

WTA_FEAT = os.path.join(PROCESSED_DIR, "wta_features.csv")
ATP_FEAT = os.path.join(PROCESSED_DIR, "atp_bestof3_features.csv")

FEATURE_COLS = [
    "pinn_prob_fav", "b365_prob_fav", "divergence",
    "rank_diff", "log_rank_ratio", "surface_code",
    "pinn_vig", "fav_roll_avg",
]

WALKFWD_TEST_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
EXCLUDE_YEAR       = 2020
RANDOM_STATE       = 42

WTA_COLOR = "#1f77b4"
ATP_COLOR = "#d62728"


def build_classifiers():
    """Return a dict of named classifier factories (fresh instance each call)."""
    return {
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=500, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic", eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        ),
        "LinearSVM": lambda: CalibratedClassifierCV(
            estimator=LinearSVC(max_iter=2000, random_state=RANDOM_STATE),
            cv=3, method="sigmoid",
        ),
        "MLP": lambda: MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=200,
            random_state=RANDOM_STATE, early_stopping=True,
        ),
    }


def fit_predict(clf_factory, X_train, y_train, X_test, needs_scaling):
    """Fit a classifier and return test probabilities plus training time."""
    if needs_scaling:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)
    clf = clf_factory()
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0
    proba = clf.predict_proba(X_test)[:, 1]
    return proba, train_time


def walkforward_one_tour(df, tour_name):
    """Run walk-forward for all classifiers on one tour, return per-year metrics."""
    print(f"\n── {tour_name} walk-forward classifier comparison ──")
    classifiers = build_classifiers()
    scaling_needed = {"LogisticRegression", "LinearSVM", "MLP"}
    rows = []

    for test_year in WALKFWD_TEST_YEARS:
        train = df[(df["year"] < test_year) & (df["year"] != EXCLUDE_YEAR)]
        test  = df[df["year"] == test_year]
        if len(train) < 500 or len(test) < 50:
            continue

        X_train = train[FEATURE_COLS].values
        y_train = train["fav_wins"].values
        X_test  = test[FEATURE_COLS].values
        y_test  = test["fav_wins"].values

        print(f"  year {test_year}: train={len(train):>5}, test={len(test):>4}")
        for name, factory in classifiers.items():
            proba, tt = fit_predict(
                factory, X_train, y_train, X_test,
                needs_scaling=(name in scaling_needed),
            )
            preds = (proba >= 0.5).astype(int)
            rows.append({
                "tour": tour_name,
                "classifier": name,
                "year": test_year,
                "accuracy": accuracy_score(y_test, preds),
                "log_loss": log_loss(y_test, proba, labels=[0, 1]),
                "brier": brier_score_loss(y_test, proba),
                "roc_auc": roc_auc_score(y_test, proba),
                "train_time_sec": round(tt, 3),
                "n_train": len(train),
                "n_test": len(test),
            })
            print(f"    {name:20s} acc={rows[-1]['accuracy']:.4f}  "
                  f"logloss={rows[-1]['log_loss']:.4f}  "
                  f"brier={rows[-1]['brier']:.4f}  "
                  f"auc={rows[-1]['roc_auc']:.4f}  "
                  f"time={rows[-1]['train_time_sec']:.1f}s")

    return pd.DataFrame(rows)




print("Loading feature files...")
wta_df = pd.read_csv(WTA_FEAT, low_memory=False)
atp_df = pd.read_csv(ATP_FEAT, low_memory=False)
print(f"  WTA: {len(wta_df)} rows, ATP: {len(atp_df)} rows")





wta_results = walkforward_one_tour(wta_df, "WTA")
atp_results = walkforward_one_tour(atp_df, "ATP")
all_results = pd.concat([wta_results, atp_results], ignore_index=True)





summary = all_results.groupby(["tour", "classifier"]).agg(
    accuracy=("accuracy", "mean"),
    log_loss=("log_loss", "mean"),
    brier=("brier", "mean"),
    roc_auc=("roc_auc", "mean"),
    train_time_sec=("train_time_sec", "mean"),
).round(4).reset_index()

# Rank classifiers



summary["accuracy_rank"] = summary.groupby("tour")["accuracy"].rank(ascending=False).astype(int)
summary["log_loss_rank"] = summary.groupby("tour")["log_loss"].rank(ascending=True).astype(int)
summary["brier_rank"]    = summary.groupby("tour")["brier"].rank(ascending=True).astype(int)
summary["roc_auc_rank"]  = summary.groupby("tour")["roc_auc"].rank(ascending=False).astype(int)

all_results.to_csv(os.path.join(TABLES_DIR, "classifier_comparison_yearly.csv"), index=False)
summary.to_csv(os.path.join(TABLES_DIR, "classifier_comparison.csv"), index=False)


print("\nBuilding comparison figure...")# ─── Figure: side-by-side 
classifier_order = ["LogisticRegression", "RandomForest", "XGBoost", "LinearSVM", "MLP"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
metrics = [
    ("accuracy",  "Accuracy (↑ better)",        True),
    ("log_loss",  "Log loss (↓ better)",        False),
    ("brier",     "Brier score (↓ better)",     False),
    ("roc_auc",   "ROC-AUC (↑ better)",         True),
]

for ax, (metric, title, higher_better) in zip(axes.flat, metrics):
    x = np.arange(len(classifier_order))
    width = 0.35
    for i, (tour_name, color) in enumerate([("WTA", WTA_COLOR), ("ATP", ATP_COLOR)]):
        sub = summary[summary["tour"] == tour_name].set_index("classifier").reindex(classifier_order)
        ax.bar(x + (i - 0.5) * width, sub[metric].values, width,
               label=tour_name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(classifier_order, rotation=20, ha="right")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)

plt.suptitle("Classifier comparison on walk-forward splits (2018–2024, excl. 2020)",
             fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "classifier_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()





# ───final summary ────
print("\n" + "=" * 80)
print("CLASSIFIER COMPARISON — MEAN METRICS ACROSS WALK-FORWARD YEARS")
print("=" * 80)
for tour in ["WTA", "ATP"]:
    print(f"\n{tour}:")
    sub = summary[summary["tour"] == tour].sort_values("log_loss")
    print(sub[["classifier", "accuracy", "log_loss", "brier", "roc_auc",
               "train_time_sec"]].to_string(index=False))

print(f"\nTables  → {TABLES_DIR}/classifier_comparison.csv")
print(f"          {TABLES_DIR}/classifier_comparison_yearly.csv")
print(f"Figure  → {FIGURES_DIR}/classifier_comparison.png")
