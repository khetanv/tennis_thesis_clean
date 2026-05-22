

import os
import numpy as np
import pandas as pd

PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"

WTA_IN  = os.path.join(PROCESSED_DIR, "wta_cleaned.csv")
ATP_IN  = os.path.join(PROCESSED_DIR, "atp_bestof3_cleaned.csv")
WTA_OUT = os.path.join(PROCESSED_DIR, "wta_features.csv")
ATP_OUT = os.path.join(PROCESSED_DIR, "atp_bestof3_features.csv")
AUDIT_OUT = os.path.join(TABLES_DIR, "feature_audit.csv")

os.makedirs(TABLES_DIR, exist_ok=True)

SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2}

FEATURE_COLS = [
    "pinn_prob_fav", "b365_prob_fav", "divergence",
    "rank_diff", "log_rank_ratio", "surface_code",
    "pinn_vig", "fav_roll_avg",
]




def build_features(path, tour_name):
    print(f"\n── Building features: {tour_name} ──")
    df = pd.read_csv(path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    audit = {"1_cleaned_loaded": len(df)}
    print(f"  cleaned loaded:           {len(df):>6}")

    # Drop ties 
    df = df[df["B365W"] != df["B365L"]].copy()
    audit["2_after_drop_tied_odds"] = len(df)
    print(f"  after dropping tied odds: {len(df):>6}")

    # Favourite fix
    df["fav_is_winner"] = (df["B365W"] < df["B365L"]).astype(int)
    df["fav_wins"]      = df["fav_is_winner"]
    df["fav_odds"]      = np.where(df["fav_is_winner"] == 1, df["B365W"], df["B365L"])
    df["dog_odds"]      = np.where(df["fav_is_winner"] == 1, df["B365L"], df["B365W"])
    df["pinn_fav"]      = np.where(df["fav_is_winner"] == 1, df["PSW"],   df["PSL"])
    df["pinn_dog"]      = np.where(df["fav_is_winner"] == 1, df["PSL"],   df["PSW"])




    # Vig-removed Pinnacle 
    pinn_imp_f = 1.0 / df["pinn_fav"]
    pinn_imp_d = 1.0 / df["pinn_dog"]
    pinn_total = pinn_imp_f + pinn_imp_d
    df["pinn_prob_fav"] = pinn_imp_f / pinn_total
    df["pinn_vig"]      = pinn_total - 1.0





    # Vig-removed Bet365 
    b365_imp_f = 1.0 / df["fav_odds"]
    b365_imp_d = 1.0 / df["dog_odds"]
    b365_total = b365_imp_f + b365_imp_d
    df["b365_prob_fav"] = b365_imp_f / b365_total





    # Divergence
    df["divergence"] = df["pinn_prob_fav"] - df["b365_prob_fav"]






    # Favourite vs underdog ranks
    df["fav_rank"] = np.where(df["fav_is_winner"] == 1, df["WRank"], df["LRank"]).clip(1, 1500)
    df["dog_rank"] = np.where(df["fav_is_winner"] == 1, df["LRank"], df["WRank"]).clip(1, 1500)
    df["rank_diff"]      = df["dog_rank"] - df["fav_rank"]
    df["log_rank_ratio"] = np.log(df["dog_rank"] / df["fav_rank"])






    # Surface encoding
    df["surface_code"] = df["Surface"].map(SURFACE_MAP).astype(int)




    # Rolling winrate over last 10 matches, all surfaces
    #  Cold start = 0.5.
    player_hist = {}
    roll_avgs = []
    cold_starts = 0
    for _, row in df.iterrows():
        winner, loser = str(row["Winner"]), str(row["Loser"])
        fav_name = winner if row["fav_is_winner"] == 1 else loser
        history  = player_hist.get(fav_name, [])
        if len(history) == 0:
            roll_avgs.append(0.5)
            cold_starts += 1
        else:
            recent = history[-10:]
            roll_avgs.append(sum(recent) / len(recent))
        player_hist[winner] = player_hist.get(winner, []) + [1]
        player_hist[loser]  = player_hist.get(loser,  []) + [0]
    df["fav_roll_avg"] = roll_avgs
    print(f"  cold-start rows (no history): {cold_starts}")

  
    keep_cols = [
        "Date", "year", "Tournament", "Round", "Winner", "Loser",
        "Surface", "surface_code",
        "pinn_prob_fav", "b365_prob_fav", "divergence",
        "rank_diff", "log_rank_ratio", "pinn_vig", "fav_roll_avg",
        "fav_odds", "dog_odds", "fav_wins",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    out = df[keep_cols].copy()

   
    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=FEATURE_COLS + ["fav_odds", "dog_odds", "fav_wins"]).copy()
    audit["3_after_drop_nonfinite"] = len(out)
  

    audit["4_final"] = len(out)
    print(f"  FINAL:                    {len(out):>6}")
    print(f"  fav_wins rate: {out['fav_wins'].mean():.4f}")

    return out, audit





# Run both tours
wta_feat, wta_audit = build_features(WTA_IN, "WTA")
atp_feat, atp_audit = build_features(ATP_IN, "ATP")





# Save feature files
wta_feat.to_csv(WTA_OUT, index=False)
atp_feat.to_csv(ATP_OUT, index=False)




# Save feature audit table
audit_df = pd.DataFrame({
    "step":     list(wta_audit.keys()),
    "wta_rows": list(wta_audit.values()),
    "atp_rows": list(atp_audit.values()),
})
audit_df["wta_retained_pct"] = (audit_df["wta_rows"] / audit_df.loc[0, "wta_rows"] * 100).round(2)
audit_df["atp_retained_pct"] = (audit_df["atp_rows"] / audit_df.loc[0, "atp_rows"] * 100).round(2)
audit_df.to_csv(AUDIT_OUT, index=False)




# Summary
print("\n" + "=" * 60)
print("FEATURE BUILD COMPLETE")
print("=" * 60)
print(f"WTA features:  {len(wta_feat):>6} rows  →  {WTA_OUT}")
print(f"ATP features:  {len(atp_feat):>6} rows  →  {ATP_OUT}")
print(f"Audit table:                      →  {AUDIT_OUT}")




print(f"\nWTA divergence summary:")
print(wta_feat["divergence"].describe().round(4).to_string())
print(f"\nATP divergence summary:")
print(atp_feat["divergence"].describe().round(4).to_string())

print(f"\nWTA fav_wins by surface:")
print(wta_feat.groupby("Surface")["fav_wins"].agg(["count", "mean"]).round(4).to_string())
print(f"\nATP fav_wins by surface:")
print(atp_feat.groupby("Surface")["fav_wins"].agg(["count", "mean"]).round(4).to_string())
