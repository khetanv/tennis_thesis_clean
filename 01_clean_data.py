

import os
import pandas as pd

RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"
TABLES_DIR    = "outputs/tables"

WTA_RAW = os.path.join(RAW_DIR, "wta_odds_2015_2024.csv")
ATP_RAW = os.path.join(RAW_DIR, "atp_odds_2015_2024.csv")
WTA_OUT = os.path.join(PROCESSED_DIR, "wta_cleaned.csv")
ATP_OUT = os.path.join(PROCESSED_DIR, "atp_bestof3_cleaned.csv")
AUDIT_OUT = os.path.join(TABLES_DIR, "cleaning_audit.csv")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)


def clean_one_tour(path, tour_name, restrict_bestof3):
    print(f"\n── Cleaning {tour_name} ──")
    df = pd.read_csv(path, low_memory=False)
    audit = {}

    audit["1_raw_loaded"] = len(df)
    print(f"  raw loaded:                    {len(df):>6}")

    

    # Parse dates 
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["year"] = df["Date"].dt.year
    df = df[(df["year"] >= 2015) & (df["year"] <= 2024)]   # No 2020 checked
    audit["2_after_date_valid"] = len(df)
    print(f"  after date 2015-2024:          {len(df):>6}")





    
    df = df[df["Surface"].isin(["Hard", "Clay", "Grass"])]# Surface restricted to the three main court types
    audit["3_after_surface_valid"] = len(df)
    print(f"  after surface filter:          {len(df):>6}")


    # Bet365 odds present and not impossible
    for col in ["B365W", "B365L"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["B365W", "B365L"])
    df = df[(df["B365W"] > 1.01) & (df["B365L"] > 1.01)]
    audit["4_after_b365_valid"] = len(df)
    print(f"  after Bet365 valid:            {len(df):>6}")

    # Pinnacle odds present and not impossible
    for col in ["PSW", "PSL"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["PSW", "PSL"])
    df = df[(df["PSW"] > 1.01) & (df["PSL"] > 1.01)]
    audit["5_after_pinnacle_valid"] = len(df)
    print(f"  after Pinnacle valid:          {len(df):>6}")

    # Both ranks present and numeric
    for col in ["WRank", "LRank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["WRank", "LRank"])
    audit["6_after_ranks_valid"] = len(df)
    print(f"  after ranks valid:             {len(df):>6}")

    # Drop retirements 
    if "Comment" in df.columns:
        print("\n  Comment values found:")
        print(df["Comment"].fillna("MISSING").value_counts(dropna=False).head(10).to_string())
        df["Comment"] = df["Comment"].fillna("Completed").astype(str).str.strip()
        df = df[df["Comment"].str.lower().isin(["completed", ""])]
    audit["7_after_completed_only"] = len(df)
    print(f"\n  after completed-only:          {len(df):>6}")

    # ATP only — exclude best-of-5 
    if restrict_bestof3:
        df["Best of"] = pd.to_numeric(df["Best of"], errors="coerce")
        df = df[df["Best of"] == 3]
        audit["8_after_bestof3_only"] = len(df)
        print(f"  after Best-of-3 filter:        {len(df):>6}")
    else:
        audit["8_after_bestof3_only"] = len(df)
        print(f"  (WTA — no Best-of filter)")

    # Drop duplicate match records check dates odds palyer etc



    
    dup_cols = [c for c in ["Date", "Tournament", "Winner", "Loser", "Round"] if c in df.columns]
    df = df.drop_duplicates(subset=dup_cols).copy()
    audit["9_after_deduplicate"] = len(df)
    print(f"  after deduplicate:             {len(df):>6}")

    df = df.sort_values("Date").reset_index(drop=True)
    audit["10_final"] = len(df)
    print(f"  FINAL:                         {len(df):>6}")

    return df, audit



wta_clean, wta_audit = clean_one_tour(WTA_RAW, "WTA", restrict_bestof3=False)# Run both tours
atp_clean, atp_audit = clean_one_tour(ATP_RAW, "ATP", restrict_bestof3=True)


wta_clean.to_csv(WTA_OUT, index=False)# Save cleaned datasets
atp_clean.to_csv(ATP_OUT, index=False)

# Build the audit table=



audit_df = pd.DataFrame({
    "step":     list(wta_audit.keys()),
    "wta_rows": list(wta_audit.values()),
    "atp_rows": list(atp_audit.values()),
})
audit_df["wta_retained_pct"] = (audit_df["wta_rows"] / audit_df.loc[0, "wta_rows"] * 100).round(2)
audit_df["atp_retained_pct"] = (audit_df["atp_rows"] / audit_df.loc[0, "atp_rows"] * 100).round(2)
audit_df["wta_dropped"] = (-audit_df["wta_rows"].diff().fillna(0)).astype(int)
audit_df["atp_dropped"] = (-audit_df["atp_rows"].diff().fillna(0)).astype(int)
audit_df.to_csv(AUDIT_OUT, index=False)

# Summary

print(f"WTA cleaned:  {len(wta_clean):>6} rows  →  {WTA_OUT}")
print(f"ATP cleaned:  {len(atp_clean):>6} rows  →  {ATP_OUT}")


print(f"\nWTA by year:\n{wta_clean['year'].value_counts().sort_index().to_string()}")
print(f"\nATP by year:\n{atp_clean['year'].value_counts().sort_index().to_string()}")
print(f"\nWTA by surface:\n{wta_clean['Surface'].value_counts().to_string()}")
print(f"\nATP by surface:\n{atp_clean['Surface'].value_counts().to_string()}")
