"""
02_feature_engineering.py — Create derived features from the merged dataset.

Reads:   data/merged_daly_years.csv
Writes:  data/featured_data.csv

Run:  python 02_feature_engineering.py
"""

import sys, os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW_DATA, FEATURED_DATA, RAW_FEATURES, TARGET_COLS, ID_COLS


def main():
    df = pd.read_csv(RAW_DATA)
    print(f"Loaded {RAW_DATA}  shape={df.shape}")
    print(f"  Countries: {sorted(df['country'].unique())}")
    print(f"  Years:     {sorted(df['year'].unique())}")

    # Validate
    needed = ID_COLS + RAW_FEATURES + TARGET_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    nans = df[RAW_FEATURES + TARGET_COLS].isnull().sum()
    if nans.any():
        print(f"WARNING — NaNs:\n{nans[nans > 0]}")
    else:
        print("  No missing values ✓")

    # Derived features
    df["sdi_x_mean_temp"] = df["sdi"] * df["mean_temp"]
    df["health_priority_ratio"] = df["health_exp_per_capita"] / df["gdp_per_capita_ppp"].replace(0, np.nan)
    df["health_priority_ratio"] = df["health_priority_ratio"].fillna(0.0)

    print(f"\n  sdi_x_mean_temp        range [{df['sdi_x_mean_temp'].min():.2f}, {df['sdi_x_mean_temp'].max():.2f}]")
    print(f"  health_priority_ratio  range [{df['health_priority_ratio'].min():.4f}, {df['health_priority_ratio'].max():.4f}]")

    # Share sanity check
    share_sums = df[TARGET_COLS].sum(axis=1)
    print(f"\n  Share sums: min={share_sums.min():.4f}  max={share_sums.max():.4f}  mean={share_sums.mean():.4f}")

    # Save
    all_cols = ID_COLS + RAW_FEATURES + ["sdi_x_mean_temp", "health_priority_ratio"] + TARGET_COLS
    df[all_cols].to_csv(FEATURED_DATA, index=False)
    print(f"\nSaved -> {FEATURED_DATA}  shape={df[all_cols].shape}")


if __name__ == "__main__":
    main()
