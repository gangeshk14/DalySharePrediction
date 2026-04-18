"""
config.py — Shared configuration for the disease-burden prediction pipeline.
"""

import os
import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
RAW_DATA     = os.path.join(DATA_DIR, "merged_daly_years.csv")
FEATURED_DATA = os.path.join(DATA_DIR, "featured_data.csv")
SELECTED_FEATURES_PATH = os.path.join(DATA_DIR, "selected_features.json")

# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
ID_COLS = ["country", "year", "iso3"]

# ---------------------------------------------------------------------------
# Feature columns
# ---------------------------------------------------------------------------
SOCIO_FEATURES = [
    "sdi", "gdp_per_capita_ppp", "health_exp_pct_gdp", "health_exp_per_capita",
    "physicians_per_1000", "hospital_beds_per_1000", "urban_pop_pct",
    "life_expectancy", "pop_65plus_pct", "clean_fuel_access_pct", "fertility_rate",
]

CLIMATE_FEATURES = [
    "mean_temp", "max_temp", "precipitation", "temp_anomaly", "pm25_exposure",
]

RAW_FEATURES    = SOCIO_FEATURES + CLIMATE_FEATURES          # 16
DERIVED_FEATURES = ["sdi_x_mean_temp", "health_priority_ratio"]
ALL_FEATURES    = RAW_FEATURES + DERIVED_FEATURES             # 18

# ---------------------------------------------------------------------------
# Target columns — 7 disease-burden shares (compositional)
# ---------------------------------------------------------------------------
TARGET_COLS = [
    "share_infectious", "share_mpnc", "share_ncds", "share_injuries",
    "share_mental", "share_substance", "share_others",
]

TARGET_LABELS = [
    "Infectious", "Maternal/Perinatal/Nutr.", "Non-Communicable",
    "Injuries", "Mental Health", "Substance Abuse", "Others",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def get_selected_features():
    """Load selected features from disk; fall back to ALL_FEATURES."""
    if os.path.exists(SELECTED_FEATURES_PATH):
        with open(SELECTED_FEATURES_PATH) as f:
            return json.load(f)
    print("  WARNING: selected_features.json not found, using ALL_FEATURES")
    return ALL_FEATURES
