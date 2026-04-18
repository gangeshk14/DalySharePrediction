"""
03_feature_selection.py — Select features via RF impurity + permutation importance.

Reads:  data/featured_data.csv
Writes: data/selected_features.json

Run:  python 03_feature_selection.py
"""

import sys, os
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURED_DATA, ALL_FEATURES, TARGET_COLS, SELECTED_FEATURES_PATH, RANDOM_STATE

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance

MIN_FEATURES = 8
IMPORTANCE_THRESHOLD = 0.4


def main():
    print("=" * 60)
    print("FEATURE SELECTION — RF Impurity + Permutation Importance")
    print("=" * 60)

    df = pd.read_csv(FEATURED_DATA)
    X = df[ALL_FEATURES].values.astype(np.float64)
    y = df[TARGET_COLS].values.astype(np.float64)
    print(f"  Samples: {X.shape[0]}  Features: {X.shape[1]}  Targets: {y.shape[1]}")

    # Fit preliminary RF
    print("\n  Fitting preliminary RF (500 trees) ...")
    rf = RandomForestRegressor(n_estimators=500, max_depth=10, min_samples_leaf=3,
                               random_state=RANDOM_STATE, n_jobs=-1)
    model = MultiOutputRegressor(rf)
    model.fit(X, y)

    # Impurity importance
    impurity_imp = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)

    # Permutation importance
    print("  Computing permutation importance (5 repeats) ...")
    perm = permutation_importance(model, X, y, n_repeats=5, random_state=RANDOM_STATE,
                                  scoring="neg_mean_absolute_error", n_jobs=-1)
    perm_imp = perm.importances_mean

    # Normalise and combine
    def norm(a):
        lo, hi = a.min(), a.max()
        return (a - lo) / (hi - lo) if hi > lo else np.ones_like(a)

    imp_n  = norm(impurity_imp)
    perm_n = norm(perm_imp)
    combined = (imp_n + perm_n) / 2.0

    # Ranking table
    ranking = pd.DataFrame({
        "feature": ALL_FEATURES, "imp_norm": imp_n, "perm_norm": perm_n, "combined": combined,
    }).sort_values("combined", ascending=False).reset_index(drop=True)

    print(f"\n  {'Rank':<5} {'Feature':<30} {'Impurity':>9} {'Permut.':>9} {'Combined':>9}  Keep?")
    print(f"  {'-'*75}")
    for i, row in ranking.iterrows():
        keep = row["combined"] >= IMPORTANCE_THRESHOLD or i < MIN_FEATURES
        print(f"  {i+1:<5} {row['feature']:<30} {row['imp_norm']:>9.4f} "
              f"{row['perm_norm']:>9.4f} {row['combined']:>9.4f}  {'Y' if keep else 'N'}")

    above = ranking[ranking["combined"] >= IMPORTANCE_THRESHOLD]["feature"].tolist()
    selected = above if len(above) >= MIN_FEATURES else ranking.head(MIN_FEATURES)["feature"].tolist()

    print(f"\n  Selected {len(selected)} / {len(ALL_FEATURES)} features:")
    for f in selected:
        print(f"    - {f}")

    with open(SELECTED_FEATURES_PATH, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"\n  Saved -> {SELECTED_FEATURES_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
