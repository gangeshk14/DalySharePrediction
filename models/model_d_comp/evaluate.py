"""
Model D — Compositional ILR + XGBoost
evaluate.py — LOCO CV with ILR per fold, full evaluation suite.

Predictions are in closed-share space (sum to 1) for fair comparison.

Run:  python models/model_d_comp/evaluate.py
"""

import sys, os
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import TARGET_COLS, RANDOM_STATE
from utils import (
    load_featured_data, save_predictions, save_fold_metrics,
    summarise_folds, compute_pooled_metrics, print_pooled_metrics,
    save_pooled_metrics, _fold_metrics,
    ilr_transform, ilr_inverse
)

import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("MODEL D — Compositional ILR + XGBoost: LOCO Cross-Validation")
    print("=" * 60)

    with open(os.path.join(WEIGHTS_DIR, "best_params.json")) as f:
        best_params = json.load(f)
    print("  Loaded tuned params")

    X, y, meta, countries, df, features = load_featured_data()
    unique_countries = np.unique(countries)
    print(f"  {len(unique_countries)} countries, {X.shape[0]} samples, {len(features)} features")

    # Close the actual shares for fair comparison
    y_closed = y / y.sum(axis=1, keepdims=True)

    # Custom LOCO (ILR must be fit per fold)
    all_preds = np.full_like(y, np.nan)
    fold_results = []

    for held_out in unique_countries:
        mask_test  = countries == held_out
        mask_train = ~mask_test

        X_tr, y_tr = X[mask_train], y[mask_train]
        X_te, y_te_closed = X[mask_test], y_closed[mask_test]

        y_ilr_tr = ilr_transform(y_tr)

        model = MultiOutputRegressor(xgb.XGBRegressor(**best_params))
        model.fit(X_tr, y_ilr_tr)

        y_pred_shares = ilr_inverse(model.predict(X_te))
        all_preds[mask_test] = y_pred_shares

        fold_results.append(_fold_metrics(y_te_closed, y_pred_shares, fold_name=held_out))

    # Pooled metrics
    pooled = compute_pooled_metrics(y_closed, all_preds)
    print_pooled_metrics(pooled)

    # Per-fold summary
    summary = summarise_folds(fold_results)
    print(f"\n  ── Per-Fold Averages ──")
    print(f"    Avg MAE:            {summary.loc['avg_mae','mean']:.4f} +/- {summary.loc['avg_mae','std']:.4f}")
    print(f"    Cosine Similarity:  {summary.loc['cosine_similarity','mean']:.4f} +/- {summary.loc['cosine_similarity','std']:.4f}")
    print(f"    Aitchison Dist:     {summary.loc['aitchison_distance','mean']:.4f} +/- {summary.loc['aitchison_distance','std']:.4f}")

    # Verify sums
    print(f"\n  Prediction sums: min={np.nanmin(all_preds.sum(1)):.6f} "
          f"max={np.nanmax(all_preds.sum(1)):.6f}")

    save_predictions(meta, y_closed, all_preds, os.path.join(RESULTS_DIR, "loco_predictions.csv"))
    save_fold_metrics(fold_results, os.path.join(RESULTS_DIR, "loco_fold_metrics.csv"))
    save_pooled_metrics(pooled, os.path.join(RESULTS_DIR, "pooled_metrics.csv"))
    summary.to_csv(os.path.join(RESULTS_DIR, "loco_summary.csv"))
    print("=" * 60)


if __name__ == "__main__":
    main()
