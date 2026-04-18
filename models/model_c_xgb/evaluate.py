"""
Model C — XGBoost
evaluate.py — LOCO CV using tuned hyperparameters, full evaluation suite.

Run:  python models/model_c_xgb/evaluate.py
"""

import sys, os
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from utils import (
    load_featured_data, loco_cv, save_predictions, save_fold_metrics,
    summarise_folds, compute_pooled_metrics, print_pooled_metrics, save_pooled_metrics
)

import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("MODEL C — XGBoost: LOCO Cross-Validation")
    print("=" * 60)

    with open(os.path.join(WEIGHTS_DIR, "best_params.json")) as f:
        best_params = json.load(f)
    print("  Loaded tuned params")

    X, y, meta, countries, df, features = load_featured_data()
    print(f"  {len(np.unique(countries))} countries, {X.shape[0]} samples, {len(features)} features")

    def build_and_train(X_tr, y_tr):
        m = MultiOutputRegressor(xgb.XGBRegressor(**best_params))
        m.fit(X_tr, y_tr)
        return m

    all_preds, fold_results = loco_cv(X, y, countries, build_and_train, lambda m, X: m.predict(X))

    pooled = compute_pooled_metrics(y, all_preds)
    print_pooled_metrics(pooled)

    summary = summarise_folds(fold_results)
    print(f"\n  ── Per-Fold Averages ──")
    print(f"    Avg MAE:            {summary.loc['avg_mae','mean']:.4f} +/- {summary.loc['avg_mae','std']:.4f}")
    print(f"    Cosine Similarity:  {summary.loc['cosine_similarity','mean']:.4f} +/- {summary.loc['cosine_similarity','std']:.4f}")
    print(f"    Aitchison Dist:     {summary.loc['aitchison_distance','mean']:.4f} +/- {summary.loc['aitchison_distance','std']:.4f}")

    save_predictions(meta, y, all_preds, os.path.join(RESULTS_DIR, "loco_predictions.csv"))
    save_fold_metrics(fold_results, os.path.join(RESULTS_DIR, "loco_fold_metrics.csv"))
    save_pooled_metrics(pooled, os.path.join(RESULTS_DIR, "pooled_metrics.csv"))
    summary.to_csv(os.path.join(RESULTS_DIR, "loco_summary.csv"))
    print("=" * 60)


if __name__ == "__main__":
    main()
