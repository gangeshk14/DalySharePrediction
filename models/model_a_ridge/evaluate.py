"""
Model A — Ridge Regression (Baseline)
evaluate.py — LOCO CV with full evaluation: MAE, cosine similarity,
              Aitchison distance, pooled R2.

Run:  python models/model_a_ridge/evaluate.py
"""

import sys, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import TARGET_COLS
from utils import (
    load_featured_data, loco_cv, save_predictions, save_fold_metrics,
    summarise_folds, compute_pooled_metrics, print_pooled_metrics, save_pooled_metrics
)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_and_train(X_train, y_train):
    p = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  MultiOutputRegressor(RidgeCV(alphas=np.logspace(-3, 4, 50)))),
    ])
    p.fit(X_train, y_train)
    return p

def predict(model, X_test):
    return model.predict(X_test)


def main():
    print("=" * 60)
    print("MODEL A — Ridge: LOCO Cross-Validation")
    print("=" * 60)

    X, y, meta, countries, df, features = load_featured_data()
    print(f"  {len(np.unique(countries))} countries, {X.shape[0]} samples, {len(features)} features")

    # LOCO CV
    all_preds, fold_results = loco_cv(X, y, countries, build_and_train, predict)

    # Pooled metrics (R2 computed on all 84 predictions together)
    pooled = compute_pooled_metrics(y, all_preds)
    print_pooled_metrics(pooled)

    # Per-fold summary
    summary = summarise_folds(fold_results)
    print(f"\n  ── Per-Fold Averages ──")
    print(f"    Avg MAE:            {summary.loc['avg_mae','mean']:.4f} +/- {summary.loc['avg_mae','std']:.4f}")
    print(f"    Cosine Similarity:  {summary.loc['cosine_similarity','mean']:.4f} +/- {summary.loc['cosine_similarity','std']:.4f}")
    print(f"    Aitchison Dist:     {summary.loc['aitchison_distance','mean']:.4f} +/- {summary.loc['aitchison_distance','std']:.4f}")

    # Save
    save_predictions(meta, y, all_preds, os.path.join(RESULTS_DIR, "loco_predictions.csv"))
    save_fold_metrics(fold_results, os.path.join(RESULTS_DIR, "loco_fold_metrics.csv"))
    save_pooled_metrics(pooled, os.path.join(RESULTS_DIR, "pooled_metrics.csv"))
    summary.to_csv(os.path.join(RESULTS_DIR, "loco_summary.csv"))
    print("=" * 60)


if __name__ == "__main__":
    main()
