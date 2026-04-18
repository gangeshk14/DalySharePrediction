"""
utils.py — Shared utilities: data loading, LOCO CV, evaluation metrics, ILR transforms.

Evaluation metrics reported:
    - MAE per target (granular, interpretable)
    - Cosine similarity (profile shape accuracy)
    - Aitchison distance (proper compositional metric)
    - Pooled R2 (computed on all out-of-fold predictions together)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURED_DATA, TARGET_COLS, ID_COLS, get_selected_features


# ===================================================================
# Data loading
# ===================================================================

def load_featured_data(path=None):
    """Load engineered dataset with SELECTED features and 7 share targets."""
    if path is None:
        path = FEATURED_DATA
    df = pd.read_csv(path)
    features = get_selected_features()
    X = df[features].values.astype(np.float64)
    y = df[TARGET_COLS].values.astype(np.float64)
    meta = df[ID_COLS].copy()
    countries = df["country"].values
    return X, y, meta, countries, df, features


# ===================================================================
# LOCO cross-validation
# ===================================================================

def loco_cv(X, y, countries, build_and_train_fn, predict_fn):
    """Leave-One-Country-Out CV. Returns (all_preds, fold_results)."""
    unique_countries = np.unique(countries)
    all_preds = np.full_like(y, np.nan)
    fold_results = []

    for held_out in unique_countries:
        mask_test  = countries == held_out
        mask_train = ~mask_test

        X_train, y_train = X[mask_train], y[mask_train]
        X_test,  y_test  = X[mask_test],  y[mask_test]

        model = build_and_train_fn(X_train, y_train)
        y_pred = predict_fn(model, X_test)

        all_preds[mask_test] = y_pred
        fold_results.append(_fold_metrics(y_test, y_pred, fold_name=held_out))

    return all_preds, fold_results


# ===================================================================
# Per-fold metrics
# ===================================================================

def _fold_metrics(y_true, y_pred, fold_name=""):
    """Compute per-fold: MAE per target, cosine similarity, Aitchison distance."""
    results = {"fold": fold_name}

    # Per-target MAE
    maes = []
    for i, col in enumerate(TARGET_COLS):
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        results[f"mae_{col}"] = mae
        maes.append(mae)
    results["avg_mae"] = np.mean(maes)

    # Cosine similarity (per sample, then averaged)
    results["cosine_similarity"] = np.mean(_cosine_similarity(y_true, y_pred))

    # Aitchison distance (per sample, then averaged)
    results["aitchison_distance"] = np.mean(aitchison_distance(y_true, y_pred))

    return results


# ===================================================================
# Pooled evaluation (computed ONCE on all 84 out-of-fold predictions)
# ===================================================================

def compute_pooled_metrics(y_true, y_pred):
    """
    Compute metrics on the full pooled set of out-of-fold predictions.
    This is where R2 makes sense (cross-country variance in denominator).

    Returns a dict printed in the evaluate scripts.
    """
    results = {}

    # Per-target MAE and pooled R2
    for i, col in enumerate(TARGET_COLS):
        results[f"mae_{col}"]  = mean_absolute_error(y_true[:, i], y_pred[:, i])
        results[f"rmse_{col}"] = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        results[f"r2_{col}"]   = r2_score(y_true[:, i], y_pred[:, i])

    # Overall averages
    share_cols = [c for c in TARGET_COLS]
    results["avg_mae"]  = np.mean([results[f"mae_{c}"]  for c in share_cols])
    results["avg_rmse"] = np.mean([results[f"rmse_{c}"] for c in share_cols])
    results["avg_r2"]   = np.mean([results[f"r2_{c}"]   for c in share_cols])

    # Cosine similarity (pooled)
    cos_sims = _cosine_similarity(y_true, y_pred)
    results["cosine_mean"] = np.mean(cos_sims)
    results["cosine_std"]  = np.std(cos_sims)

    # Aitchison distance (pooled)
    ait_dists = aitchison_distance(y_true, y_pred)
    results["aitchison_mean"] = np.mean(ait_dists)
    results["aitchison_std"]  = np.std(ait_dists)

    return results


def print_pooled_metrics(metrics):
    """Pretty-print the pooled evaluation results."""
    print("\n  ── Per-Target MAE & Pooled R2 ──")
    for col in TARGET_COLS:
        print(f"    {col:25s}  MAE={metrics[f'mae_{col}']:.4f}  "
              f"RMSE={metrics[f'rmse_{col}']:.4f}  R2={metrics[f'r2_{col}']:.4f}")

    print(f"\n  ── Summary ──")
    print(f"    Avg MAE:              {metrics['avg_mae']:.4f}")
    print(f"    Avg RMSE:             {metrics['avg_rmse']:.4f}")
    print(f"    Avg Pooled R2:        {metrics['avg_r2']:.4f}")
    print(f"    Cosine Similarity:    {metrics['cosine_mean']:.4f} +/- {metrics['cosine_std']:.4f}")
    print(f"    Aitchison Distance:   {metrics['aitchison_mean']:.4f} +/- {metrics['aitchison_std']:.4f}")


# ===================================================================
# Metric helpers
# ===================================================================

def _cosine_similarity(y_true, y_pred):
    """Row-wise cosine similarity between actual and predicted profiles."""
    dot   = np.sum(y_true * y_pred, axis=1)
    norm1 = np.linalg.norm(y_true, axis=1)
    norm2 = np.linalg.norm(y_pred, axis=1)
    return dot / (norm1 * norm2 + 1e-10)


def aitchison_distance(x, y, eps=1e-10):
    """Aitchison distance between two sets of compositions. Lower = better."""
    x = np.clip(x, eps, None); y = np.clip(y, eps, None)
    x = x / x.sum(axis=1, keepdims=True)
    y = y / y.sum(axis=1, keepdims=True)
    d = np.log(x) - np.log(y)
    d = d - d.mean(axis=1, keepdims=True)
    return np.sqrt((d ** 2).sum(axis=1))


# ===================================================================
# Fold aggregation
# ===================================================================

def summarise_folds(fold_results):
    """Aggregate fold metrics into mean +/- std."""
    df = pd.DataFrame(fold_results)
    numeric = df.select_dtypes(include=[np.number])
    return pd.DataFrame({"mean": numeric.mean(), "std": numeric.std()})


# ===================================================================
# Results I/O
# ===================================================================

def save_predictions(meta, y_true, y_pred, path, col_names=None):
    if col_names is None:
        col_names = TARGET_COLS
    df = meta.copy()
    for i, col in enumerate(col_names):
        df[f"actual_{col}"]    = y_true[:, i]
        df[f"predicted_{col}"] = y_pred[:, i]
    df.to_csv(path, index=False)
    print(f"  Predictions saved -> {path}")


def save_fold_metrics(fold_results, path):
    df = pd.DataFrame(fold_results)
    summary_row = {"fold": "MEAN"}
    numeric = df.select_dtypes(include=[np.number])
    for col in numeric.columns:
        summary_row[col] = numeric[col].mean()
    pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True).to_csv(path, index=False)
    print(f"  Fold metrics saved -> {path}")


def save_pooled_metrics(metrics, path):
    pd.DataFrame([metrics]).to_csv(path, index=False)
    print(f"  Pooled metrics saved -> {path}")


# ===================================================================
# ILR compositional transforms (Model D)
# ===================================================================

def _helmert_basis(D):
    H = np.zeros((D - 1, D))
    for i in range(D - 1):
        H[i, :i + 1] = 1.0 / (i + 1)
        H[i, i + 1]  = -1.0
        H[i] *= np.sqrt((i + 1) / (i + 2))
    return H

def ilr_transform(compositions, eps=1e-10):
    X = np.clip(compositions, eps, None)
    X = X / X.sum(axis=1, keepdims=True)
    return np.log(X) @ _helmert_basis(X.shape[1]).T

def ilr_inverse(coords):
    D = coords.shape[1] + 1
    clr = coords @ _helmert_basis(D)
    exp_clr = np.exp(clr)
    return exp_clr / exp_clr.sum(axis=1, keepdims=True)
