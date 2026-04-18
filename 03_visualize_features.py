"""
03_visualize_features.py — Visualize feature importance and feature-target relationships.

Produces three plots:
    1. Correlation heatmap (features x targets) — shows linear relationships
    2. RF importance heatmap (features x targets) — shows nonlinear importance per target
    3. Combined importance bar chart — ranked by the selection score from 03_feature_selection.py

Reads:  data/featured_data.csv, data/selected_features.json
Saves:  results/feature_correlation_heatmap.png
        results/feature_importance_heatmap.png
        results/feature_selection_ranking.png

Run:  python 03_visualize_features.py
"""

import sys, os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.size"] = 9

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FEATURED_DATA, ALL_FEATURES, TARGET_COLS, TARGET_LABELS,
    SELECTED_FEATURES_PATH, RANDOM_STATE
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("FEATURE IMPORTANCE VISUALIZATION")
    print("=" * 60)

    df = pd.read_csv(FEATURED_DATA)
    X = df[ALL_FEATURES].values.astype(np.float64)
    y = df[TARGET_COLS].values.astype(np.float64)

    # Load selected features for highlighting
    selected = []
    if os.path.exists(SELECTED_FEATURES_PATH):
        with open(SELECTED_FEATURES_PATH) as f:
            selected = json.load(f)

    # ── Plot 1: Correlation heatmap ──────────────────────────────
    print("\n  Generating correlation heatmap ...")
    corr_matrix = np.zeros((len(ALL_FEATURES), len(TARGET_COLS)))
    for i, feat in enumerate(ALL_FEATURES):
        for j, tgt in enumerate(TARGET_COLS):
            corr_matrix[i, j] = df[feat].corr(df[tgt])

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(TARGET_LABELS)))
    ax.set_xticklabels(TARGET_LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_FEATURES)))
    ylabels = [f"* {f}" if f in selected else f"  {f}" for f in ALL_FEATURES]
    ax.set_yticklabels(ylabels)

    for i in range(len(ALL_FEATURES)):
        for j in range(len(TARGET_COLS)):
            val = corr_matrix[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
    ax.set_title("Feature–Target Correlations (* = selected feature)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path1 = os.path.join(RESULTS_DIR, "feature_correlation_heatmap.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path1}")

    # ── Plot 2: RF importance heatmap per target ─────────────────
    print("  Generating RF importance heatmap ...")
    rf = RandomForestRegressor(n_estimators=500, max_depth=10, min_samples_leaf=3,
                               random_state=RANDOM_STATE, n_jobs=-1)
    model = MultiOutputRegressor(rf)
    model.fit(X, y)

    imp_matrix = np.array([est.feature_importances_ for est in model.estimators_]).T

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(imp_matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(TARGET_LABELS)))
    ax.set_xticklabels(TARGET_LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_FEATURES)))
    ax.set_yticklabels(ylabels)

    for i in range(len(ALL_FEATURES)):
        for j in range(len(TARGET_COLS)):
            val = imp_matrix[i, j]
            color = "white" if val > imp_matrix.max() * 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label="Gini Importance", shrink=0.8)
    ax.set_title("RF Feature Importance per Target (* = selected feature)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(RESULTS_DIR, "feature_importance_heatmap.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path2}")

    # ── Plot 3: Combined ranking bar chart ───────────────────────
    print("  Generating selection ranking bar chart ...")
    impurity_imp = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)

    perm = permutation_importance(model, X, y, n_repeats=5, random_state=RANDOM_STATE,
                                  scoring="neg_mean_absolute_error", n_jobs=-1)
    perm_imp = perm.importances_mean

    def norm(a):
        lo, hi = a.min(), a.max()
        return (a - lo) / (hi - lo) if hi > lo else np.ones_like(a)

    imp_n  = norm(impurity_imp)
    perm_n = norm(perm_imp)

    ranking = pd.DataFrame({
        "feature": ALL_FEATURES,
        "impurity_norm": imp_n,
        "permutation_norm": perm_n,
        "combined": (imp_n + perm_n) / 2.0,
    }).sort_values("combined", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = range(len(ranking))
    colors = ["#2563eb" if f in selected else "#94a3b8" for f in ranking["feature"]]

    bars_imp  = ax.barh(y_pos, ranking["impurity_norm"],   height=0.4, left=0,
                        label="Impurity (normalised)", color=colors, alpha=0.7, edgecolor="k", linewidth=0.3)
    bars_perm = ax.barh([y + 0.4 for y in y_pos], ranking["permutation_norm"], height=0.4, left=0,
                        label="Permutation (normalised)", color=colors, alpha=0.4, edgecolor="k", linewidth=0.3,
                        hatch="//")

    ax.set_yticks([y + 0.2 for y in y_pos])
    ax.set_yticklabels(ranking["feature"], fontsize=9)
    ax.set_xlabel("Normalised Importance (0–1)", fontsize=11)
    ax.set_title("Feature Selection Ranking\n(Blue = selected, Grey = dropped)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    # Threshold line
    ax.axvline(0.4, color="red", linestyle="--", linewidth=1, alpha=0.6, label="Selection threshold")

    plt.tight_layout()
    path3 = os.path.join(RESULTS_DIR, "feature_selection_ranking.png")
    plt.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path3}")

    print("\n  All 3 plots saved to results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
