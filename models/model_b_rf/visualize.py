"""
Model B — Random Forest
visualize.py — Two plots:
    1. Residual heatmap (predicted - actual) per country per disease category
    2. Feature importance heatmap (features x targets)

Reads:  results/loco_predictions.csv, weights/rf_model.pkl
Saves:  results/residual_heatmap.png
        results/feature_importance_heatmap.png

Run:  python models/model_b_rf/visualize.py
"""

import sys, os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from config import TARGET_COLS, TARGET_LABELS, get_selected_features

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def plot_residual_heatmap(model_name):
    df = pd.read_csv(os.path.join(RESULTS_DIR, "loco_predictions.csv"))
    df = df.sort_values("year").groupby("country").last().reset_index()

    residuals = np.zeros((len(df), len(TARGET_COLS)))
    for i, col in enumerate(TARGET_COLS):
        residuals[:, i] = df[f"predicted_{col}"].values - df[f"actual_{col}"].values

    countries = df["country"].values
    total_abs = np.sum(np.abs(residuals), axis=1)
    order = np.argsort(total_abs)[::-1]
    residuals = residuals[order]
    countries = countries[order]

    vmax = max(abs(residuals.min()), abs(residuals.max()))
    short_labels = ["Infectious", "MPNC", "NCDs", "Injuries", "Mental", "Substance", "Others"]

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(residuals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(countries)))
    ax.set_yticklabels(countries, fontsize=10)

    for i in range(len(countries)):
        for j in range(len(TARGET_COLS)):
            val = residuals[i, j]
            color = "white" if abs(val) > vmax * 0.5 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=8, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Residual (Predicted − Actual)", fontsize=10)
    ax.set_title(f"{model_name}: Prediction Residuals by Country (LOCO CV, latest year)\n"
                 "Red = overpredicted | Blue = underpredicted | Sorted by total error",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()

    out = os.path.join(RESULTS_DIR, "residual_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


def plot_importance_heatmap():
    data = joblib.load(os.path.join(WEIGHTS_DIR, "rf_model.pkl"))
    model = data["model"]
    features = get_selected_features()

    imp_matrix = np.array([est.feature_importances_ for est in model.estimators_]).T

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(imp_matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(TARGET_LABELS)))
    ax.set_xticklabels(TARGET_LABELS, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=9)

    for i in range(len(features)):
        for j in range(len(TARGET_LABELS)):
            val = imp_matrix[i, j]
            color = "white" if val > imp_matrix.max() * 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="Feature Importance", shrink=0.8)
    ax.set_title("Model B — Random Forest: Feature Importance per Target", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out = os.path.join(RESULTS_DIR, "feature_importance_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


def main():
    plot_residual_heatmap("Model B — Random Forest")
    plot_importance_heatmap()


if __name__ == "__main__":
    main()