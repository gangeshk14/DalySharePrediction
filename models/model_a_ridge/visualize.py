"""
Model A — Ridge Regression
visualize.py — Residual heatmap: (predicted - actual) per country per disease category.

Blue = model underpredicted, Red = overpredicted, White = accurate.
Uses each country's most recent year (2021). Bright cells = anomaly candidates.

Reads:  results/loco_predictions.csv
Saves:  results/residual_heatmap.png

Run:  python models/model_a_ridge/visualize.py
"""

import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from config import TARGET_COLS, TARGET_LABELS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def plot_residual_heatmap(model_name):
    df = pd.read_csv(os.path.join(RESULTS_DIR, "loco_predictions.csv"))

    # Use most recent year per country
    df = df.sort_values("year").groupby("country").last().reset_index()
    df = df.sort_values("country")

    # Compute residuals: predicted - actual
    residuals = np.zeros((len(df), len(TARGET_COLS)))
    for i, col in enumerate(TARGET_COLS):
        residuals[:, i] = df[f"predicted_{col}"].values - df[f"actual_{col}"].values

    countries = df["country"].values

    # Sort by total absolute residual (most anomalous at top)
    total_abs = np.sum(np.abs(residuals), axis=1)
    order = np.argsort(total_abs)[::-1]
    residuals = residuals[order]
    countries = countries[order]

    # Plot
    vmax = max(abs(residuals.min()), abs(residuals.max()))
    short_labels = ["Infectious", "MPNC", "NCDs", "Injuries", "Mental", "Substance", "Others"]

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(residuals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(countries)))
    ax.set_yticklabels(countries, fontsize=10)

    # Annotate cells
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


def main():
    plot_residual_heatmap("Model A — Ridge")


if __name__ == "__main__":
    main()