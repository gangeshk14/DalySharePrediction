"""
Model C — XGBoost
visualize.py — Two plots:
    1. Residual heatmap (predicted - actual) per country per disease category
    2. Per-country average MAE bar chart (anomaly identification)

Reads:  results/loco_predictions.csv, results/loco_fold_metrics.csv
Saves:  results/residual_heatmap.png
        results/per_country_mae.png

Run:  python models/model_c_xgb/visualize.py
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


def plot_per_country_mae():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "loco_fold_metrics.csv"))
    df = df[df["fold"] != "MEAN"]

    countries = df["fold"].values
    avg_mae = df["avg_mae"].values

    order = np.argsort(avg_mae)[::-1]
    countries = countries[order]
    avg_mae = avg_mae[order]

    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(countries)))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(range(len(countries)), avg_mae, color=colors, edgecolor="k", linewidth=0.5)
    ax.set_yticks(range(len(countries)))
    ax.set_yticklabels(countries, fontsize=9)
    ax.set_xlabel("Average MAE across 7 disease shares", fontsize=11)
    ax.set_title("Model C — XGBoost: Prediction Error by Country (LOCO CV)",
                 fontsize=13, fontweight="bold")
    ax.invert_yaxis()

    for i, (bar, val) in enumerate(zip(bars, avg_mae)):
        ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=8)

    mean_mae = avg_mae.mean()
    ax.axvline(mean_mae, color="navy", linestyle="--", linewidth=1.5, label=f"Mean = {mean_mae:.4f}")
    ax.legend(fontsize=10)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "per_country_mae.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


def main():
    plot_residual_heatmap("Model C — XGBoost")
    plot_per_country_mae()


if __name__ == "__main__":
    main()