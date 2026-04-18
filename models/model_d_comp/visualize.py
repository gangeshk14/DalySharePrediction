"""
Model D — Compositional ILR + XGBoost
visualize.py — Two plots:
    1. Residual heatmap (predicted - actual) per country per disease category
    2. Radar charts comparing predicted vs actual profiles (4 countries)

Reads:  results/loco_predictions.csv
Saves:  results/residual_heatmap.png
        results/radar_profiles.png

Run:  python models/model_d_comp/visualize.py
"""

import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from config import TARGET_COLS, TARGET_LABELS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

SHOWCASE = ["Bangladesh", "Indonesia", "Japan", "India"]
YEAR = 2021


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


def radar_chart(ax, actual, predicted, labels, title):
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    actual    = actual.tolist()    + [actual[0]]
    predicted = predicted.tolist() + [predicted[0]]

    ax.plot(angles, actual,    "o-", linewidth=2, label="Actual",    color="#2563eb")
    ax.fill(angles, actual,    alpha=0.15, color="#2563eb")
    ax.plot(angles, predicted, "s--", linewidth=2, label="Predicted", color="#dc2626")
    ax.fill(angles, predicted, alpha=0.10, color="#dc2626")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=15)
    ax.legend(loc="upper right", fontsize=7)


def plot_radar():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "loco_predictions.csv"))
    short_labels = ["Infect.", "MPNC", "NCDs", "Injuries", "Mental", "Subst.", "Others"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), subplot_kw={"polar": True})

    for i, country in enumerate(SHOWCASE):
        row = df[(df["country"] == country) & (df["year"] == YEAR)]
        if row.empty:
            row = df[df["country"] == country].sort_values("year").iloc[[-1]]

        actual = np.array([row[f"actual_{c}"].values[0] for c in TARGET_COLS])
        pred   = np.array([row[f"predicted_{c}"].values[0] for c in TARGET_COLS])
        yr     = int(row["year"].values[0])

        radar_chart(axes[i], actual, pred, short_labels, f"{country} ({yr})")

    fig.suptitle("Model D — Compositional ILR + XGBoost: Predicted vs Actual Profiles (LOCO CV)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    out = os.path.join(RESULTS_DIR, "radar_profiles.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


def main():
    plot_residual_heatmap("Model D — ILR + XGBoost")
    plot_radar()


if __name__ == "__main__":
    main()