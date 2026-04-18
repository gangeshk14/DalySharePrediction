"""
05_anomaly_detection.py — Identify countries whose disease-burden profile
is anomalous relative to their development level.

Method:
    1. Load RF (best model) LOCO predictions → compute residual vectors
    2. Compute Mahalanobis distance of each residual from zero
    3. Flag and rank anomalies
    4. Visualize: anomaly heatmap + SDI arrow plot

Reads:
    models/model_b_rf/results/loco_predictions.csv
    data/featured_data.csv (for SDI values)

Saves to results/:
    anomaly_scores.csv
    anomaly_mahalanobis_heatmap.png
    anomaly_sdi_arrows.png
    anomaly_residual_decomposition.png

Run after Model B evaluate.py:
    python 05_anomaly_detection.py
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial.distance import mahalanobis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_COLS, TARGET_LABELS, PROJECT_ROOT

PREDICTIONS_PATH = os.path.join(
    PROJECT_ROOT, "models", "model_b_rf", "results", "loco_predictions.csv"
)
FEATURED_PATH = os.path.join(PROJECT_ROOT, "data", "featured_data.csv")
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SHORT_LABELS = ["Infectious", "MPNC", "NCDs", "Injuries", "Mental", "Substance", "Others"]


def main():
    print("=" * 70)
    print("ANOMALY DETECTION — RF Residuals + Mahalanobis Distance")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load predictions and compute residuals
    # ------------------------------------------------------------------
    pred_df = pd.read_csv(PREDICTIONS_PATH)
    feat_df = pd.read_csv(FEATURED_PATH)

    # Merge SDI into predictions
    df = pred_df.merge(feat_df[["country", "year", "sdi"]], on=["country", "year"], how="left")

    residuals = np.zeros((len(df), len(TARGET_COLS)))
    for i, col in enumerate(TARGET_COLS):
        residuals[:, i] = df[f"predicted_{col}"].values - df[f"actual_{col}"].values

    print(f"  Loaded {len(df)} country-year observations")
    print(f"  Residual matrix shape: {residuals.shape}")

    # ------------------------------------------------------------------
    # 2. Compute Mahalanobis distance
    # ------------------------------------------------------------------
    # Covariance of residual vectors
    mean_residual = np.mean(residuals, axis=0)
    cov_matrix = np.cov(residuals, rowvar=False)

    # Regularise covariance to ensure invertibility (small dataset)
    cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6

    cov_inv = np.linalg.inv(cov_matrix)

    # Mahalanobis distance of each residual from the zero vector
    zero_vec = np.zeros(len(TARGET_COLS))
    maha_dists = np.array([
        mahalanobis(residuals[i], zero_vec, cov_inv)
        for i in range(len(residuals))
    ])

    df["mahalanobis_dist"] = maha_dists
    for i, col in enumerate(TARGET_COLS):
        df[f"residual_{col}"] = residuals[:, i]

    # Also compute Euclidean residual norm for reference
    df["residual_norm"] = np.linalg.norm(residuals, axis=1)

    print(f"\n  Mahalanobis distances: min={maha_dists.min():.2f}, "
          f"median={np.median(maha_dists):.2f}, max={maha_dists.max():.2f}")

    # ------------------------------------------------------------------
    # 3. Flag and rank anomalies
    # ------------------------------------------------------------------
    # Threshold: top 25% by Mahalanobis distance
    threshold = np.percentile(maha_dists, 75)
    df["is_anomaly"] = df["mahalanobis_dist"] >= threshold

    print(f"  Anomaly threshold (75th percentile): {threshold:.2f}")
    print(f"  Anomalous observations: {df['is_anomaly'].sum()} / {len(df)}")

    # Top anomalies
    top = df.nlargest(15, "mahalanobis_dist")
    print(f"\n  {'Rank':<5} {'Country':<30} {'Year':<6} {'SDI':<6} {'Mahala':>7} {'Largest residual'}")
    print(f"  {'-'*80}")
    for rank, (_, row) in enumerate(top.iterrows(), 1):
        resid_vals = {SHORT_LABELS[i]: row[f"residual_{col}"]
                      for i, col in enumerate(TARGET_COLS)}
        worst_cat = max(resid_vals, key=lambda k: abs(resid_vals[k]))
        worst_val = resid_vals[worst_cat]
        direction = "over" if worst_val > 0 else "under"
        print(f"  {rank:<5} {row['country']:<30} {int(row['year']):<6} "
              f"{row['sdi']:.3f} {row['mahalanobis_dist']:>7.2f} "
              f"{worst_cat} ({direction} by {abs(worst_val):.3f})")

    # Country-level summary (average Mahalanobis across years)
    country_avg = df.groupby("country").agg({
        "mahalanobis_dist": "mean",
        "sdi": "last",
        "is_anomaly": "sum"
    }).sort_values("mahalanobis_dist", ascending=False)
    country_avg.columns = ["avg_mahalanobis", "latest_sdi", "anomalous_years"]

    print(f"\n  ── Country-Level Anomaly Summary (averaged across years) ──\n")
    print(f"  {'Country':<30} {'Avg Mahala':>10} {'SDI':>6} {'Anom. Years':>12}")
    print(f"  {'-'*62}")
    for country, row in country_avg.iterrows():
        marker = " ***" if row["avg_mahalanobis"] >= threshold else ""
        print(f"  {country:<30} {row['avg_mahalanobis']:>10.2f} "
              f"{row['latest_sdi']:>6.3f} {int(row['anomalous_years']):>12}{marker}")

    # 4. Save anomaly scores
    save_cols = ["country", "year", "sdi", "mahalanobis_dist", "residual_norm", "is_anomaly"]
    save_cols += [f"residual_{col}" for col in TARGET_COLS]
    save_cols += [f"actual_{col}" for col in TARGET_COLS]
    save_cols += [f"predicted_{col}" for col in TARGET_COLS]
    df[save_cols].to_csv(os.path.join(RESULTS_DIR, "anomaly_scores.csv"), index=False)
    print(f"\n  Scores saved -> results/anomaly_scores.csv")

    # 7. Visualization : Residual decomposition for top 5 anomalies
    top5 = df.nlargest(5, "mahalanobis_dist")

    fig, axes = plt.subplots(1, 5, figsize=(24, 6))

    for idx, (_, row) in enumerate(top5.iterrows()):
        ax = axes[idx]
        resid_vals = [row[f"residual_{col}"] for col in TARGET_COLS]
        colors = ["#ef4444" if v > 0 else "#3b82f6" for v in resid_vals]

        bars = ax.barh(range(len(SHORT_LABELS)), resid_vals, color=colors,
                       edgecolor="k", linewidth=0.5, height=0.6)

        # Labels on EVERY panel
        ax.set_yticks(range(len(SHORT_LABELS)))
        ax.set_yticklabels(SHORT_LABELS, fontsize=9)

        # Value annotations on each bar
        for j, val in enumerate(resid_vals):
            ha = "left" if val >= 0 else "right"
            offset = 0.002 if val >= 0 else -0.002
            ax.text(val + offset, j, f"{val:+.3f}", va="center", ha=ha, fontsize=7)

        ax.axvline(0, color="k", linewidth=0.8)
        ax.set_title(f"{row['country']}\n({int(row['year'])})\n"
                     f"Mahala = {row['mahalanobis_dist']:.1f}",
                     fontsize=10, fontweight="bold")

        max_abs = max(abs(v) for v in resid_vals)
        ax.set_xlim(-max_abs * 1.6, max_abs * 1.6)
        ax.set_xlabel("Residual", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)

    fig.suptitle("Top 5 Anomalies: Residual Decomposition\n"
                 "Red = model overpredicted | Blue = model underpredicted",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "anomaly_residual_decomposition.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"results/anomaly_residual_decomposition.png")

if __name__ == "__main__":
    main()