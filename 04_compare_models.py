"""
04_compare_models.py — Compare all 4 models and identify the best performer.

Reads pooled_metrics.csv and loco_fold_metrics.csv from each model's results/.
Produces:
    - Console summary table
    - results/model_comparison.csv          (metrics side by side)
    - results/model_comparison_chart.png    (grouped bar chart)

Run after all 4 evaluate.py scripts have completed:
    python 04_compare_models.py
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_COLS, TARGET_LABELS, PROJECT_ROOT

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = {
    "A: Ridge":        os.path.join(PROJECT_ROOT, "models", "model_a_ridge", "results"),
    "B: Random Forest": os.path.join(PROJECT_ROOT, "models", "model_b_rf", "results"),
    "C: XGBoost":      os.path.join(PROJECT_ROOT, "models", "model_c_xgb", "results"),
    "D: ILR+XGBoost":  os.path.join(PROJECT_ROOT, "models", "model_d_comp", "results"),
}


def load_pooled(results_dir):
    path = os.path.join(results_dir, "pooled_metrics.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path).iloc[0].to_dict()


def load_fold_metrics(results_dir):
    path = os.path.join(results_dir, "loco_fold_metrics.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df[df["fold"] != "MEAN"]


def main():
    print("=" * 80)
    print("MODEL COMPARISON — All 4 Models")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Load all pooled metrics
    # ------------------------------------------------------------------
    all_pooled = {}
    for name, rdir in MODELS.items():
        metrics = load_pooled(rdir)
        if metrics is None:
            print(f"  WARNING: No pooled_metrics.csv for {name} — run evaluate.py first")
            continue
        all_pooled[name] = metrics

    if len(all_pooled) == 0:
        print("  ERROR: No model results found. Run all evaluate.py scripts first.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Per-target MAE comparison table
    # ------------------------------------------------------------------
    print("\n  ── Per-Target MAE (lower = better) ──\n")
    header = f"  {'Model':<20s}"
    for label in TARGET_LABELS:
        short = label[:12]
        header += f" {short:>12s}"
    header += f" {'Avg MAE':>10s}"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")

    for name, m in all_pooled.items():
        row = f"  {name:<20s}"
        for col in TARGET_COLS:
            row += f" {m[f'mae_{col}']:>12.4f}"
        row += f" {m['avg_mae']:>10.4f}"
        print(row)

    # Highlight best per target
    print(f"\n  {'Best model':<20s}", end="")
    for col in TARGET_COLS:
        best_name = min(all_pooled, key=lambda n: all_pooled[n][f"mae_{col}"])
        short = best_name.split(":")[0]
        print(f" {short:>12s}", end="")
    best_overall = min(all_pooled, key=lambda n: all_pooled[n]["avg_mae"])
    print(f" {best_overall.split(':')[0]:>10s}")

    # ------------------------------------------------------------------
    # 3. Summary metrics comparison
    # ------------------------------------------------------------------
    print("\n  ── Summary Metrics ──\n")
    print(f"  {'Model':<20s} {'Avg MAE':>10s} {'Avg R2':>10s} {'Cosine':>10s} {'Aitchison':>12s}")
    print(f"  {'-' * 65}")

    for name, m in all_pooled.items():
        print(f"  {name:<20s} {m['avg_mae']:>10.4f} {m['avg_r2']:>10.4f} "
              f"{m['cosine_mean']:>10.4f} {m['aitchison_mean']:>12.4f}")

    # ------------------------------------------------------------------
    # 4. Best model determination
    # ------------------------------------------------------------------
    print(f"\n  ── Best Model ──\n")

    best_mae  = min(all_pooled, key=lambda n: all_pooled[n]["avg_mae"])
    best_r2   = max(all_pooled, key=lambda n: all_pooled[n]["avg_r2"])
    best_cos  = max(all_pooled, key=lambda n: all_pooled[n]["cosine_mean"])
    best_ait  = min(all_pooled, key=lambda n: all_pooled[n]["aitchison_mean"])

    print(f"    Lowest Avg MAE:           {best_mae}  ({all_pooled[best_mae]['avg_mae']:.4f})")
    print(f"    Highest Pooled R2:        {best_r2}  ({all_pooled[best_r2]['avg_r2']:.4f})")
    print(f"    Highest Cosine Sim:       {best_cos}  ({all_pooled[best_cos]['cosine_mean']:.4f})")
    print(f"    Lowest Aitchison Dist:    {best_ait}  ({all_pooled[best_ait]['aitchison_mean']:.4f})")

    # Count wins
    wins = {n: 0 for n in all_pooled}
    wins[best_mae] += 1
    wins[best_r2]  += 1
    wins[best_cos] += 1
    wins[best_ait] += 1
    overall_best = max(wins, key=wins.get)
    print(f"\n    OVERALL BEST: {overall_best}  (wins {wins[overall_best]}/4 metrics)")

    # ------------------------------------------------------------------
    # 5. Save comparison CSV
    # ------------------------------------------------------------------
    rows = []
    for name, m in all_pooled.items():
        row = {"model": name}
        row.update(m)
        rows.append(row)
    comp_df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    comp_df.to_csv(csv_path, index=False)
    print(f"\n  Comparison CSV saved -> {csv_path}")

    # ------------------------------------------------------------------
    # 6. Visualization: grouped bar chart
    # ------------------------------------------------------------------
    model_names = list(all_pooled.keys())
    short_names = [n.split(": ")[1] for n in model_names]
    n_models = len(model_names)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: MAE per target (grouped bars)
    ax = axes[0]
    x = np.arange(len(TARGET_COLS))
    width = 0.8 / n_models
    colors = ["#3b82f6", "#22c55e", "#f59e0b", "#ef4444"]

    for i, (name, short) in enumerate(zip(model_names, short_names)):
        m = all_pooled[name]
        vals = [m[f"mae_{col}"] for col in TARGET_COLS]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=short, color=colors[i], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([l[:10] for l in TARGET_LABELS], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("MAE")
    ax.set_title("MAE per Target", fontweight="bold")
    ax.legend(fontsize=8)

    # Panel 2: Summary metrics (horizontal bars)
    ax = axes[1]
    metrics_to_show = [
        ("Avg MAE", [all_pooled[n]["avg_mae"] for n in model_names], True),
        ("Aitchison Dist", [all_pooled[n]["aitchison_mean"] for n in model_names], True),
    ]
    y_pos = np.arange(n_models)
    for idx, (label, vals, lower_better) in enumerate(metrics_to_show):
        offset = idx * 0.35
        best_idx = np.argmin(vals) if lower_better else np.argmax(vals)
        bar_colors = ["#22c55e" if i == best_idx else "#94a3b8" for i in range(n_models)]
        ax.barh(y_pos + offset, vals, height=0.3, label=label, color=bar_colors, edgecolor="k", linewidth=0.3)
        for i, v in enumerate(vals):
            ax.text(v + 0.001, y_pos[i] + offset, f"{v:.4f}", va="center", fontsize=8)

    ax.set_yticks(y_pos + 0.15)
    ax.set_yticklabels(short_names)
    ax.set_title("Avg MAE & Aitchison (lower = better)", fontweight="bold")
    ax.legend(fontsize=8)

    # Panel 3: Cosine similarity + R2 (higher = better)
    ax = axes[2]
    cos_vals = [all_pooled[n]["cosine_mean"] for n in model_names]
    r2_vals  = [all_pooled[n]["avg_r2"] for n in model_names]

    x_pos = np.arange(n_models)
    ax.bar(x_pos - 0.18, cos_vals, 0.35, label="Cosine Similarity", color="#3b82f6", alpha=0.85)
    ax.bar(x_pos + 0.18, r2_vals,  0.35, label="Pooled R²",        color="#f59e0b", alpha=0.85)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_title("Cosine Sim & Pooled R² (higher = better)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.axhline(y=0, color="k", linewidth=0.5)

    fig.suptitle("Model Comparison — LOCO Cross-Validation", fontsize=14, fontweight="bold")
    plt.tight_layout()

    chart_path = os.path.join(RESULTS_DIR, "model_comparison_chart.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Comparison chart saved -> {chart_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
