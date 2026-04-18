"""
SHAP feature importance analysis for Model B (Random Forest).

Uses the best-performing model (RF) for SHAP analysis. sklearn's
RandomForest has full SHAP TreeExplainer compatibility.

Produces:
    1. SHAP summary beeswarm plots split across two files:
           shap_beeswarm_top.png    (targets 1–4)
           shap_beeswarm_bottom.png (targets 5–7)
    2. SHAP global importance bar chart (averaged across targets)
    3. SHAP heatmap (features x targets — mean |SHAP value|)

Reads:
    models/model_b_rf/weights/rf_model.pkl
    data/featured_data.csv
    data/selected_features.json

Saves to results/:
    shap_beeswarm_top.png
    shap_beeswarm_bottom.png
    shap_global_importance.png

"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_COLS, TARGET_LABELS, PROJECT_ROOT, get_selected_features

MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "model_b_rf", "weights", "rf_model.pkl")
FEATURED_PATH = os.path.join(PROJECT_ROOT, "data", "featured_data.csv")
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _save_beeswarm_grid(indices, shap_values_list, X_df, features,
                        target_labels, ncols, title, path):
    """Render a grid of beeswarm panels for the given target indices and save."""
    nrows = (len(indices) + ncols - 1) // ncols 
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 6))
    axes = np.array(axes).flatten()

    for plot_pos, target_idx in enumerate(indices):
        ax = axes[plot_pos]
        plt.sca(ax)
        shap.summary_plot(
            shap_values_list[target_idx], X_df,
            plot_type="dot",
            show=False,
            max_display=len(features),
            plot_size=None,
        )
        ax.set_title(target_labels[target_idx], fontsize=11, fontweight="bold")
        ax.set_xlabel("SHAP value", fontsize=9)

    # Hide any leftover empty axes
    for ax in axes[len(indices):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


def main():
    print("=" * 60)
    print("SHAP ANALYSIS — Random Forest Feature Importance")
    print("=" * 60)

    # Load model and data
    data = joblib.load(MODEL_PATH)
    model = data["model"]  # MultiOutputRegressor with 7 RFs
    features = get_selected_features()
    df = pd.read_csv(FEATURED_PATH)
    X = df[features].values.astype(np.float64)
    X_df = df[features].copy()

    print(f"  Model: Random Forest (7 independent regressors)")
    print(f"  Features: {features}")
    print(f"  Samples: {X.shape[0]}")

    # 2 Compute SHAP values for each target
    print("\n  Computing SHAP values per target ...")
    all_shap_values = []

    for i, (col, label) in enumerate(zip(TARGET_COLS, TARGET_LABELS)):
        estimator = model.estimators_[i]
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X)
        all_shap_values.append(shap_values)
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        top_feat = features[np.argmax(mean_abs)]
        print(f"    {label:30s}  top SHAP feature: {top_feat}")

    # plot 1a: Beeswarm — top half (targets 0–3)
    print("\n  Generating beeswarm summary plots ...")

    top_indices = list(range(4))          # targets 1–4
    path_top = os.path.join(RESULTS_DIR, "shap_beeswarm_top.png")
    _save_beeswarm_grid(
        indices=top_indices,
        shap_values_list=all_shap_values,
        X_df=X_df,
        features=features,
        target_labels=TARGET_LABELS,
        ncols=2,
        title="SHAP Summary: Feature Impact per Disease Category — Part 1 (Random Forest)",
        path=path_top,
    )

    # plot 1b: Beeswarm — bottom half (targets 4–6)
    bottom_indices = list(range(4, len(TARGET_COLS)))   # targets 5–7
    path_bottom = os.path.join(RESULTS_DIR, "shap_beeswarm_bottom.png")
    _save_beeswarm_grid(
        indices=bottom_indices,
        shap_values_list=all_shap_values,
        X_df=X_df,
        features=features,
        target_labels=TARGET_LABELS,
        ncols=2,
        title="SHAP Summary: Feature Impact per Disease Category — Part 2 (Random Forest)",
        path=path_bottom,
    )

    # plot 2: Global importance bar chart (mean |SHAP| across targets)
    print("  Generating global importance bar chart ...")

    global_importance = np.zeros(len(features))
    for shap_vals in all_shap_values:
        global_importance += np.mean(np.abs(shap_vals), axis=0)
    global_importance /= len(TARGET_COLS)

    order = np.argsort(global_importance)
    sorted_features = [features[i] for i in order]
    sorted_importance = global_importance[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(sorted_features)))
    ax.barh(range(len(sorted_features)), sorted_importance, color=colors,
            edgecolor="k", linewidth=0.5)
    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels(sorted_features, fontsize=10)
    ax.set_xlabel("Mean |SHAP Value| (averaged across 7 targets)", fontsize=11)
    ax.set_title("SHAP Global Feature Importance (Random Forest)",
                 fontsize=13, fontweight="bold")

    for i, val in enumerate(sorted_importance):
        ax.text(val + 0.0005, i, f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    path2 = os.path.join(RESULTS_DIR, "shap_global_importance.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path2}")

    # 6. Print summary
    print(f"\n  Global Feature Ranking (by SHAP) ──\n")
    for feat, imp in zip(reversed(sorted_features), reversed(sorted_importance)):
        print(f"    {feat:30s}  {imp:.4f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()