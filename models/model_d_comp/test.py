"""
Model D — Compositional ILR + XGBoost
test.py — Load saved model, predict in ILR space, inverse-transform to shares.

Predictions are guaranteed non-negative and sum to 1.0.

Usage:
    python models/model_d_comp/test.py                          # uses data/sample_input.csv
    python models/model_d_comp/test.py path/to/your_input.csv   # uses custom input
"""

import sys, os
import numpy as np
import pandas as pd
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import TARGET_COLS, TARGET_LABELS, DATA_DIR, get_selected_features
from utils import ilr_inverse

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_INPUT = os.path.join(DATA_DIR, "sample_input.csv")


def main():
    print("=" * 60)
    print("MODEL D — Compositional ILR + XGBoost: Prediction on New Data")
    print("=" * 60)

    input_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    if not os.path.exists(input_path):
        print(f"  ERROR: Input file not found: {input_path}")
        sys.exit(1)

    model_path = os.path.join(WEIGHTS_DIR, "comp_xgb_model.pkl")
    if not os.path.exists(model_path):
        print(f"  ERROR: Model not found. Run train.py first.")
        sys.exit(1)

    model = joblib.load(model_path)
    features = get_selected_features()
    print(f"  Model loaded from {model_path}")

    df = pd.read_csv(input_path)
    print(f"  Input: {input_path} ({len(df)} rows)")

    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"  ERROR: Missing columns: {missing}")
        sys.exit(1)

    X = df[features].values.astype(np.float64)

    # Predict in ILR space then inverse-transform to shares
    y_ilr_pred = model.predict(X)
    y_pred = ilr_inverse(y_ilr_pred)

    id_col = df["country"] if "country" in df.columns else pd.Series(range(len(df)), name="row")
    results = pd.DataFrame({"country": id_col})
    for i, (col, label) in enumerate(zip(TARGET_COLS, TARGET_LABELS)):
        results[col] = y_pred[:, i]

    print(f"\n  Predicted disease-burden profiles:\n")
    for _, row in results.iterrows():
        shares = [row[c] for c in TARGET_COLS]
        print(f"  {row['country']}:  (sum = {sum(shares):.4f})")
        for col, label in zip(TARGET_COLS, TARGET_LABELS):
            print(f"    {label:30s}  {row[col]:.4f}  ({row[col]*100:.1f}%)")
        print()

    out_path = os.path.join(RESULTS_DIR, "test_predictions.csv")
    results.to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
