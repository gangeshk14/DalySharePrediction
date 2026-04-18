"""
Model A — Ridge Regression (Baseline)
train.py — StandardScaler -> RidgeCV multi-output pipeline.

Run:  python models/model_a_ridge/train.py
"""

import sys, os
import numpy as np
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import RANDOM_STATE, TARGET_COLS
from utils import load_featured_data

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("MODEL A — Ridge Regression: Training")
    print("=" * 60)

    X, y, meta, countries, df, features = load_featured_data()
    print(f"  Samples: {X.shape[0]}  Features: {X.shape[1]}  Targets: {y.shape[1]}")
    print(f"  Features: {features}")

    alphas = np.logspace(-3, 4, 50)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  MultiOutputRegressor(RidgeCV(alphas=alphas, store_cv_results=True))),
    ])
    pipeline.fit(X, y)

    print("\n  Selected alpha per target:")
    for i, col in enumerate(TARGET_COLS):
        print(f"    {col:25s}  alpha = {pipeline.named_steps['model'].estimators_[i].alpha_:.4f}")

    y_pred = pipeline.predict(X)
    print(f"\n  In-sample mean MAE: {np.mean(np.abs(y - y_pred)):.5f}")

    path = os.path.join(WEIGHTS_DIR, "ridge_pipeline.pkl")
    joblib.dump(pipeline, path)
    print(f"  Model saved -> {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
