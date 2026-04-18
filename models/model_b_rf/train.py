"""
Model B — Multi-Output Random Forest
train.py

Run:  python models/model_b_rf/train.py
"""

import sys, os
import numpy as np
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import RANDOM_STATE, TARGET_COLS
from utils import load_featured_data

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

RF_PARAMS = {
    "n_estimators": 300, "max_depth": 8, "min_samples_split": 5,
    "min_samples_leaf": 3, "max_features": 0.7,
    "random_state": RANDOM_STATE, "n_jobs": -1,
}


def main():
    print("=" * 60)
    print("MODEL B — Random Forest: Training")
    print("=" * 60)

    X, y, meta, countries, df, features = load_featured_data()
    print(f"  Samples: {X.shape[0]}  Features: {X.shape[1]}  Targets: {y.shape[1]}")
    print(f"  Features: {features}")

    model = MultiOutputRegressor(RandomForestRegressor(**RF_PARAMS))
    model.fit(X, y)

    y_pred = model.predict(X)
    print(f"\n  In-sample mean MAE: {np.mean(np.abs(y - y_pred)):.5f}")

    importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    ranked = sorted(zip(features, importances), key=lambda x: -x[1])
    print("\n  Feature importances:")
    for name, imp in ranked:
        print(f"    {name:30s}  {imp:.4f}")

    path = os.path.join(WEIGHTS_DIR, "rf_model.pkl")
    joblib.dump({"model": model, "params": RF_PARAMS}, path)
    print(f"\n  Model saved -> {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
