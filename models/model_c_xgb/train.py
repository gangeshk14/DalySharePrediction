"""
Model C — XGBoost with Optuna Hyperparameter Tuning
train.py — Tune via inner 3-fold CV, then fit on full data.

Run:  python models/model_c_xgb/train.py
"""

import sys, os
import json
import warnings
import numpy as np
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from config import RANDOM_STATE, TARGET_COLS
from utils import load_featured_data

import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# Increase on your machine for better results (e.g. 50-100)
N_OPTUNA_TRIALS = 50


def objective(trial, X, y):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 50, 200),
        "max_depth":        trial.suggest_int("max_depth", 3, 6),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state":     RANDOM_STATE,
        "n_jobs":           -1,
        "verbosity":        0,
    }
    model = MultiOutputRegressor(xgb.XGBRegressor(**params))
    scores = cross_val_score(model, X, y, cv=3, scoring="neg_mean_absolute_error", n_jobs=1)
    return -scores.mean()


def main():
    print("=" * 60)
    print("MODEL C — XGBoost: Hyperparameter Tuning + Training")
    print("=" * 60)

    X, y, meta, countries, df, features = load_featured_data()
    print(f"  Samples: {X.shape[0]}  Features: {X.shape[1]}  Targets: {y.shape[1]}")
    print(f"  Features: {features}")

    print(f"\n  Running Optuna ({N_OPTUNA_TRIALS} trials) ...")
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda t: objective(t, X, y), n_trials=N_OPTUNA_TRIALS)

    best_params = study.best_trial.params
    best_params.update({"random_state": RANDOM_STATE, "n_jobs": -1, "verbosity": 0})

    print(f"\n  Best CV MAE: {study.best_value:.5f}")
    for k, v in best_params.items():
        print(f"    {k:25s} = {v}")

    print("\n  Training final model ...")
    model = MultiOutputRegressor(xgb.XGBRegressor(**best_params))
    model.fit(X, y)

    y_pred = model.predict(X)
    print(f"  In-sample mean MAE: {np.mean(np.abs(y - y_pred)):.5f}")

    importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    ranked = sorted(zip(features, importances), key=lambda x: -x[1])
    print("\n  Feature importances:")
    for name, imp in ranked:
        print(f"    {name:30s}  {imp:.4f}")

    joblib.dump(model, os.path.join(WEIGHTS_DIR, "xgb_model.pkl"))
    with open(os.path.join(WEIGHTS_DIR, "best_params.json"), "w") as f:
        ser = {k: (int(v) if isinstance(v, (np.integer,)) else
                   float(v) if isinstance(v, (np.floating,)) else v)
               for k, v in best_params.items()}
        json.dump(ser, f, indent=2)

    print(f"\n  Saved to {WEIGHTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
