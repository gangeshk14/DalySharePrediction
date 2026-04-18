# Disease-Burden Profile Prediction & Anomaly Detection

50.038 Computational Data Science — Group 7

Predicting disease-burden composition from sociodemographic indicators across 14 Asian countries, and identifying countries whose profiles deviate from expected development-level patterns.

## Setup

```bash
pip install -r requirements.txt
```

## Run Order

```bash
# Data cleaning & pipeline
python categorise_daly_global.py
python 01_data_cleaning.py
python 02_feature_engineering.py
python 03_feature_selection.py
python 03_visualize_features.py

# Models (train → evaluate → visualize → test)
python models/model_a_ridge/train.py
python models/model_a_ridge/evaluate.py
python models/model_a_ridge/visualize.py

python models/model_b_rf/train.py
python models/model_b_rf/evaluate.py
python models/model_b_rf/visualize.py

python models/model_c_xgb/train.py
python models/model_c_xgb/evaluate.py
python models/model_c_xgb/visualize.py

python models/model_d_comp/train.py
python models/model_d_comp/evaluate.py
python models/model_d_comp/visualize.py

# Comparison & anomaly detection
python 04_compare_models.py
python 05_anomaly_detection.py
python 06_shap_analysis.py

# Web UI
streamlit run app.py
```

## Project Structure

```
├── categorise_daly_global.py  # WHO GHE global file categorisation
├── 01_data_cleaning.py        # Clean & merge all 4 datasets
├── 02_feature_engineering.py  # Derived features
├── 03_feature_selection.py    # RF + permutation importance
├── 03_visualize_features.py   # Feature importance plots
├── 04_compare_models.py       # Cross-model comparison
├── 05_anomaly_detection.py    # Mahalanobis anomaly detection
├── 06_shap_analysis.py        # SHAP interpretability
├── config.py                  # Shared configuration
├── utils.py                   # LOCO CV, metrics, ILR transforms
├── app.py                     # Streamlit dashboard
├── data/
│   ├── merged_daly_years.csv
│   └── sample_input.csv
└── models/
    ├── model_a_ridge/         # Ridge regression (baseline)
    ├── model_b_rf/            # Random Forest (best)
    ├── model_c_xgb/           # XGBoost
    └── model_d_comp/          # ILR + XGBoost
```

## Data Sources

- WHO Global Health Estimates (DALYs)
- IHME Socio-Demographic Index
- World Bank Development Indicators
- World Bank Climate Change Knowledge Portal
