"""
app.py — Streamlit Dashboard for Disease-Burden Profile Prediction & Anomaly Detection

Tabs:
    1. Profile Predictor   — Input features via sliders, predict burden profile
    2. Country Explorer     — Select a country, see actual vs predicted + anomaly score

Run:
    pip install streamlit plotly
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import json
import os

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
RF_MODEL_PATH        = os.path.join(ROOT, "models", "model_b_rf", "weights", "rf_model.pkl")
PREDICTIONS_PATH     = os.path.join(ROOT, "models", "model_b_rf", "results", "loco_predictions.csv")
FEATURED_DATA_PATH   = os.path.join(ROOT, "data", "featured_data.csv")
SELECTED_FEAT_PATH   = os.path.join(ROOT, "data", "selected_features.json")
ANOMALY_SCORES_PATH  = os.path.join(ROOT, "results", "anomaly_scores.csv")

TARGET_COLS = [
    "share_infectious", "share_mpnc", "share_ncds", "share_injuries",
    "share_mental", "share_substance", "share_others",
]
TARGET_LABELS = [
    "Infectious", "Maternal/Perinatal/Nutr.", "Non-Communicable",
    "Injuries", "Mental Health", "Substance Abuse", "Others",
]
COLORS = ["#ef4444", "#f97316", "#3b82f6", "#6b7280", "#8b5cf6", "#ec4899", "#22c55e"]


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_rf_model():
    data = joblib.load(RF_MODEL_PATH)
    return data["model"]

@st.cache_data
def load_selected_features():
    with open(SELECTED_FEAT_PATH) as f:
        return json.load(f)

@st.cache_data
def load_featured_data():
    return pd.read_csv(FEATURED_DATA_PATH)

@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTIONS_PATH)

@st.cache_data
def load_anomaly_scores():
    if os.path.exists(ANOMALY_SCORES_PATH):
        return pd.read_csv(ANOMALY_SCORES_PATH)
    return None


# ---------------------------------------------------------------------------
# Helper: radar chart
# ---------------------------------------------------------------------------
def make_radar(actual, predicted, labels, title=""):
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=list(actual) + [actual[0]],
        theta=labels + [labels[0]],
        fill="toself", name="Actual",
        line=dict(color="#2563eb", width=2),
        fillcolor="rgba(37,99,235,0.15)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=list(predicted) + [predicted[0]],
        theta=labels + [labels[0]],
        fill="toself", name="Predicted",
        line=dict(color="#ef4444", width=2, dash="dash"),
        fillcolor="rgba(239,68,68,0.10)",
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(max(actual), max(predicted)) * 1.2])),
        showlegend=True, title=title, height=450,
    )
    return fig


# ---------------------------------------------------------------------------
# Helper: donut chart
# ---------------------------------------------------------------------------
def make_donut(values, labels, title=""):
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values,
        hole=0.45, marker=dict(colors=COLORS),
        textinfo="label+percent", textposition="outside",
    )])
    fig.update_layout(title=title, height=400, showlegend=False)
    return fig


# ===========================================================================
# Page config
# ===========================================================================
st.set_page_config(page_title="Disease Burden Predictor", layout="wide", page_icon="🏥")
st.title("🏥 Disease-Burden Profile Prediction & Anomaly Detection")
st.caption("Predicting disease-burden composition from sociodemographic indicators across 14 Asian countries")

tab1, tab2 = st.tabs([
    "🔮 Profile Predictor",
    "🌏 Country Explorer",
])


# ===========================================================================
# Tab 1: Profile Predictor
# ===========================================================================
with tab1:
    st.header("Predict Disease-Burden Profile")
    st.markdown("Adjust the sociodemographic indicators below and the Random Forest model "
                "will predict the expected disease-burden composition.")

    features = load_selected_features()
    feat_data = load_featured_data()

    col1, col2 = st.columns(2)

    slider_values = {}
    feature_config = {
        "life_expectancy":       ("Life Expectancy (years)",      55.0, 90.0, 72.0, 0.1),
        "gdp_per_capita_ppp":    ("GDP per Capita PPP ($)",       500.0, 140000.0, 15000.0, 100.0),
        "urban_pop_pct":         ("Urban Population (%)",         15.0, 100.0, 55.0, 0.5),
        "fertility_rate":        ("Fertility Rate",               0.8, 5.0, 2.0, 0.01),
        "sdi":                   ("SDI (0–1)",                    0.25, 0.95, 0.60, 0.01),
        "health_exp_per_capita": ("Health Expenditure/Capita ($)", 5.0, 6000.0, 300.0, 5.0),
        "physicians_per_1000":   ("Physicians per 1000",          0.05, 3.5, 1.0, 0.01),
        "clean_fuel_access_pct": ("Clean Fuel Access (%)",        1.0, 100.0, 65.0, 0.5),
    }

    for i, feat in enumerate(features):
        target_col = col1 if i < 4 else col2
        if feat in feature_config:
            label, mn, mx, default, step = feature_config[feat]
        else:
            mn = float(feat_data[feat].min())
            mx = float(feat_data[feat].max())
            default = float(feat_data[feat].median())
            step = (mx - mn) / 100
            label = feat

        with target_col:
            slider_values[feat] = st.slider(label, mn, mx, default, step, key=f"pred_{feat}")

    if st.button("🔮 Predict Profile", type="primary"):
        model = load_rf_model()
        X = np.array([[slider_values[f] for f in features]])
        y_pred = model.predict(X)[0]

        st.divider()
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Predicted Composition")
            st.plotly_chart(make_donut(y_pred, TARGET_LABELS, "Predicted Disease-Burden Profile"),
                           use_container_width=True)

        with c2:
            st.subheader("Predicted Shares")
            for label, val, color in zip(TARGET_LABELS, y_pred, COLORS):
                pct = val * 100
                st.markdown(f"**{label}**: {pct:.1f}%")
                st.progress(min(val / 0.5, 1.0))

            total = sum(y_pred)
            st.metric("Total", f"{total*100:.1f}%",
                      delta=f"{(total-0.96)*100:+.1f}% from typical 96%")


# ===========================================================================
# Tab 2: Country Explorer
# ===========================================================================
with tab2:
    st.header("Country Explorer")

    pred_df = load_predictions()
    countries = sorted(pred_df["country"].unique())
    years = sorted(pred_df["year"].unique())

    c1, c2 = st.columns(2)
    with c1:
        sel_country = st.selectbox("Select Country", countries)
    with c2:
        sel_year = st.selectbox("Select Year", years, index=len(years)-1)

    row = pred_df[(pred_df["country"] == sel_country) & (pred_df["year"] == sel_year)]

    if len(row) == 0:
        st.warning(f"No data for {sel_country} in {sel_year}")
    else:
        row = row.iloc[0]
        actual = [row[f"actual_{c}"] for c in TARGET_COLS]
        predicted = [row[f"predicted_{c}"] for c in TARGET_COLS]

        c1, c2 = st.columns(2)

        with c1:
            st.plotly_chart(
                make_radar(actual, predicted, TARGET_LABELS,
                           f"{sel_country} ({sel_year}): Actual vs Predicted"),
                use_container_width=True
            )

        with c2:
            st.subheader("Detailed Comparison")
            comp_df = pd.DataFrame({
                "Category": TARGET_LABELS,
                "Actual": [f"{v*100:.1f}%" for v in actual],
                "Predicted": [f"{v*100:.1f}%" for v in predicted],
                "Error": [f"{(p-a)*100:+.1f}%" for a, p in zip(actual, predicted)],
                "MAE": [f"{abs(p-a):.4f}" for a, p in zip(actual, predicted)],
            })
            st.dataframe(comp_df, hide_index=True, use_container_width=True)

            anom_df = load_anomaly_scores()
            if anom_df is not None:
                anom_row = anom_df[(anom_df["country"] == sel_country) &
                                   (anom_df["year"] == sel_year)]
                if len(anom_row) > 0:
                    score = anom_row.iloc[0]["mahalanobis_dist"]
                    is_anom = anom_row.iloc[0]["is_anomaly"]
                    st.metric("Mahalanobis Distance",
                              f"{score:.2f}",
                              delta="ANOMALOUS" if is_anom else "Normal",
                              delta_color="inverse" if is_anom else "normal")

    st.divider()
    st.subheader("Compare Two Countries")
    cc1, cc2 = st.columns(2)
    with cc1:
        country_a = st.selectbox("Country A", countries, index=0, key="cmp_a")
    with cc2:
        country_b = st.selectbox("Country B", countries, index=len(countries)-1, key="cmp_b")

    cmp_year = st.selectbox("Year", years, index=len(years)-1, key="cmp_year")

    row_a = pred_df[(pred_df["country"] == country_a) & (pred_df["year"] == cmp_year)]
    row_b = pred_df[(pred_df["country"] == country_b) & (pred_df["year"] == cmp_year)]

    if len(row_a) > 0 and len(row_b) > 0:
        actual_a = [row_a.iloc[0][f"actual_{c}"] for c in TARGET_COLS]
        actual_b = [row_b.iloc[0][f"actual_{c}"] for c in TARGET_COLS]

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=actual_a + [actual_a[0]], theta=TARGET_LABELS + [TARGET_LABELS[0]],
            fill="toself", name=country_a, line=dict(color="#2563eb", width=2),
        ))
        fig.add_trace(go.Scatterpolar(
            r=actual_b + [actual_b[0]], theta=TARGET_LABELS + [TARGET_LABELS[0]],
            fill="toself", name=country_b, line=dict(color="#ef4444", width=2),
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True,
                       range=[0, max(max(actual_a), max(actual_b)) * 1.2])),
            title=f"{country_a} vs {country_b} ({cmp_year})", height=450,
        )
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# Sidebar
# ===========================================================================
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "This dashboard predicts disease-burden profiles for Asian countries "
        "using sociodemographic indicators, and identifies countries whose "
        "profiles are anomalous relative to their development level."
    )
    st.markdown("---")
    st.markdown("**Data Sources**")
    st.markdown("- WHO GHE (DALYs)\n- IHME SDI\n- World Bank WDI\n- World Bank CCKP")
    st.markdown("---")
    st.markdown("**Best Model:** Random Forest")
    st.markdown("**Evaluation:** LOCO Cross-Validation")
    st.markdown("50.038 Computational Data Science — Group 7")