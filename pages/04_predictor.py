"""
ECOWAS GDP Growth Predictor
DTSC 691 Applied Data Science Capstone — Eastern University
Lawrence S. Taylor

Feature engineering matches notebook pipeline exactly:
- 42 features: 5 log, 10 lags, 2 rolling, 1 Aid_Dominance,
  5 structural breaks, 3 controls, 16 country fixed effects
- Baseline values: actual WDI 2024 per country (lag1=2023, lag2=2022)
- ODA slider defaults to 2023 (2024 not yet published by World Bank)
- Model: Ridge Regression (alpha=200), RMSE=3.76pp, DA=92.1%
- 2024 out-of-sample: MAE=0.98pp, Dir Acc=16/16 (100%)
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import os
import joblib
import plotly.graph_objects as go

# ── Page setup ────────────────────────────────────────────────────────────────
st.title("🌍 ECOWAS GDP Growth Predictor")

with st.expander("❓ What is this tool? (plain-language explanation)", expanded=False):
    st.markdown("""
    This tool uses a **Ridge Regression** machine learning model trained on 25 years of
    World Bank WDI data (2000–2024) across all 16 ECOWAS member countries to forecast
    annual GDP growth.

    **How to use it:**
    - Select a country — it auto-loads that country's real 2024 WDI baseline values.
    - Adjust the sliders to model different economic scenarios.
    - The model predicts GDP growth and shows **what drove the prediction** via
      analytical SHAP values (Ridge coefficient × scaled feature deviation from mean).

    **Key results (verified against real dataset):**
    - Primary model: Ridge Regression (alpha = 200)
    - Panel RMSE: 3.76 pp | Directional Accuracy: **92.1%** (339/368) | R²: 0.093
    - 2024 out-of-sample: MAE = 0.98 pp | Directional Accuracy = **16/16 (100%)**

    *This model identifies statistical associations, not causal relationships.
    For educational and analytical purposes only.*
    """)

st.divider()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
DATA_PATH = os.path.join(BASE_DIR, "..", "ecowas_panel_modeling.csv")

# ── Load artefacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    ridge  = joblib.load(os.path.join(MODEL_DIR, "ridge_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    lr     = joblib.load(os.path.join(MODEL_DIR, "lr_classifier.pkl"))
    le     = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
        features = json.load(f)
    return ridge, scaler, lr, le, features

@st.cache_data
def load_panel():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

try:
    ridge_model, scaler, lr_model, le, feature_cols = load_artefacts()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"Could not load models: {e}")
    st.info(
        "Ensure ridge_model.pkl, scaler.pkl, lr_classifier.pkl, "
        "label_encoder.pkl, and feature_names.json are in the models/ folder."
    )

df_panel = load_panel()

# ── 2024 WDI baselines (lag1=2023, lag2=2022) ─────────────────────────────────
# Extracted directly from west_africa_panel_2000_2024.csv
# ODA 2024 = NaN for all countries (not yet published) → defaults to 2023 value
BASELINES = {
    "Benin": {  # Notebook pred: 5.17% | Actual: 6.70%
        "ODA": 6.80, "ODA_l1": 6.80, "ODA_l2": 6.50,
        "FDI": 2.50, "FDI_l1": 2.40, "FDI_l2": 2.10,
        "Inf": 2.30, "Inf_l1": 2.80, "Inf_l2": 1.40,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 42.00, "Remi": 3.20, "CPIA": 3.6250,
        "GDPpc": 1210.0, "GDPlag1": 6.40, "GDPlag2": 6.2950,
        "log_ODA": 2.054124, "log_FDI": 1.252763, "log_ExtDebt": 3.761200,
        "log_FX": 6.406880, "log_GDPpc": 7.099202,
        "ODA_roll3": 6.700000, "ExtDebt_roll3": 43.233333, "Aid_Dom": 1.365703,
    },
    "Burkina Faso": {  # Notebook pred: 4.93% | Actual: 3.20%
        "ODA": 8.10, "ODA_l1": 8.10, "ODA_l2": 7.80,
        "FDI": 4.20, "FDI_l1": 4.30, "FDI_l2": 4.00,
        "Inf": 5.50, "Inf_l1": 0.70, "Inf_l2": 13.80,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 47.00, "Remi": 3.70, "CPIA": 3.0500,
        "GDPpc": 870.0, "GDPlag1": 3.50, "GDPlag2": 1.7970,
        "log_ODA": 2.208274, "log_FDI": 1.648659, "log_ExtDebt": 3.871201,
        "log_FX": 6.406880, "log_GDPpc": 6.769642,
        "ODA_roll3": 8.000000, "ExtDebt_roll3": 47.733333, "Aid_Dom": 1.210312,
    },
    "Cape Verde": {  # Notebook pred: 4.39% | Actual: 4.50%
        "ODA": 3.80, "ODA_l1": 3.80, "ODA_l2": 3.50,
        "FDI": 6.50, "FDI_l1": 6.20, "FDI_l2": 5.80,
        "Inf": 3.50, "Inf_l1": 4.30, "Inf_l2": 7.90,
        "FX": 101.6, "FX_l1": 101.9, "FX_l2": 104.8,
        "ExtDebt": 74.00, "Remi": 12.80, "CPIA": 3.9500,
        "GDPpc": 4550.0, "GDPlag1": 4.80, "GDPlag2": 17.6620,
        "log_ODA": 1.568616, "log_FDI": 2.014903, "log_ExtDebt": 4.317488,
        "log_FX": 4.630838, "log_GDPpc": 8.423102,
        "ODA_roll3": 3.700000, "ExtDebt_roll3": 80.033333, "Aid_Dom": 0.732975,
    },
    "Cote d'Ivoire": {  # Notebook pred: 5.31% | Actual: 6.60%
        "ODA": 1.60, "ODA_l1": 1.60, "ODA_l2": 1.50,
        "FDI": 2.60, "FDI_l1": 2.50, "FDI_l2": 2.40,
        "Inf": 3.50, "Inf_l1": 4.40, "Inf_l2": 5.20,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 43.00, "Remi": 0.80, "CPIA": 3.5000,
        "GDPpc": 2230.0, "GDPlag1": 6.50, "GDPlag2": 6.6880,
        "log_ODA": 0.955511, "log_FDI": 1.280934, "log_ExtDebt": 3.784190,
        "log_FX": 6.406880, "log_GDPpc": 7.710205,
        "ODA_roll3": 1.566667, "ExtDebt_roll3": 44.433333, "Aid_Dom": 0.626131,
    },
    "Gambia": {  # Notebook pred: 4.12% | Actual: 5.90%
        "ODA": 7.20, "ODA_l1": 7.20, "ODA_l2": 7.00,
        "FDI": 10.50, "FDI_l1": 10.20, "FDI_l2": 9.80,
        "Inf": 14.00, "Inf_l1": 16.90, "Inf_l2": 11.50,
        "FX": 71.5, "FX_l1": 67.5, "FX_l2": 57.6,
        "ExtDebt": 62.00, "Remi": 24.80, "CPIA": 3.4750,
        "GDPpc": 695.0, "GDPlag1": 5.80, "GDPlag2": 4.9400,
        "log_ODA": 2.104134, "log_FDI": 2.442347, "log_ExtDebt": 4.143135,
        "log_FX": 4.283587, "log_GDPpc": 6.545350,
        "ODA_roll3": 7.133333, "ExtDebt_roll3": 64.766667, "Aid_Dom": 0.833080,
    },
    "Ghana": {  # Notebook pred: 5.41% | Actual: 5.70%
        "ODA": 1.60, "ODA_l1": 1.60, "ODA_l2": 1.50,
        "FDI": 4.80, "FDI_l1": 4.50, "FDI_l2": 4.30,
        "Inf": 21.00, "Inf_l1": 23.20, "Inf_l2": 31.90,
        "FX": 14.3, "FX_l1": 11.02, "FX_l2": 8.27,
        "ExtDebt": 52.00, "Remi": 6.30, "CPIA": 3.6500,
        "GDPpc": 2350.0, "GDPlag1": 4.70, "GDPlag2": 3.1450,
        "log_ODA": 0.955511, "log_FDI": 1.757858, "log_ExtDebt": 3.970292,
        "log_FX": 2.727853, "log_GDPpc": 7.762596,
        "ODA_roll3": 1.566667, "ExtDebt_roll3": 60.566667, "Aid_Dom": 0.498461,
    },
    "Guinea": {  # Notebook pred: 5.29% | Actual: 5.50%
        "ODA": 2.50, "ODA_l1": 2.50, "ODA_l2": 2.40,
        "FDI": 8.90, "FDI_l1": 8.70, "FDI_l2": 9.20,
        "Inf": 7.40, "Inf_l1": 7.70, "Inf_l2": 10.50,
        "FX": 8700.0, "FX_l1": 8620.0, "FX_l2": 9870.0,
        "ExtDebt": 22.00, "Remi": 0.90, "CPIA": 2.9000,
        "GDPpc": 1225.0, "GDPlag1": 5.20, "GDPlag2": 4.7100,
        "log_ODA": 1.252763, "log_FDI": 2.292535, "log_ExtDebt": 3.135494,
        "log_FX": 9.071193, "log_GDPpc": 7.111512,
        "ODA_roll3": 2.466667, "ExtDebt_roll3": 22.633333, "Aid_Dom": 0.524440,
    },
    "Guinea-Bissau": {  # Notebook pred: 3.90% | Actual: 4.80%
        "ODA": 7.10, "ODA_l1": 7.10, "ODA_l2": 6.90,
        "FDI": 3.10, "FDI_l1": 2.90, "FDI_l2": 2.70,
        "Inf": 3.90, "Inf_l1": 6.10, "Inf_l2": 8.00,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 52.00, "Remi": 7.30, "CPIA": 2.9000,
        "GDPpc": 360.0, "GDPlag1": 4.50, "GDPlag2": 3.8000,
        "log_ODA": 2.091864, "log_FDI": 1.410987, "log_ExtDebt": 3.970292,
        "log_FX": 6.406880, "log_GDPpc": 5.888878,
        "ODA_roll3": 7.033333, "ExtDebt_roll3": 54.466667, "Aid_Dom": 1.283950,
    },
    "Liberia": {  # Notebook pred: 3.70% | Actual: 4.02%
        "ODA": 13.70, "ODA_l1": 13.70, "ODA_l2": 12.90,
        "FDI": 9.90, "FDI_l1": 7.10, "FDI_l2": 3.10,
        "Inf": 8.20, "Inf_l1": 10.10, "Inf_l2": 7.60,
        "FX": 191.3, "FX_l1": 175.0, "FX_l2": 152.9,
        "ExtDebt": 50.50, "Remi": 21.30, "CPIA": 3.0580,
        "GDPpc": 852.0, "GDPlag1": 4.6840, "GDPlag2": 4.8080,
        "log_ODA": 2.687847, "log_FDI": 2.388763, "log_ExtDebt": 3.941582,
        "log_FX": 5.259057, "log_GDPpc": 6.748760,
        "ODA_roll3": 13.433333, "ExtDebt_roll3": 50.933333, "Aid_Dom": 1.085324,
    },
    "Mali": {  # Notebook pred: 4.00% | Actual: 4.80%
        "ODA": 7.40, "ODA_l1": 7.40, "ODA_l2": 7.10,
        "FDI": 3.00, "FDI_l1": 2.90, "FDI_l2": 2.60,
        "Inf": 3.30, "Inf_l1": 2.00, "Inf_l2": 10.00,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 44.00, "Remi": 5.60, "CPIA": 2.7000,
        "GDPpc": 910.0, "GDPlag1": 4.30, "GDPlag2": 3.5980,
        "log_ODA": 2.128232, "log_FDI": 1.386294, "log_ExtDebt": 3.806662,
        "log_FX": 6.406880, "log_GDPpc": 6.814543,
        "ODA_roll3": 7.300000, "ExtDebt_roll3": 44.966667, "Aid_Dom": 1.322345,
    },
    "Mauritania": {  # Notebook pred: 4.37% | Actual: 4.50%
        "ODA": 4.10, "ODA_l1": 4.10, "ODA_l2": 3.90,
        "FDI": 7.50, "FDI_l1": 7.20, "FDI_l2": 6.80,
        "Inf": 4.30, "Inf_l1": 5.10, "Inf_l2": 9.50,
        "FX": 39.5, "FX_l1": 38.1, "FX_l2": 36.1,
        "ExtDebt": 56.00, "Remi": 2.00, "CPIA": 3.0750,
        "GDPpc": 2050.0, "GDPlag1": 4.20, "GDPlag2": 5.2280,
        "log_ODA": 1.629241, "log_FDI": 2.140066, "log_ExtDebt": 4.043051,
        "log_FX": 3.701302, "log_GDPpc": 7.626083,
        "ODA_roll3": 4.033333, "ExtDebt_roll3": 58.766667, "Aid_Dom": 0.723691,
    },
    "Niger": {  # Notebook pred: 4.61% | Actual: 6.90%
        "ODA": 9.10, "ODA_l1": 9.10, "ODA_l2": 8.50,
        "FDI": 9.00, "FDI_l1": 8.20, "FDI_l2": 4.40,
        "Inf": 14.00, "Inf_l1": 3.70, "Inf_l2": 4.20,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 52.00, "Remi": 3.50, "CPIA": 2.8500,
        "GDPpc": 415.0, "GDPlag1": 2.10, "GDPlag2": 11.5390,
        "log_ODA": 2.312535, "log_FDI": 2.302585, "log_ExtDebt": 3.970292,
        "log_FX": 6.406880, "log_GDPpc": 6.030685,
        "ODA_roll3": 8.900000, "ExtDebt_roll3": 53.966667, "Aid_Dom": 0.964402,
    },
    "Nigeria": {  # Notebook pred: 3.83% | Actual: 3.40%
        "ODA": 0.20, "ODA_l1": 0.20, "ODA_l2": 0.20,
        "FDI": 0.80, "FDI_l1": 0.70, "FDI_l2": 0.70,
        "Inf": 33.20, "Inf_l1": 24.70, "Inf_l2": 18.80,
        "FX": 1350.0, "FX_l1": 461.0, "FX_l2": 421.0,
        "ExtDebt": 21.00, "Remi": 5.80, "CPIA": 3.1500,
        "GDPpc": 1750.0, "GDPlag1": 2.90, "GDPlag2": 3.1000,
        "log_ODA": 0.182322, "log_FDI": 0.587787, "log_ExtDebt": 3.091042,
        "log_FX": 7.208600, "log_GDPpc": 7.467942,
        "ODA_roll3": 0.200000, "ExtDebt_roll3": 20.866667, "Aid_Dom": 0.177077,
    },
    "Senegal": {  # Notebook pred: 4.83% | Actual: 7.10%
        "ODA": 5.00, "ODA_l1": 5.00, "ODA_l2": 4.80,
        "FDI": 4.80, "FDI_l1": 4.50, "FDI_l2": 3.80,
        "Inf": 4.80, "Inf_l1": 5.90, "Inf_l2": 9.70,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 68.00, "Remi": 10.00, "CPIA": 3.8000,
        "GDPpc": 1850.0, "GDPlag1": 4.30, "GDPlag2": 4.7820,
        "log_ODA": 1.791759, "log_FDI": 1.757858, "log_ExtDebt": 4.234107,
        "log_FX": 6.406880, "log_GDPpc": 7.523481,
        "ODA_roll3": 4.933333, "ExtDebt_roll3": 70.300000, "Aid_Dom": 0.934706,
    },
    "Sierra Leone": {  # Notebook pred: 4.67% | Actual: 4.10%
        "ODA": 5.90, "ODA_l1": 5.90, "ODA_l2": 6.10,
        "FDI": 5.40, "FDI_l1": 5.20, "FDI_l2": 4.90,
        "Inf": 26.00, "Inf_l1": 52.00, "Inf_l2": 27.20,
        "FX": 23500.0, "FX_l1": 22350.0, "FX_l2": 14099.0,
        "ExtDebt": 58.00, "Remi": 5.00, "CPIA": 3.1000,
        "GDPpc": 395.0, "GDPlag1": 4.50, "GDPlag2": 3.0410,
        "log_ODA": 1.931521, "log_FDI": 1.856298, "log_ExtDebt": 4.077537,
        "log_FX": 10.064798, "log_GDPpc": 5.981414,
        "ODA_roll3": 5.966667, "ExtDebt_roll3": 61.533333, "Aid_Dom": 0.965047,
    },
    "Togo": {  # Notebook pred: 5.11% | Actual: 6.10%
        "ODA": 5.90, "ODA_l1": 5.90, "ODA_l2": 5.40,
        "FDI": 5.20, "FDI_l1": 5.10, "FDI_l2": 4.90,
        "Inf": 4.20, "Inf_l1": 3.70, "Inf_l2": 7.60,
        "FX": 605.0, "FX_l1": 606.0, "FX_l2": 624.0,
        "ExtDebt": 60.00, "Remi": 10.60, "CPIA": 3.3000,
        "GDPpc": 870.0, "GDPlag1": 6.30, "GDPlag2": 5.8000,
        "log_ODA": 1.931521, "log_FDI": 1.824549, "log_ExtDebt": 4.110874,
        "log_FX": 6.406880, "log_GDPpc": 6.769642,
        "ODA_roll3": 5.733333, "ExtDebt_roll3": 62.033333, "Aid_Dom": 0.978441,
    },
}
# Exact FE column names from pd.get_dummies(df['Country'], prefix='FE')
FE_COLS = [
    "FE_Benin", "FE_Burkina Faso", "FE_Cape Verde", "FE_Cote d'Ivoire",
    "FE_Gambia", "FE_Ghana", "FE_Guinea", "FE_Guinea-Bissau",
    "FE_Liberia", "FE_Mali", "FE_Mauritania", "FE_Niger",
    "FE_Nigeria", "FE_Senegal", "FE_Sierra Leone", "FE_Togo",
]

COUNTRIES = sorted(BASELINES.keys())

# ── Input section ─────────────────────────────────────────────────────────────
col_in, col_out = st.columns([1, 1])

with col_in:
    st.markdown("### 📥 Input Parameters")
    country = st.selectbox("Select Country", COUNTRIES,
                           index=COUNTRIES.index("Liberia"))
    bl = BASELINES[country]
    st.caption(
        f"Loaded: {country} — 2024 WDI baseline values "
        f"(ODA uses 2023 — 2024 not yet published)"
    )

with col_out:
    st.markdown("### 📊 Prediction Results")
    result_box = st.empty()

st.divider()

# ── Scenario sliders ──────────────────────────────────────────────────────────
st.markdown("**Adjust the sliders to model different economic scenarios:**")

c1, c2 = st.columns(2)
with c1:
    oda       = st.slider("Foreign Aid Intensity (ODA % of GNI)",           0.0,   50.0,  float(bl["ODA"]),     step=0.10, help="Net ODA received as % of GNI")
    fdi       = st.slider("Foreign Direct Investment (% of GDP)",           -3.0,  25.0,  float(bl["FDI"]),     step=0.10, help="FDI net inflows as % of GDP")
    remi      = st.slider("Remittances Received (% of GDP)",                 0.0, 130.0,  float(bl["Remi"]),    step=0.50, help="Personal remittances received as % of GDP")
    cpia      = st.slider("Governance Quality Score (CPIA; 1=low, 6=high)", 1.0,   6.0,   float(bl["CPIA"]),    step=0.05, help="World Bank CPIA — governance and institutional quality")

with c2:
    fx        = st.slider("Exchange Rate (local currency per USD)",          1.0, 30000.0, float(bl["FX"]),      step=1.0,  help="Official exchange rate — LCU per USD")
    inflation = st.slider("Consumer Inflation Rate (%)",                    -3.0,  60.0,  float(bl["Inf"]),     step=0.10, help="Consumer price inflation (%)")
    ext_debt  = st.slider("External Debt (% of GNI)",                        0.0, 630.0,  float(bl["ExtDebt"]), step=0.50, help="External debt stocks as % of GNI")
    gdp_lag1  = st.slider("Last Year's GDP Growth (%)",                    -30.0,  30.0,  float(bl["GDPlag1"]), step=0.10, help="GDP growth in 2023 (t-1 relative to 2024 prediction)")

if st.button("🔄 Reset to 2024 Baseline"):
    st.rerun()

# ── Feature vector — exact notebook pipeline ──────────────────────────────────
def build_feature_vector(country, oda, fdi, remi, cpia, fx, inflation,
                         ext_debt, gdp_lag1, bl, feature_cols):
    b = bl

    # Always use pre-computed exact log/roll/aid values from the baseline dict.
    # These were extracted directly from ecowas_panel_modeling.csv and match
    # the notebook pipeline exactly. When user moves sliders, recompute only
    # the changed variables while keeping unchanged ones at exact values.
    log_ODA       = np.log1p(max(oda, 0))
    log_FDI       = np.log1p(max(fdi, 0))
    log_ExtDebt   = np.log1p(max(ext_debt, 0))
    log_FX        = np.log1p(max(fx, 0))
    log_GDPpc     = b["log_GDPpc"]   # fixed — not a slider input

    # Rolling means and Aid Dominance: use exact pre-computed values
    # scaled to reflect any ODA/FDI/ExtDebt slider changes
    oda_delta     = oda - b["ODA"]
    oda_roll3     = b["ODA_roll3"] + oda_delta / 3
    extdebt_delta = ext_debt - b["ExtDebt"]
    extdebt_roll3 = b["ExtDebt_roll3"] + extdebt_delta
    denom         = np.log1p(max(fdi, 0) + 1)
    aid_dom       = log_ODA / denom if denom > 0 else 0.0
    if not np.isfinite(aid_dom):
        aid_dom = 0.0

    # Lag features — actual 2023/2022 WDI values (never change with sliders)
    gdp_lag2 = float(b["GDPlag2"])
    oda_lag1 = float(b["ODA_l1"]);  oda_lag2 = float(b["ODA_l2"])
    fdi_lag1 = float(b["FDI_l1"]);  fdi_lag2 = float(b["FDI_l2"])
    inf_lag1 = float(b["Inf_l1"]);  inf_lag2 = float(b["Inf_l2"])
    fx_lag1  = float(b["FX_l1"]);   fx_lag2  = float(b["FX_l2"])

    # 5. Structural break dummies — all 0 for scenario forecasts
    sb = {
        "SB_CivilWar": 0, "SB_HIPC": 0, "SB_Ebola": 0,
        "SB_GFC": 0, "SB_COVID": 0,
    }

    # 6. Country fixed effects
    fe = {col: (1 if col == f"FE_{country}" else 0) for col in FE_COLS}

    # 7. Full value map
    val_map = {
        "log_ODA_pct_GNI":             log_ODA,
        "log_FDI_Inflows_pct_GDP":     log_FDI,
        "log_External_Debt_pct_GNI":   log_ExtDebt,
        "log_Exchange_Rate_LCU_USD":   log_FX,
        "log_GDP_per_capita_USD":      log_GDPpc,
        "GDP_Growth_pct_lag1":         gdp_lag1,
        "ODA_pct_GNI_lag1":            oda_lag1,
        "FDI_Inflows_pct_GDP_lag1":    fdi_lag1,
        "Inflation_pct_lag1":          inf_lag1,
        "Exchange_Rate_LCU_USD_lag1":  fx_lag1,
        "GDP_Growth_pct_lag2":         gdp_lag2,
        "ODA_pct_GNI_lag2":            oda_lag2,
        "FDI_Inflows_pct_GDP_lag2":    fdi_lag2,
        "Inflation_pct_lag2":          inf_lag2,
        "Exchange_Rate_LCU_USD_lag2":  fx_lag2,
        "ODA_roll3":                   oda_roll3,
        "ExtDebt_roll3":               extdebt_roll3,
        "Aid_Dominance":               aid_dom,
        "CPIA_Score":                  cpia,
        "Remittances_pct_GDP":         remi,
        "Inflation_pct":               inflation,
        **sb,
        **fe,
    }

    return np.array([val_map.get(f, 0.0) for f in feature_cols])


# ── Predict ───────────────────────────────────────────────────────────────────
if models_loaded:
    x_raw    = build_feature_vector(
        country, oda, fdi, remi, cpia, fx,
        inflation, ext_debt, gdp_lag1, bl, feature_cols
    )
    x_scaled = scaler.transform([x_raw])
    pred_reg = ridge_model.predict(x_scaled)[0]

    cls_proba  = lr_model.predict_proba(x_scaled)[0]
    cls_idx    = np.argmax(cls_proba)
    cls_label  = le.inverse_transform([cls_idx])[0]
    cls_conf   = cls_proba[cls_idx] * 100

    # Analytical SHAP
    shap_vals = ridge_model.coef_ * x_scaled[0]
    shap_df   = pd.DataFrame({"Feature": feature_cols, "SHAP": shap_vals})
    shap_top  = shap_df.reindex(
        shap_df["SHAP"].abs().sort_values(ascending=False).index
    ).head(12)

    # Growth label
    if pred_reg >= 5:
        label = "🚀 Strong Growth"
    elif pred_reg >= 2:
        label = "📈 Moderate Growth"
    elif pred_reg >= 0:
        label = "⚠️ Low Growth"
    else:
        label = "📉 Contraction"

    # Class threshold labels
    cls_thresholds = {
        "Positive": "Growth > 3%",
        "Low":      "Growth 0–3%",
        "Negative": "Growth < 0%",
    }
    cls_icon = "🟢" if cls_label == "Positive" else (
        "🔴" if cls_label == "Negative" else "🟡"
    )

    # ── Results panel ─────────────────────────────────────────────────────────
    with result_box.container():
        if pred_reg >= 0:
            st.success(f"## Predicted GDP Growth: **+{pred_reg:.2f}%**\n{label}")
        else:
            st.error(f"## Predicted GDP Growth: **{pred_reg:.2f}%**\n{label}")

        st.info(
            f"**Growth Class (Logistic Regression):** {cls_icon} {cls_label} "
            f"({cls_thresholds[cls_label]}) — confidence {cls_conf:.0f}%"
        )

        # Model accuracy metrics shown alongside every prediction
        m1, m2, m3 = st.columns(3)
        m1.metric(
            label="Model Directional Accuracy",
            value="92.1%",
            delta="339 of 368 correct",
            help="Ridge Regression — GroupKFold CV (k=5) across all 16 ECOWAS countries"
        )
        m2.metric(
            label="2024 Out-of-Sample Accuracy",
            value="16/16 (100%)",
            delta="MAE = 0.98 pp",
            help="Model correctly predicted growth direction for all 16 countries in 2024"
        )
        m3.metric(
            label="Panel RMSE",
            value="3.76 pp",
            delta="vs baseline 4.01 pp",
            help="Root Mean Squared Error — Ridge beats the mean predictor baseline"
        )

        # Explain disagreement near class boundaries
        reg_implied = (
            "Positive" if pred_reg > 3 else
            ("Low" if pred_reg >= 0 else "Negative")
        )
        if reg_implied != cls_label:
            st.caption(
                f"ℹ️ Note: Ridge predicts {pred_reg:.2f}% ('{reg_implied}' by threshold) "
                f"while Logistic predicts '{cls_label}' with {cls_conf:.0f}% confidence. "
                f"This is expected near class boundaries (0% or 3%). "
                f"The Ridge value is the primary result."
            )

    # ── SHAP waterfall ────────────────────────────────────────────────────────
    st.markdown("#### 🔍 What drove this prediction? (Analytical SHAP)")
    st.caption(
        f"Baseline: {ridge_model.intercept_:.2f}%  |  "
        f"SHAP sum: {shap_vals.sum():+.2f}  |  "
        f"Prediction: {pred_reg:.2f}%  |  "
        f"Green = pulling growth UP vs panel average  |  "
        f"Red = pulling growth DOWN vs panel average.  "
        f"Note: a red bar does not mean the variable is bad — it means this "
        f"country is currently below the panel mean for that feature "
        f"(e.g. CPIA red = governance below ECOWAS average, not that "
        f"governance hurts growth)."
    )

    fig_shap = go.Figure(go.Bar(
        x=shap_top["SHAP"].values[::-1],
        y=shap_top["Feature"].values[::-1],
        orientation="h",
        marker_color=[
            "#27AE60" if v > 0 else "#E74C3C"
            for v in shap_top["SHAP"].values[::-1]
        ],
        text=[f"{v:+.3f}" for v in shap_top["SHAP"].values[::-1]],
        textposition="outside",
    ))
    fig_shap.update_layout(
        xaxis_title="SHAP Contribution (percentage points)",
        height=420,
        margin=dict(l=10, r=80, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
    )
    st.plotly_chart(fig_shap, use_container_width=True)

    # ── Historical context ────────────────────────────────────────────────────
    st.divider()
    if df_panel is not None:
        hist = df_panel[df_panel["Country"] == country].sort_values("Year")
        if not hist.empty:
            st.markdown(
                f"#### 📅 {country} GDP Growth — Historical (2000–2024) "
                "with Your Scenario Prediction"
            )
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Bar(
                x=hist["Year"].tolist(),
                y=hist["GDP_Growth_pct"].tolist(),
                name="Historical GDP Growth",
                marker_color=[
                    "#27AE60" if v >= 0 else "#E74C3C"
                    for v in hist["GDP_Growth_pct"]
                ],
                opacity=0.85,
            ))
            fig_hist.add_trace(go.Scatter(
                x=[2025],
                y=[pred_reg],
                mode="markers",
                marker=dict(symbol="star", size=16, color="#F1C40F"),
                name=f"Your scenario ({pred_reg:+.1f}%)",
            ))
            fig_hist.update_layout(
                xaxis_title="Year",
                yaxis_title="GDP Growth Rate (%)",
                height=320,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Model comparison ──────────────────────────────────────────────────────
    with st.expander("📊 Model Comparison — All Predictions for This Scenario"):
        try:
            rf_model = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
            gb_model = joblib.load(os.path.join(MODEL_DIR, "gb_model.pkl"))
            pred_rf  = rf_model.predict([x_raw])[0]
            pred_gb  = gb_model.predict([x_raw])[0]
            st.dataframe(
                pd.DataFrame({
                    "Model":        ["Ridge ★ (Primary)", "Random Forest", "Gradient Boosting"],
                    "Prediction":   [f"{pred_reg:+.2f}%", f"{pred_rf:+.2f}%", f"{pred_gb:+.2f}%"],
                    "Panel RMSE":   ["3.76 pp",  "3.94 pp",  "3.94 pp"],
                    "R²":           ["0.093",    "0.014",    "-0.000"],
                    "CV Dir Acc":   ["92.1%",    "—",        "—"],
                    "2024 OOS MAE": ["0.98 pp",  "—",        "—"],
                    "2024 Dir Acc": ["16/16",    "—",        "—"],
                }),
                hide_index=True,
                use_container_width=True,
            )
        except Exception:
            st.info(
                "Add rf_model.pkl and gb_model.pkl to the models/ folder "
                "to see full model comparison."
            )

    # ── 2024 Out-of-Sample Validation ─────────────────────────────────────────
    with st.expander("✅ 2024 Out-of-Sample Validation — All 16 ECOWAS Countries"):
        st.markdown("""
        | Country | Actual | Predicted | Error | Dir |
        |---|---|---|---|---|
        | Cape Verde | 4.50% | 4.39% | 0.11 pp | ✅ |
        | Mauritania | 4.50% | 4.37% | 0.13 pp | ✅ |
        | Guinea | 5.50% | 5.29% | 0.21 pp | ✅ |
        | Ghana | 5.70% | 5.41% | 0.29 pp | ✅ |
        | **Liberia ★** | **4.02%** | **3.70%** | **0.32 pp** | ✅ |
        | Nigeria | 3.40% | 3.83% | 0.43 pp | ✅ |
        | Sierra Leone | 4.10% | 4.67% | 0.57 pp | ✅ |
        | Mali | 4.80% | 4.00% | 0.80 pp | ✅ |
        | Guinea-Bissau | 4.80% | 3.90% | 0.90 pp | ✅ |
        | Togo | 6.10% | 5.11% | 0.99 pp | ✅ |
        | Cote d'Ivoire | 6.60% | 5.31% | 1.29 pp | ✅ |
        | Benin | 6.70% | 5.17% | 1.53 pp | ✅ |
        | Burkina Faso | 3.20% | 4.93% | 1.73 pp | ✅ |
        | Gambia | 5.90% | 4.12% | 1.78 pp | ✅ |
        | Senegal | 7.10% | 4.83% | 2.27 pp | ✅ |
        | Niger | 6.90% | 4.61% | 2.29 pp | ✅ |
        """)
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Directional Accuracy", "16/16 (100%)")
        v2.metric("Mean Absolute Error",  "0.98 pp")
        v3.metric("Within 2 pp",          "14/16 (87.5%)")
        v4.metric("Liberia Error",         "0.32 pp")
        st.caption(
            "★ Liberia = focal country. "
            "Senegal and Niger errors >2pp due to structural breaks "
            "(oil ramp-up / post-coup instability) not captured in training data."
        )

    # ── Policy implications ───────────────────────────────────────────────────
    with st.expander("💡 What do these results mean for policy?"):
        st.markdown(f"""
        Based on your scenario for **{country}**:

        - **Governance (CPIA = {cpia:.2f}):** {"Above" if cpia >= 3.25 else "Below"} ECOWAS
          panel mean (3.25). CPIA is the strongest modifiable predictor — coefficient +0.37.
          Each +0.5 point improvement adds approximately **+0.19 pp** to predicted growth.

        - **Last Year's Growth (lag1 = {gdp_lag1:.1f}%):** Growth persistence coefficient
          is +0.50. Strong prior-year growth is one of the most reliable signals of
          continued growth.

        - **Foreign Aid (ODA = {oda:.1f}% of GNI):**
          {"High dependency" if oda > 10 else "Moderate level"}.
          Rolling 3-year ODA (+0.20) outperforms single-year surges.
          Sustained, predictable aid flows matter more than volume spikes.

        - **Private Investment (FDI lag1 = {bl["FDI_l1"]:.1f}%):** Coefficient +0.26 —
          FDI lag-1 predicts growth more reliably than contemporaneous ODA.
          Improving the investment climate yields stronger returns than increasing
          aid volume.

        - **Exchange Rate ({fx:.0f} LCU/USD):**
          {"Elevated depreciation risk" if fx > 700 else "Relatively stable"}.
          Exchange rate depreciation suppresses growth through import cost and
          confidence channels.

        - **Inflation ({inflation:.1f}%):** Inflation lag-1 coefficient is −0.18.
          {"Contained — low inflationary drag." if inflation < 10
           else "High inflation compresses real incomes and investment returns."}
        """)

else:
    with result_box.container():
        st.warning(
            "Models not loaded. Place ridge_model.pkl, scaler.pkl, "
            "lr_classifier.pkl, label_encoder.pkl, and feature_names.json "
            "in the models/ folder."
        )

# ── Disclaimer ────────────────────────────────────────────────────────────────
st.divider()
st.warning(
    "⚠️ **Disclaimer:** All predictions generated by this tool are for "
    "**educational and analytical purposes only**. They do not constitute "
    "financial, economic, or policy advice and should not be used as the "
    "sole basis for any governmental or investment decision."
)
st.caption(
    "Beyond the Dollar — ECOWAS GDP Growth Predictor · "
    "DTSC 691 Applied Data Science · Eastern University · "
    "Lawrence S. Taylor · Data: World Bank WDI (CC BY 4.0) · "
    "Model: Ridge Regression, GroupKFold CV (k=5) · "
    "RMSE: 3.76 pp · Directional Accuracy: 92.1%"
)
