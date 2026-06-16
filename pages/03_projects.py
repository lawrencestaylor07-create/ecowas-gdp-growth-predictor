"""Page 3 — General Projects Portfolio"""

import streamlit as st

st.title("Projects")
st.markdown(
    "A selection of data science projects completed during the DTSC 691 programme. "
    "All coursework repositories are **private** — no public assignment solutions."
)
st.divider()

# ── Capstone (featured) ───────────────────────────────────────────────────────
st.markdown("### 🌟 Capstone Project (Featured)")

with st.container(border=True):
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("## Beyond the Dollar")
        st.markdown(
            "**Predicting Economic Growth in ECOWAS — An Explainable Machine Learning Approach**"
        )
        st.markdown("""
        Built a complete ML pipeline to predict annual GDP growth across all 16 ECOWAS West African
        economies using macroeconomic and institutional indicators from the World Bank WDI database.
        Republic of Liberia serves as the focal policy case.
        """)
        st.markdown("**Key finding:** Aid volume alone does not predict growth (r = −0.14, p = 0.60). "
                    "Governance quality and private investment are the dominant predictors.")
    with col2:
        st.metric("Directional Accuracy", "92.1%")
        st.metric("Panel RMSE", "3.76 pp")
        st.metric("Countries", "16")
        st.metric("Features", "42")
        st.metric("2024 OOS Dir. Acc.", "16/16 (100%)")
        st.metric("2024 OOS MAE", "0.98 pp")

    st.markdown("")
    tech_stack = ["Python", "Scikit-Learn", "Ridge Regression", "Random Forest",
                  "Streamlit", "Pandas", "Plotly", "World Bank WDI", "GroupKFold CV",
                  "SHAP", "joblib"]
    st.markdown("**Stack:** " + " · ".join([f"`{t}`" for t in tech_stack]))

st.divider()

# ── Other projects ────────────────────────────────────────────────────────────
st.markdown("### Other DTSC 691 Projects")

projects = [
    {
        "title": "Classification Metrics Deep Dive",
        "description": (
            "Comprehensive analysis of classification performance metrics including "
            "precision, recall, F1-score, ROC-AUC, and confusion matrices. Applied to "
            "a multi-class imbalanced dataset with class_weight='balanced' and "
            "Macro F1 as the primary evaluation metric."
        ),
        "stack": ["Python", "Scikit-Learn", "Matplotlib", "Seaborn"],
        "topic": "Classification · Metrics",
        "status": "Complete",
    },
    {
        "title": "Ridge Regression Analysis",
        "description": (
            "In-depth exploration of L2 regularisation and Ridge Regression applied to "
            "a real-world dataset. Covers hyperparameter tuning with GridSearchCV, "
            "standardisation requirements, coefficient interpretation, and comparison "
            "with OLS regression."
        ),
        "stack": ["Python", "Scikit-Learn", "NumPy", "Matplotlib"],
        "topic": "Regression · Regularisation",
        "status": "Complete",
    },
    {
        "title": "Exploratory Data Analysis — ECOWAS Panel",
        "description": (
            "Comprehensive EDA on the 400-row ECOWAS panel dataset. Includes missing "
            "data heatmaps, distribution analysis, log transformation demonstration, "
            "Pearson/Spearman correlation heatmaps, VIF analysis, lagged correlations, "
            "ADF stationarity testing, and ACF/PACF plots. All figures produced from "
            "actual World Bank WDI data."
        ),
        "stack": ["Python", "Pandas", "Matplotlib", "Seaborn", "SciPy", "NumPy"],
        "topic": "EDA · Time Series · Panel Data",
        "status": "Complete",
    },
    {
        "title": "Feature Engineering — Macroeconomic Panel",
        "description": (
            "End-to-end feature engineering pipeline constructing 42 features from 12 "
            "raw variables: country fixed effects, lag features (t-1, t-2), rolling means, "
            "aid dominance ratio, structural break dummies, and log transformations. "
            "All design choices grounded in development economics theory."
        ),
        "stack": ["Python", "Pandas", "NumPy", "Scikit-Learn"],
        "topic": "Feature Engineering · Panel Data",
        "status": "Complete",
    },
]

for proj in projects:
    with st.container(border=True):
        col_t, col_s = st.columns([4, 1])
        with col_t:
            st.markdown(f"### {proj['title']}")
            st.markdown(f"*{proj['topic']}*")
        with col_s:
            st.success(proj["status"])

        st.markdown(proj["description"])
        st.markdown("**Stack:** " + " · ".join([f"`{t}`" for t in proj["stack"]]))
        st.markdown("🔒 *Private repository — available for mentor review on request*")
        st.markdown("")

st.divider()
st.info(
    "📌 All coursework repositories are private in compliance with DTSC 691 academic "
    "integrity requirements. Repository links are available to the course mentor on request."
)
st.caption("Lawrence S. Taylor · Eastern University · DTSC 691 Applied Data Science")
