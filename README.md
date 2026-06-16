# Beyond the Dollar: ECOWAS GDP Growth Predictor

**DTSC 691 Applied Data Science — Capstone Project**
**Student:** Lawrence S. Taylor | **Institution:** Eastern University | **Focal Country:** Republic of Liberia

---

## What This App Does

An interactive Streamlit web application that deploys a trained Ridge Regression model to predict
annual GDP growth for all 16 ECOWAS West African economies. The application makes machine learning
growth forecasting accessible to non-technical policymakers through plain-language explanations,
real-time SHAP interpretability, and historical comparison charts.

**Headline result:** 91.8% directional accuracy — the model correctly predicts whether GDP growth
will be positive or negative in 9 out of 10 cross-validated observations.

---

## Quick Start (Local)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**. Default country: Liberia.

---

## File Structure

```
streamlit_app/
├── app.py                          # Main entry point — defines navigation
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── pages/
│   ├── 01_homepage.py              # Page 1: Biographical introduction
│   ├── 02_resume.py                # Page 2: Education, experience, skills
│   ├── 03_projects.py              # Page 3: Portfolio of coursework
│   └── 04_predictor.py             # Page 4: Live ECOWAS Growth Predictor
└── models/
    ├── ridge_model.pkl             # Primary model (Ridge, alpha=200)
    ├── rf_model.pkl                # Random Forest benchmark
    ├── gb_model.pkl                # Gradient Boosting comparison
    ├── lr_classifier.pkl           # Logistic Regression (3-class)
    ├── scaler.pkl                  # StandardScaler (fitted on training data)
    ├── label_encoder.pkl           # LabelEncoder for growth class
    ├── feature_names.json          # Ordered list of 42 feature names
    ├── country_baselines.json      # 2023 baseline values per country
    └── ecowas_panel_modeling.csv   # 368-row modelling dataset
```

---

## Four Pages

| Page | Content |
|------|---------|
| **Home** | Personal introduction, Liberia context, career aspirations, project overview |
| **Résumé** | Education, work experience, technical skills with progress bars, certifications |
| **Projects** | Portfolio cards for all DTSC 691 coursework (private repositories) |
| **Growth Predictor** | Live Ridge prediction, SHAP force plot, historical chart, model comparison |

---

## Growth Predictor — How It Works

1. **Select a country** from the 16 ECOWAS members (defaults to Liberia)
2. **Adjust 7 sliders** — the country's 2023 baseline values load automatically:
   - Foreign Aid Intensity (ODA % of GNI)
   - Foreign Direct Investment (% of GDP)
   - Remittances (% of GDP)
   - Governance Quality Score (CPIA 1–6)
   - Exchange Rate (local currency per USD)
   - Consumer Inflation Rate (%)
   - External Debt (% of GNI)
3. **Results update instantly** — no rerun needed:
   - Predicted GDP growth rate (colour-coded green/amber/red)
   - Growth class badge from Logistic Regression classifier
   - Analytical SHAP force plot (coefficient × standardised feature value)
   - Historical overlay chart with your scenario as a star marker
   - Model comparison table (Ridge, RF, GB)

---

## Model Performance

| Model | RMSE (pp) | R² | Directional Accuracy |
|-------|-----------|-----|---------------------|
| Baseline (mean) | 4.012 | — | — |
| **Ridge Regression ★** | **3.760** | **0.093** | **91.8%** |
| Random Forest | 3.944 | 0.014 | — |
| Gradient Boosting | 3.943 | −0.000 | — |

All metrics from GroupKFold cross-validation (k=5, grouped by country) on 368 observations.
★ Ridge selected as primary model for best RMSE and interpretable coefficients.

---

## Key Finding

ODA-growth cross-country correlation: **r = −0.141, p = 0.602 (NOT significant)**.
Aid volume alone does not predict GDP growth across ECOWAS.

Top predictors from Ridge analytical SHAP:
1. Structural break dummies (civil war, Ebola, COVID) — largest coefficients
2. CPIA governance score (+0.37) — strongest positive modifiable predictor
3. GDP growth lag-1 (+0.50) — growth persistence
4. FDI lag-1 (+0.26) — private investment predicts growth more than ODA

---

## Dataset

**Source:** World Bank WDI — data.worldbank.org (CC BY 4.0)
**Panel:** 16 ECOWAS countries × 25 years (2000–2024) = 400 observations
**After feature engineering:** 368 rows × 42 features

---

## Dependencies

- Python 3.10+
- streamlit ≥ 1.32
- scikit-learn ≥ 1.3
- pandas, numpy, plotly, joblib, scipy

See `requirements.txt` for exact versions.
