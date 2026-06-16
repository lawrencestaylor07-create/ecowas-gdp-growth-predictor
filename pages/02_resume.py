"""Page 2 — Résumé"""

import streamlit as st
import os

st.title("Résumé")
st.caption("Lawrence S. Taylor")

# ── LinkedIn badge & CV download ─────────────────────────────────────────────
st.markdown(
    "[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/lawrence-s-taylor-4390546a/)"
)

cv_path = os.path.join(os.path.dirname(__file__), "assets", "Lawrence_S_Taylor_CV_Final.pdf")
if os.path.exists(cv_path):
    with open(cv_path, "rb") as f:
        st.download_button(
            label="📄 Download My CV (PDF)",
            data=f,
            file_name="Lawrence_S_Taylor_CV_Final.pdf",
            mime="application/pdf",
        )
else:
    st.info("📄 CV download coming soon.")

st.divider()

st.info("""
Project Management, Public Financial Management (PFM),
Monitoring & Evaluation (M&E), Data Analytics, and Machine
Learning professional with over 17 years of experience
supporting World Bank-financed governance, education,
and public sector reform programs.
""")

col_main, col_side = st.columns([3, 1])

with col_main:

    # EDUCATION
    st.markdown("## 🎓 Education")

    with st.container(border=True):
        st.markdown("**Master of Science (M.S.) – Data Science**")
        st.markdown("Eastern University, USA · *Expected 2026*")
        st.markdown(
            "Capstone Project: Beyond the Dollar: Predicting Economic Growth in ECOWAS-An Explainable Machine Learning Approach "
        )

    with st.container(border=True):
        st.markdown("**Post Graduate Diploma – Data Science & Business Analytics**")
        st.markdown("University of Texas at Austin (Great Learning), USA · 2023")

    with st.container(border=True):
        st.markdown("**Master of Arts (M.A.) – Economics**")
        st.markdown("University of Manchester, United Kingdom · 2012")

    with st.container(border=True):
        st.markdown("**Master of Business Administration (MBA) – Finance**")
        st.markdown("University of Liberia · 2009")

    with st.container(border=True):
        st.markdown("**Bachelor of Science (B.Sc.) – Economics**")
        st.markdown("University of Liberia · 2006")

    # EXPERIENCE
    st.markdown("## 💼 Professional Experience")

    with st.container(border=True):
        st.markdown("**Project Implementation Consultant**")
        st.markdown("Governance Reforms and Accountability Transformation (GREAT) Project")
        st.markdown("*Ministry of Finance & Development Planning | Apr 2025 – Present*")
        st.markdown("""
        - Support implementation of a US$30 million World Bank-financed governance reform project.
        - Lead project monitoring, reporting, and performance analytics.
        - Support digital governance, accountability, and IFMIS reform initiatives.
        - Develop dashboards and analytical reports for project decision-making.
        """)

    with st.container(border=True):
        st.markdown("**Project Controls Specialist**")
        st.markdown("*Improving Results in Secondary Education (IRISE) Project | Jun 2022 – Apr 2025*")
        st.markdown("*Ministry of Education, Liberia | June 2022 – March 2025*")
        st.markdown("""
        - Managed implementation monitoring across nationwide education programs.
        - Tracked project milestones, procurement activities, and disbursement performance.
        - Produced implementation progress reports and KPI analyses.
        """)

    with st.container(border=True):
        st.markdown("**Project Manager**")
        st.markdown("*Public Financial Management Reform for Institutional Strengthening Project | Jun 2019 – May 2021*")
        st.markdown("""
        - Led implementation of public financial management reform initiatives.
        - Managed multi-agency coordination and project reporting.
        - Supported IFMIS, e-GP, and revenue administration modernization activities.
        """)

    with st.container(border=True):
        st.markdown("**Public Financial Management Specialist**")
        st.markdown("*Integrated Public Financial Management Reform Project | Nov 2012 – Jun 2019*")
        st.markdown("""
        - Supported PEFA assessments and public sector reform initiatives.
        - Led IFMIS rollout across government institutions.
        - Produced financial analysis and project performance reports.
        """)

    # PROJECTS
    st.markdown("## 🚀 Data Science Projects")

    with st.container(border=True):
        st.markdown("### Beyond the Dollar: GDP Growth Forecasting for ECOWAS Countries (2026)")
        st.markdown("""
        - Developed Random Forest, XGBoost, Ridge Regression, and ARIMA forecasting models.
        - Forecasted GDP growth across 16 ECOWAS member countries using panel data from 2000–2024.
        - Built an interactive Streamlit application for economic forecasting and scenario analysis.
        - Applied SHAP explainability techniques to interpret model predictions.
        """)

    with st.container(border=True):
        st.markdown("### Predicting Housing Prices Using Machine Learning (2025)")
        st.markdown("""
        - Developed predictive models for residential housing prices.
        - Conducted data cleaning, feature engineering, and model evaluation.
        - Applied regression techniques to identify key price drivers.
        - Generated insights to support real estate valuation decisions.
        """)

    # SKILLS
    st.markdown("## 🛠 Technical Skills")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Programming & Analytics**
        - Python
        - SQL
        - STATA
        - KNIME
        - Excel
        - Tableau
        - Streamlit
        """)

    with col2:
        st.markdown("""
        **Machine Learning & Forecasting**
        - Random Forest
        - XGBoost
        - Logistic Regression
        - Linear Regression
        - Neural Networks
        - ARIMA / SARIMA
        - Streamlit
        """)

with col_side:

    st.markdown("### Profile")

    st.info("""
    **Lawrence S. Taylor**

    Project Management

    Public Financial Management

    Monitoring & Evaluation

    Data Analytics

    Machine Learning
    """)

    st.divider()

    st.markdown("### Certifications")

    st.markdown("""
    - PRINCE2 Foundation
    - Association of Accounting Technicians (AAT)
    - PMI Member
    - LICPA Student Member
    """)

    st.divider()

    st.markdown("### Highlights")

    st.metric("Experience", "17 Years")
    st.metric("Projects Supported", "$107M+")
    st.metric("ECOWAS Countries", "16")
    st.metric("World Bank Projects", "Multiple")

    st.divider()

    st.markdown("### Core Areas")

    st.markdown("""
    - Project Management
    - Public Financial Management
    - Monitoring & Evaluation
    - Procurement Oversight
    - Data Analytics
    - Machine Learning
    """)

st.divider()

st.caption(
    "Lawrence S. Taylor | Project Management | Public Financial Management | Data Science"
)