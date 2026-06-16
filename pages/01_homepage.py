import streamlit as st
import os

st.title("Lawrence S. Taylor")

st.markdown(
    "### Project Management | Public Financial Management | Data Science | Republic of Liberia"
)

# ── LinkedIn & GitHub links ──────────────────────────────────────────────────
st.markdown(
    "[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/lawrence-s-taylor-4390546a/)"
)

st.markdown("""
🎓 **M.A. Economics** — The University of Manchester, United Kingdom

🎓 **MBA Finance** — University of Liberia

🎓 **M.S. Data Science (Expected 2026)** — Eastern University, USA
""")

# ── Downloadable PDF CV ──────────────────────────────────────────────────────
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

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("## About Me")

    st.markdown("""
I am a Data Science graduate student at **Eastern University** and a public financial management
professional with more than 17 years of experience supporting governance reform, public financial
management modernization, project implementation, monitoring and evaluation, and donor-funded
development programs.

Throughout my career, I have contributed to the implementation of major World Bank-financed
projects in governance, education, digital transformation, and public financial management. My
academic journey in data science reflects a commitment to combining analytical methods, machine
learning, and economic policy analysis to solve real-world development challenges.

One question has consistently motivated my work:

> **Does foreign aid actually drive economic growth, or do other economic and institutional factors matter more?**

This question inspired my capstone project, which examines GDP growth forecasting across ECOWAS
countries using explainable machine learning techniques. By integrating economics, public policy,
and artificial intelligence, I aim to develop practical tools that support evidence-based policymaking.
""")

    st.markdown("## Career Aspirations")

    st.markdown("""
My professional objective is to leverage the intersection of **data science, machine learning, and
economic policy analysis** to support evidence-based decision-making across Africa. Drawing on
extensive experience in public financial management, governance reform, and development programs,
I am particularly interested in applying predictive analytics and explainable machine learning to
strengthen economic planning, fiscal governance, and public sector performance.

I aspire to collaborate with governments, central banks, international financial institutions, and
development partners to develop data-driven solutions that enhance economic resilience,
accountability, and sustainable growth throughout the ECOWAS region and beyond.
""")

    st.markdown("## Professional Interests")

    st.markdown("""
* Explainable Machine Learning (XAI)
* Economic Growth Forecasting
* Public Financial Management (PFM)
* Governance Reform
* Monitoring & Evaluation (M&E)
* Aid Effectiveness
* Macroeconomic Analysis
* Panel Data Modeling
* Digital Governance
* Evidence-Based Policymaking
""")

with col2:
    st.markdown("### Project at a Glance")

    st.metric("ECOWAS Countries", "16")
    st.metric("Years of Data", "2000–2024")
    st.metric("Observations", "400+")
    st.metric("Features", "42")
    st.metric("Directional Accuracy", "92.1%")
    st.metric("RMSE", "3.76 pp")
    st.metric("2024 Out-of-Sample MAE", "0.98 pp")
    st.metric("2024 Dir. Accuracy", "16/16 (100%)")

    st.divider()

    st.markdown("""
### Academic Information

**Institution**
Eastern University

**Program**
M.S. Data Science

**Course**
DTSC 691 Applied Data Science Capstone

**Focal Country**
Liberia

**Data Source**
World Bank World Development Indicators
""")

    st.divider()

    st.markdown("""
### Professional Highlights

✅ 17+ Years Experience

✅ US$107M+ Projects Supported

✅ Multiple World Bank Projects

✅ IFMIS Implementation Specialist

✅ PFM & Governance Reform Expert
""")

st.divider()

st.markdown("## Why This Project")

c1, c2, c3 = st.columns(3)

with c1:
    st.info("""
**The Problem**

Policymakers often lack practical and interpretable tools for forecasting economic growth
using variables they can directly observe and influence.
""")

with c2:
    st.warning("""
**The Insight**

Foreign aid alone does not reliably predict GDP growth. Governance, investment, and
macroeconomic fundamentals often play a more significant role.
""")

with c3:
    st.success("""
**The Solution**

An explainable machine learning forecasting framework deployed through Streamlit to
support economic planning and policy analysis.
""")

st.divider()

# ── Educational disclaimer ───────────────────────────────────────────────────
st.warning(
    "⚠️ **Disclaimer:** All forecasts, predictions, and analytical outputs presented in this "
    "application are intended solely for **educational and academic research purposes**. "
    "They do not constitute financial, economic, or policy advice and should not be used as "
    "the sole basis for any governmental or investment decision."
)

st.caption(
    "DTSC 691 Applied Data Science Capstone | Eastern University | Lawrence S. Taylor"
)
