"""
Beyond the Dollar: Predicting Economic Growth in ECOWAS
DTSC 691 Capstone Project — Lawrence S. Taylor, Eastern University

Entry point for the Streamlit multi-page application.
Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Beyond the Dollar — ECOWAS Growth Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Navigation ────────────────────────────────────────────────────────────────
pg = st.navigation([
    st.Page("pages/01_homepage.py",  title="Home",              icon="🏠"),
    st.Page("pages/02_resume.py",    title="Résumé",            icon="📄"),
    st.Page("pages/03_projects.py",  title="Projects",          icon="🗂️"),
    st.Page("pages/04_predictor.py", title="Growth Predictor",  icon="📈"),
])
pg.run()
