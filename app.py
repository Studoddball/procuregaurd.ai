"""ProcureGuard AI - entry point.   Run:  streamlit run app.py

Defines page config, the global theme CSS, sidebar navigation and the two global controls
(active model for dashboard pages, data scope). Pages live in pages/.
"""
import streamlit as st

from models.registry import model_label
from utils.config import APP_SUBTITLE, APP_TITLE, SCOPES
from utils.data_access import available_prediction_keys
from utils.ui import inject_css

st.set_page_config(page_title=APP_TITLE, page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

PAGES = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True, url_path="overview"),
    st.Page("pages/message_analysis.py", title="Message Analysis", icon=":material/manage_search:", url_path="analysis"),
    st.Page("pages/classification.py", title="Commitment Classification", icon=":material/fact_check:", url_path="classification"),
    st.Page("pages/risk_analytics.py", title="Risk Analytics", icon=":material/monitoring:", url_path="risk"),
    st.Page("pages/model_performance.py", title="Model Performance", icon=":material/science:", url_path="performance"),
    st.Page("pages/recommendations.py", title="Recommendations", icon=":material/task_alt:", url_path="recommendations"),
]
pg = st.navigation(PAGES)

with st.sidebar:
    st.markdown(f"### 🛡️ {APP_TITLE}")
    st.caption(APP_SUBTITLE)
    st.divider()
    keys = available_prediction_keys()
    if keys:
        st.selectbox("Model used for dashboards", keys, key="active_model", format_func=model_label,
                     help="Dashboard pages show this model's saved predictions. "
                          "Message Analysis lets you pick a model separately.")
        st.radio("Data scope", SCOPES, key="scope",
                 help="'Held-out test split' hides messages the TF-IDF / transformer models were trained on.")
    else:
        st.warning("No predictions found yet. See README → Reproduce results.")
    st.divider()
    st.caption("Academic NLP project · IIM Jammu · MBA (AI & Business Analytics). "
               "All data are synthetic. Decision support only.")

pg.run()
