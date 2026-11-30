"""Monitoring dashboard: a thin layer that lays out campaign_response.monitoring.dashboard.

Run from the repository root, where .streamlit/config.toml and params.yaml are:
    streamlit run streamlit_app/app.py
"""

import streamlit as st
import streamlit.components.v1 as components

from campaign_response.config import Settings
from campaign_response.data.schema import FEATURE_COLUMNS
from campaign_response.logging_setup import configure_logging
from campaign_response.monitoring.dashboard import Dashboard, DashboardError, drift_table
from campaign_response.monitoring.dashboard_main import build_dashboard
from campaign_response.simulation.traffic import MODES
from campaign_response.storage.prediction_store import MAX_WINDOW

SIMULATED_RECORDS = 200


@st.cache_resource
def dashboard() -> Dashboard:
    """Built once per server process: the MLflow client and the database pool are reused across page loads."""
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    return build_dashboard(settings)


st.set_page_config(page_title="Campaign response monitoring", layout="wide")
board = dashboard()
st.title("Campaign response monitoring")

st.header("Model versions")
try:
    st.dataframe(board.versions(), hide_index=True)
except DashboardError as error:
    st.error(str(error))

# Before the predictions, so the tables below already include the traffic a click just sent.
st.header("Simulate traffic")
for column, mode in zip(st.columns(len(MODES)), MODES, strict=True):
    if column.button(f"{mode} {SIMULATED_RECORDS}", width="stretch"):
        with st.spinner(f"Sending {SIMULATED_RECORDS} {mode} customers"):
            try:
                st.session_state["simulation"] = board.simulate(mode, SIMULATED_RECORDS)
            except DashboardError as error:
                st.error(str(error))
if "simulation" in st.session_state:
    st.code(st.session_state["simulation"], language=None)

st.header("Recent predictions")
limit = st.select_slider("Latest records", options=[100, 200, 500, 1000, 2000], value=500)
try:
    traffic = board.traffic(limit)
except DashboardError as error:
    st.error(str(error))
else:
    if traffic.empty:
        st.info("No predictions logged yet: simulate some traffic above.")
    else:
        st.line_chart(traffic.requests, x="time", y="responder rate")
        st.dataframe(traffic.records, hide_index=True)

st.header("Data drift")
window = st.number_input("Window (latest records)", min_value=1, max_value=MAX_WINDOW, value=200)
if st.button("Run drift check", type="primary"):
    with st.spinner("Comparing with the champion's training data"):
        try:
            st.session_state["drift"] = board.check_drift(int(window))
        except DashboardError as error:
            st.error(str(error))
check = st.session_state.get("drift")
if check is not None:
    left, middle, right = st.columns(3)
    left.metric("Reference", f"version {check.reference_version}", f"{check.n_reference} rows", delta_color="off")
    middle.metric("Drifted columns", f"{len(check.drifted_columns)} of {len(FEATURE_COLUMNS)}")
    right.metric("Retraining", "recommended" if check.retrain_recommended else "not needed")
    st.write(check.reason)
    if check.report_run_id is not None:
        st.caption(f"Report logged as MLflow run {check.report_run_id} (experiment campaign-response-monitoring)")
    st.dataframe(drift_table(check), hide_index=True)
    if check.html is not None:
        components.html(check.html, height=1200, scrolling=True)
