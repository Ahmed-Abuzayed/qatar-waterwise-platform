"""Qatar WaterWise dashboard. Start it with: streamlit run app/streamlit_app.py"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui.components import STYLE
from ui.theme import is_dark
from waterwise.config import configure_logging, get_settings
from waterwise.database import get_engine, is_ready

STATIC = Path(__file__).parent / "static"

st.set_page_config(
    page_title="Qatar WaterWise",
    page_icon=":material/water_drop:",
    layout="wide",
    menu_items={
        "About": "Qatar WaterWise is a decision-support prototype. All data of the demonstration district is simulated."
    },
)
configure_logging()
st.html(STYLE)
st.logo(STATIC / ("logo-dark.svg" if is_dark() else "logo-light.svg"), size="large")

if is_ready(get_engine(get_settings().database_url)):
    page = st.navigation(
        {
            "Monitor": [
                st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
                st.Page("views/site_map.py", title="Site map", icon=":material/map:"),
                st.Page("views/forecast.py", title="Forecast", icon=":material/show_chart:"),
                st.Page("views/alerts.py", title="Alerts", icon=":material/notifications:"),
            ],
            "Decide": [
                st.Page("views/savings.py", title="Savings", icon=":material/water_drop:"),
                st.Page("views/cooperation.py", title="Cooperation", icon=":material/handshake:"),
                st.Page("views/simulator.py", title="Simulator", icon=":material/tune:"),
            ],
            "More": [
                st.Page("views/learning.py", title="Learning agent", icon=":material/model_training:"),
                st.Page("views/upload.py", title="Upload data", icon=":material/upload_file:"),
                st.Page("views/method.py", title="Method and results", icon=":material/fact_check:"),
            ],
        }
    )
    with st.sidebar:
        st.caption(
            "**Simulated data.** This prototype supports decisions. It does not control any real equipment and is not an "
            "official utility system."
        )
else:
    page = st.navigation([st.Page("views/setup.py", title="Set up", icon=":material/database:")], position="hidden")
page.run()
