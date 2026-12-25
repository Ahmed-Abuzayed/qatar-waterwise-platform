"""First start: create the demonstration data and train the models."""

from __future__ import annotations

import streamlit as st

from ui.data import forget_service
from waterwise.config import get_settings
from waterwise.pipeline import initialize_database

st.space("small")
st.title("Welcome to Qatar WaterWise", anchor=False)
st.markdown(
    "The database is still empty. The button creates a simulated year for the demonstration district, runs the leak "
    "detection and trains the forecast models. This takes about one minute and needs no internet connection."
)
if st.button("Create the demonstration district", type="primary", icon=":material/play_arrow:"):
    bar = st.progress(0.0, "Starting ...")
    initialize_database(get_settings(), progress=lambda text, share: bar.progress(share, text))
    forget_service()
    st.rerun()
st.caption(
    "The same steps as commands: `python scripts/generate_demo_data.py`, then `python scripts/initialize_database.py`"
)
