"""Streamlit web app. OWNER: K.

Run from the repo root: streamlit run app/web_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src` is importable

import streamlit as st

from src.predict import predict_placeholder as predict  # TODO: switch to `from src.predict import predict`

DISCLAIMER = (
    "This tool flags advertisements for further checking based on patterns in past job ads. "
    "It cannot determine whether a real employer is trustworthy. Always verify independently."
)

st.title("Job Ad Risk Checker")
st.caption(DISCLAIMER)

ad_text = st.text_area("Paste a job advertisement", height=250)

if st.button("Check this ad"):
    if not ad_text.strip():
        st.warning("Please paste some text first.")
    else:
        prob, label, factors = predict(ad_text)
        # TODO: show risk score + label, colour by risk level (low / medium / high)
        # TODO: show top factors as a bar chart (red = raises risk, green = lowers risk)
        st.metric("Risk score", f"{prob:.0%}")
        st.write(label)
        st.write(factors)
