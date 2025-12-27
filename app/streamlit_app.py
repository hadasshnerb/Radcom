from __future__ import annotations

import io
import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("INFERENCE_URL", "http://api:8000")

st.set_page_config(page_title="Encrypted Traffic Inference", layout="centered")
st.title("Radcom – Encrypted Traffic Inference")

health = requests.get(f"{API_URL}/health").json()
if not health.get("ok", False):
    st.warning(f"API not ready. Missing models: {health.get('missing')}")
else:
    st.success(f"API ready. Loaded: {health.get('loaded')}")    

task = st.selectbox("Task", ["app", "att"], index=0)
uploaded = st.file_uploader("Upload validation CSV (without labels)", type=["csv"])

st.caption("Output CSV will include a 'prediction' column.")

if uploaded is not None:
    raw = uploaded.getvalue()
    st.write(f"File size: {len(raw)/1024:.1f} KB")

    if st.button("Run inference"):
        with st.spinner("Predicting..."):
            files = {"file": (uploaded.name, raw, "text/csv")}
            # Both app and att now use XGBoost, so they should be fast
            timeout_seconds = 600  # 10 minutes should be enough for both tasks
            r = requests.post(f"{API_URL}/predict_file", params={"task": task}, files=files, timeout=timeout_seconds)
        
        if r.status_code != 200:
            st.error(f"Error {r.status_code}: {r.text}")
        else:
            payload = r.json()
            csv_text = payload["csv"]
            df_out = pd.read_csv(io.StringIO(csv_text))
            st.success(f"Done. Rows: {payload['rows']}")
            st.dataframe(df_out.head(20), use_container_width=True)

            out_name = "validation_with_prediction.csv"
            st.download_button(
                label="Download CSV with predictions",
                data=csv_text.encode("utf-8"),
                file_name=out_name,
                mime="text/csv",
            )
