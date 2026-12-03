import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0")

st.set_page_config(
    page_title="Cold-Chain Spoilage Auditor",
    page_icon="🍎",
    layout="wide",
)

st.title("🍎 Automated Cold-Chain & Perishable Spoilage Auditor")
st.caption("Real-Time Edge YOLOv11 Vision + IoT Telemetry + Multimodal AI Logistics Engine")

col_btn, col_info = st.columns([1, 5])
with col_btn:
    if st.button("🔄 Refresh Audits"):
        st.rerun()
with col_info:
    st.info("Run FastAPI (`uvicorn backend.main:app --reload`) and Edge Monitor (`python edge_vision/detector.py`) to stream live incidents.")

try:
    response = requests.get(API_URL, params={"limit": 50}, timeout=5)
    response.raise_for_status()
    audits = response.json()
except requests.exceptions.RequestException as err:
    st.warning(f"Backend API offline ({err}). Start FastAPI first in another terminal.")
    st.stop()

if not audits:
    st.success("System Online — No spoilage anomalies detected yet! Hold produce up to your camera to trigger an audit.")
    st.stop()

df = pd.DataFrame(audits)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Spoilage Alerts", len(df))
m2.metric("Avg Severity Score", f"{df['severity_score'].mean():.1f} / 10")
m3.metric("Avg Shelf-Life Left", f"{df['days_remaining'].mean():.1f} days")
m4.metric("Latest Truck Temp", f"{df.iloc[0]['temp_c']} °C")

st.divider()

latest = audits[0]
st.subheader(f"🚨 Latest Incident #{latest['id']} — Zone: {latest['zone_id']}")

left_col, right_col = st.columns([1, 1.4])

with left_col:
    img_path = Path(latest["image_path"])
    if img_path.exists():
        st.image(str(img_path), caption=f"Captured at {latest['timestamp']}", use_container_width=True)
    else:
        st.warning("Snapshot image file not found on disk.")

with right_col:
    st.markdown(f"### Recommended Action:\n> **{latest['recommended_action']}**")
    st.write(f"**Root Cause Analysis:** {latest['root_cause_analysis']}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Fresh vs. Rotten", f"{latest['fresh_count']} / {latest['rotten_count']}")
    c2.metric("Contagion Risk", latest["contagion_risk"])
    c3.metric("Ethylene Gas", f"{latest['ethylene_ppm']} ppm")

st.divider()

st.subheader("📋 Historical Audit Log")
display_cols = [
    "id", "timestamp", "zone_id", "fresh_count", "rotten_count",
    "defect_ratio", "temp_c", "severity_score", "days_remaining",
    "contagion_risk", "recommended_action"
]
st.dataframe(df[display_cols], use_container_width=True)
