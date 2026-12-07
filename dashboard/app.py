"""Dashboard over the stage 6 analytics (reports/analytics/*.csv).

Usage:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "reports" / "analytics"
BANDS = ["0-5 m", "5-10 m", "10-20 m", "20-50 m", "50-100 m"]

st.set_page_config(page_title="UAV obstacle detection", layout="wide")
st.title("UAV obstacle detection: DDOS flights")

if not (DATA / "nearest_per_frame.csv").exists():
    st.error("No analytics found. Run `python -m pipeline.s6_analytics` first.")
    st.stop()

per_class = pd.read_csv(DATA / "detections_per_class.csv")
bands = pd.read_csv(DATA / "distance_bands.csv")
nearest = pd.read_csv(DATA / "nearest_per_frame.csv")
risk = pd.read_csv(DATA / "risk_per_flight.csv")
gt = pd.read_csv(DATA / "validation_gt_vs_detected.csv")

frames_with_obstacle = nearest.nearest_distance_m.notna().sum()
tiles = st.columns(4)
tiles[0].metric("Flights", len(risk))
tiles[1].metric("Frames", len(nearest))
tiles[2].metric("Detections", int(per_class.detections.sum()))
tiles[3].metric("Median nearest obstacle", f"{nearest.nearest_distance_m.median():.1f} m")

left, right = st.columns(2)
with left:
    st.subheader("Detections per class")
    st.bar_chart(per_class, x="class_name", y="detections", x_label="", y_label="detections", sort=False)
with right:
    st.subheader("Detections by distance band")
    st.caption("Distance is the 10th percentile of depth inside the box.")
    pivot = bands.pivot(index="class_name", columns="band", values="detections").reindex(columns=BANDS).fillna(0).astype(int)
    st.dataframe(pivot.loc[per_class.class_name[per_class.class_name.isin(pivot.index)]], width="stretch")

st.subheader("Nearest obstacle along one flight")
nearest["flight_id"] = nearest.split + " / " + nearest.environment + " / " + nearest.flight.astype(str)
flight_id = st.selectbox("Flight", sorted(nearest.flight_id.unique()))
one = nearest[nearest.flight_id == flight_id]
st.line_chart(one, x="frame", y="nearest_distance_m", x_label="frame", y_label="nearest obstacle (m)")
st.dataframe(
    one[["frame", "nearest_class", "nearest_distance_m", "speed_ms", "seconds_to_reach"]],
    width="stretch", hide_index=True, height=240,
)

left, right = st.columns(2)
with left:
    st.subheader("Near-obstacle frames per flight")
    st.dataframe(risk, width="stretch", hide_index=True)
with right:
    st.subheader("Validation flights: ground truth vs detected boxes")
    st.dataframe(gt, width="stretch", hide_index=True)
