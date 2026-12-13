"""Streamlit dashboard for live sensor readings and failure alerts."""
import os
import time
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")
st.title("⚙️ Predictive Maintenance Dashboard")
st.caption("Synthetic live sensor stream • Random Forest failure prediction • 24-hour horizon")

try:
    latest_response = requests.get(f"{API_URL}/latest", timeout=3)
    latest_response.raise_for_status()
    latest = latest_response.json()
    history_response = requests.get(f"{API_URL}/history", timeout=3)
    history_response.raise_for_status()
    history = history_response.json()

    if "failure_probability" not in latest:
        st.info("Waiting for the sensor stream to produce its first prediction...")
        st.stop()

    probability = latest["failure_probability"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Failure probability", f"{probability:.1%}")
    col2.metric("Alert threshold", "70%")
    col3.metric("System status", "⚠️ ALERT" if latest["alert"] else "✅ NORMAL")

    if latest["alert"]:
        st.error("Predicted failure risk is above the alert threshold. Schedule an inspection.")
    else:
        st.success("Predicted failure risk is currently below the alert threshold.")

    st.subheader("Live sensor values")
    sensor_cols = st.columns(5)
    sensors = [
        ("Temperature", "temperature", "°C"),
        ("Vibration", "vibration", "mm/s"),
        ("Pressure", "pressure", "kPa"),
        ("Motor speed", "rpm", "RPM"),
        ("Current", "current", "A")
    ]
    for col, (label, key, unit) in zip(sensor_cols, sensors):
        col.metric(label, f"{latest[key]:.2f} {unit}")

    st.subheader("Recent sensor and risk trends")
    if history:
        frame = pd.DataFrame(history)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.set_index("timestamp")
        st.line_chart(frame[["temperature", "vibration", "pressure", "rpm", "current"]])
        st.line_chart(frame[["failure_probability"]])
        st.subheader("Recent alerts")
        alerts = frame[frame["alert"] == True]
        if len(alerts):
            st.dataframe(alerts[["failure_probability", "temperature", "vibration", "pressure", "rpm", "current"]].tail(20))
        else:
            st.write("No threshold alerts in the displayed history.")
    st.caption(f"Last update: {latest.get('timestamp', 'unknown')} • Refreshing every 3 seconds")
    time.sleep(3)
    st.rerun()
except requests.RequestException as exc:
    st.warning(f"Cannot connect to prediction API at {API_URL}. Start the services with Docker Compose. Details: {exc}")
