import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import os

from streamlit_config import configure_page, load_custom_css

configure_page()
load_custom_css()

# Dashboard Title
st.title("🔍 Anomaly Detection Dashboard")

# --- Data Loading ---
# Loads anomaly data using AnomalyDataLoader
from data_loader import AnomalyDataLoader

@st.cache_data
def load_anomaly_data():
    loader = AnomalyDataLoader()
    df = loader.load_recent_anomalies(hours=24)

    if df.empty:
        st.warning("No recent anomalies found in the last 24 hours.")
    else:
        df['is_anomaly'] = True
        df['zone_id'] = df.get('zone', df.get('zone_id', 'Unknown'))
    return df

# Load data for the dashboard
df = load_anomaly_data()

# --- Sidebar: Zone Selection ---
# Allows users to filter data by anomaly zones
if not df.empty and 'zone_id' in df.columns:
    all_unique_zones = sorted(df['zone_id'].unique().tolist())
    selected_zones = st.sidebar.multiselect(
        "Select Zones",
        options=all_unique_zones,
        default=all_unique_zones
    )
else:
    selected_zones = []

# --- Metrics Display ---
# Shows key statistics at the top of the dashboard
col1, col2, col3, col4 = st.columns(4)

with col1:
    total_anomalies = df['is_anomaly'].sum() if not df.empty and 'is_anomaly' in df.columns else 0
    st.metric("Total Anomalies", total_anomalies)

with col2:
    avg_score = df['anomaly_score'].mean() if not df.empty and 'anomaly_score' in df.columns else 0.0
    st.metric("Avg Anomaly Score", f"{avg_score:.3f}")

with col3:
    active_zones = df['zone_id'].nunique() if not df.empty and 'zone_id' in df.columns else 0
    st.metric("Active Zones", active_zones)

with col4:
    last_update = datetime.now().strftime("%H:%M:%S")
    st.metric("Last Update", last_update)

# --- Charts Section ---
# Displays anomaly timeline and zone statistics charts
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Anomaly Timeline")
    if not df.empty and 'timestamp' in df.columns and 'anomaly_score' in df.columns and 'zone_id' in df.columns:
        fig = px.line(df, x='timestamp', y='anomaly_score', color='zone_id', title="Anomaly Scores Over Time")
        if 'is_anomaly' in df.columns:
            anomalies = df[df['is_anomaly'] == True]
            if not anomalies.empty:
                fig.add_scatter(x=anomalies['timestamp'], y=anomalies['anomaly_score'],
                                mode='markers', marker=dict(color='red', size=8), name='Detected Anomalies')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No anomaly data available for timeline plot. Run the video processing script to generate data.")

with col2:
    st.subheader("Zone Statistics")
    if not df.empty and 'zone_id' in df.columns and 'is_anomaly' in df.columns:
        zone_stats = df.groupby('zone_id')['is_anomaly'].sum().reset_index()
        if not zone_stats.empty:
            fig_pie = px.pie(zone_stats, values='is_anomaly', names='zone_id', title="Anomalies by Zone")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No zone anomaly data available for pie chart.")
    else:
        st.info("No anomaly data available for zone statistics.")

# --- Processed Video Playback ---
# Displays the last processed video
st.subheader("Last Processed Video Playback")

# Path to the FFmpeg re-encoded video file
processed_video_path = "output_video_compatible.mp4" # <--- UPDATED PATH HERE

if os.path.exists(processed_video_path):
    try:
        st.video(processed_video_path)
        st.caption(f"Playback of: {processed_video_path} (Anomalies detected and annotated)")
    except Exception as e:
        st.error(f"Error loading video: {e}")
else:
    st.info(f"No processed video '{processed_video_path}' found.")
    st.info(f"To generate one: 1. Run FFmpeg: `ffmpeg -i last_processed_video.mp4 -vcodec libx264 -acodec aac -strict experimental -b:v 2M {processed_video_path}`. 2. Then run `python main.py --source <your_video_file.mp4>`.")

# --- Recent Anomalies Table ---
# Displays a table of the most recent anomalies
st.subheader("Recent Anomalies")
if not df.empty and 'is_anomaly' in df.columns and 'timestamp' in df.columns and \
   'zone_id' in df.columns and 'anomaly_score' in df.columns and 'confidence' in df.columns:

    if selected_zones:
        filtered_df_for_table = df[df['zone_id'].isin(selected_zones)].copy()
    else:
        filtered_df_for_table = pd.DataFrame()

    if 'timestamp' in filtered_df_for_table.columns:
        filtered_df_for_table['timestamp'] = pd.to_datetime(filtered_df_for_table['timestamp'])

    recent_anomalies = filtered_df_for_table[filtered_df_for_table['is_anomaly'] == True] \
                        .sort_values(by='timestamp', ascending=False) \
                        .head(40)

    if not recent_anomalies.empty:
        st.dataframe(recent_anomalies[['timestamp', 'zone_id', 'anomaly_score', 'confidence']],
                     use_container_width=True)
    else:
        st.info("No recent anomalies to display in the table for the selected zones.")
else:
    st.info("No anomaly data available for recent anomalies table.")

# --- Sidebar: Settings & Refresh ---
# General dashboard settings and refresh button
with st.sidebar:
    st.subheader("Settings")
    anomaly_threshold = st.slider("Anomaly Threshold", 0.0, 1.0, 0.7)
    refresh_rate = st.selectbox("Refresh Rate", [1, 5, 10, 30], index=2)

    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.subheader("Zone Configuration")
    # 'Select Zones' multiselect appears here visually as defined earlier.