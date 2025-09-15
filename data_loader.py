import json
import pandas as pd
import cv2
from datetime import datetime, timedelta
import os
import streamlit as st

class AnomalyDataLoader:
    def __init__(self, config_path="config.json"):
        self.config_path = config_path
        self.config = {} # Initialize to empty dict
        self.load_config() # Load config at init

    def load_config(self):
        """Load configuration from your config.json"""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    self.config = json.load(f)
            else:
                st.warning(f"Config file not found at {self.config_path}. Using default settings.")
                self.config = {} # Ensure config is dict even if file not found
        except json.JSONDecodeError as e:
            st.error(f"Error decoding config.json: {e}. Please check its format.")
            self.config = {}
        except Exception as e:
            st.error(f"An unexpected error occurred loading config.json: {e}")
            self.config = {}

    def get_camera_frame(self, camera_id):
        """Get current frame from camera (Note: Streamlit doesn't directly support live CV2 streams easily)"""
        # This function might not be directly usable in Streamlit's static rendering model
        # unless you use a separate thread/process for video capture and pass frames.
        # For a dashboard, you usually connect to a stream URL or use a saved image/video.
        # Keeping it for completeness but be aware of Streamlit's limitations for live video.
        try:
            cap = cv2.VideoCapture(camera_id)
            if not cap.isOpened():
                st.error(f"Could not open camera/video source: {camera_id}")
                return None
            ret, frame = cap.read()
            cap.release()
            return frame if ret else None
        except Exception as e:
            st.error(f"Error getting camera frame: {e}")
            return None

    def load_recent_anomalies(self, hours=24):
        """Load anomalies from anomaly_results.json for the last `hours` hours."""
        file_path = "anomaly_results.json"
        
        # 1. Check if file exists and is not empty before trying to open
        if not os.path.exists(file_path) or os.stat(file_path).st_size == 0:
            st.info("Anomaly results file is empty or does not exist. No recent anomalies found.")
            return pd.DataFrame() # Return empty DataFrame

        try:
            with open(file_path, "r") as f:
                # Read the entire file content as a string
                raw_content = f.read()
            
            # 2. If the file is physically empty or just whitespace
            if not raw_content.strip():
                st.info("Anomaly results file is empty after stripping whitespace. No recent anomalies found.")
                return pd.DataFrame()

            # 3. Load the entire content as a single JSON array
            anomalies_data = json.loads(raw_content)

            # 4. Check if the loaded data is an empty list
            if not anomalies_data:
                st.info("Anomaly results file contains an empty JSON list (e.g., []). No recent anomalies found.")
                return pd.DataFrame()

            df = pd.DataFrame(anomalies_data)

            # Convert 'timestamp' column to datetime objects
            df['timestamp'] = pd.to_datetime(df['timestamp'])

            # Filter for recent anomalies
            cutoff_time = datetime.now() - timedelta(hours=hours)
            df_recent = df[df['timestamp'] >= cutoff_time].copy() # Use .copy() to avoid SettingWithCopyWarning

            # Ensure essential columns exist, providing defaults if somehow missing
            # This makes the DataFrame robust even if some data is weird, though main.py should prevent this
            if 'is_anomaly' not in df_recent.columns:
                df_recent['is_anomaly'] = True # Default to True if missing, as all logged are anomalies
            
            if 'anomaly_score' not in df_recent.columns:
                df_recent['anomaly_score'] = 1.0 # Default score if missing (e.g., for older entries)

            # Handle 'zone' vs 'zone_id' consistency
            if 'zone' in df_recent.columns and 'zone_id' not in df_recent.columns:
                df_recent['zone_id'] = df_recent['zone']
            elif 'zone_id' not in df_recent.columns: # If neither 'zone' nor 'zone_id' is present
                df_recent['zone_id'] = 'Unknown' # Default if missing

            # Ensure 'confidence' column exists for the recent anomalies table
            if 'confidence' not in df_recent.columns:
                df_recent['confidence'] = 0.0 # Default confidence if missing

            return df_recent.sort_values(by='timestamp').reset_index(drop=True)

        except json.JSONDecodeError as e:
            st.error(f"Error decoding anomaly_results.json: {e}. The file might be corrupted or was empty at the time of reading. Please ensure it's valid JSON.")
            # This handles the "Expecting value" error directly.
            return pd.DataFrame()
        except Exception as e:
            st.error(f"An unexpected error occurred while loading anomaly data: {e}")
            return pd.DataFrame()

    def get_zone_stats(self):
        """Get statistics for each zone (placeholder)"""
        # This function would likely load current zone configurations from your config.json
        # and provide details like total zones, restricted zones, etc.
        # For now, it's a placeholder.
        st.info("Zone statistics functionality to be implemented.")
        return {} # Return an empty dictionary or relevant zone statss