import streamlit as st
from streamlit_webrtc import webrtc_streamer
import av
from ultralytics import YOLO

# Load YOLO model (same as main.py)
model = YOLO("yolov8n.pt")

st.set_page_config(page_title="Real-Time Anomaly Detection", layout="wide")
st.title("🎥 Real-Time Anomaly Detection from Webcam")

# Process each video frame from webcam
def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")

    # Run detection
    results = model(img)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Return processed frame
    return av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")

# Start live webcam stream
webrtc_streamer(
    key="realtime",
    video_frame_callback=video_frame_callback,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False}
)
