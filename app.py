
import streamlit as st
import tempfile
import cv2
import numpy as np
import subprocess

from pathlib import Path
from model.predict import model, predict_image, predict_video


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TrafficVision AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #24334d;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] small {
    color: #ffffff !important;
}

/* Sidebar headings */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
}

/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #ffffff !important;
}

/* Slider accent */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    color: #ef4444 !important;
}

/* Selected and active elements */
[data-testid="stSidebar"] input:checked + div {
    border-color: #ef4444 !important;
}

.hero {
    background: linear-gradient(120deg, #142b3d, #102b2b);
    border: 1px solid #245c58;
    border-radius: 20px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #a8c5c5;
    font-size: 15px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 22px 0 12px 0;
}

.info-card {
    background: #141f33;
    border: 1px solid #263751;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #dce9f5;
    font-size: 16px;
    margin-bottom: 8px;
}

.info-card p {
    color: #91a4ba;
    font-size: 13px;
    margin: 0;
}

.metric-card {
    background: #141f33;
    border: 1px solid #263751;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #42d6ad;
}

.metric-label {
    color: #91a4ba;
    font-size: 12px;
    margin-top: 5px;
}

.stButton > button {
    background: linear-gradient(90deg, #0d9488, #10b981);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0f766e, #059669);
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #141f33;
    border: 1px dashed #3c6473;
    border-radius: 14px;
    padding: 12px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px 0 10px 0;
}
/* Detection Summary - White Labels and Values */

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Keep metric text clearly visible */
[data-testid="stMetric"] {
    color: #ffffff !important;
}

[data-testid="stMetric"] label,
[data-testid="stMetric"] label p {
    color: #ffffff !important;
}
</style>

""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🚦 TrafficVision AI</h1>
    <p>Intelligent Traffic Light Detection & Recognition</p>
    <p>Detect and classify traffic lights in images and videos using Deep Learning.</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🚦 TrafficVision AI")
    st.caption("AI-Powered Detection System")

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=1.0,
        value=0.25,
        step=0.05
    )

    st.caption(
        "Higher confidence means stricter detection."
    )

    st.divider()

    st.markdown("### 🧠 Model Information")

    st.markdown("""
    **Model:** YOLOv8n

    **Classes:**
    - 🟢 Green
    - 🔴 Red
    - 🟡 Yellow
    """)

    st.divider()

    st.markdown("### 📁 Supported Formats")

    st.caption("Images: JPG, JPEG, PNG, WEBP, BMP, TIFF")
    st.caption("Videos: MP4, AVI, MOV, MKV, WEBM")


# ==========================================
# MODEL STATUS
# ==========================================

if not Path(__file__).parent.joinpath("model", "best.pt").exists():
    st.error("❌ Model file not found. Please check model/best.pt.")
    st.stop()


# ==========================================
# TOP INFORMATION CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">🎯 YOLOv8</div>
        <div class="metric-label">Object Detection Model</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">3 Classes</div>
        <div class="metric-label">Red • Yellow • Green</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">⚡ AI</div>
        <div class="metric-label">Automated Detection</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# DETECTION TABS
# ==========================================

st.markdown('<div class="section-title">🔍 Detection Workspace</div>',
            unsafe_allow_html=True)

image_tab, video_tab = st.tabs([
    "🖼️ Image Detection",
    "🎬 Video Detection"
])


# ==========================================
# HELPER FUNCTION
# ==========================================

def show_detection_results(result):

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        st.warning("No traffic lights detected in this file.")
        return

    detections = []

    for box in boxes:
        class_id = int(box.cls[0].item())
        confidence_score = float(box.conf[0].item())

        class_name = model.names[class_id]

        detections.append({
            "class": class_name,
            "confidence": confidence_score
        })

    total = len(detections)

    red_count = sum(d["class"].lower() == "red" for d in detections)
    yellow_count = sum(d["class"].lower() == "yellow" for d in detections)
    green_count = sum(d["class"].lower() == "green" for d in detections)

    st.markdown("### 📊 Detection Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Detected", total)
    c2.metric("🔴 Red", red_count)
    c3.metric("🟡 Yellow", yellow_count)
    c4.metric("🟢 Green", green_count)

    st.markdown("### 🎯 Detection Details")

    for index, detection in enumerate(detections, start=1):

        name = detection["class"].capitalize()
        score = detection["confidence"] * 100

        if name.lower() == "red":
            icon = "🔴"
        elif name.lower() == "yellow":
            icon = "🟡"
        else:
            icon = "🟢"

        st.markdown(
            f"**{index}. {icon} {name}** — Confidence: **{score:.2f}%**"
        )


# ==========================================
# IMAGE DETECTION
# ==========================================

with image_tab:

    st.markdown("### 🖼️ Upload an Image")

    st.write(
        "Upload a traffic scene image and let the AI model detect traffic lights."
    )

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
        key="image_uploader"
    )

    if uploaded_image is not None:

        image_bytes = uploaded_image.getvalue()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📷 Original Image")
            st.image(image_bytes, use_container_width=True)

        if st.button("🚀 Detect Traffic Lights", key="image_detect", use_container_width=True):

            with st.spinner("AI is analyzing the image..."):

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=Path(uploaded_image.name).suffix
                    ) as temp_file:

                        temp_file.write(image_bytes)
                        temp_image_path = temp_file.name

                    try:
                        result = predict_image(
                            temp_image_path,
                            conf=confidence
                        )

                        annotated_image = cv2.cvtColor(
                            result.plot(),
                            cv2.COLOR_BGR2RGB
                        )

                    finally:
                        Path(temp_image_path).unlink(missing_ok=True)

                    with col2:
                        st.markdown("#### ✨ Detection Result")
                        st.image(
                            annotated_image,
                            use_container_width=True
                        )

                    show_detection_results(result)

                except Exception as error:
                    st.error(f"Image detection failed: {error}")



# ==========================================
# VIDEO DETECTION
# ==========================================

with video_tab:

    st.markdown("### 🎬 Upload a Video")

    st.write(
        "Upload a traffic video to detect traffic lights frame by frame."
    )

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="video_uploader"
    )

    if uploaded_video is not None:

        video_bytes = uploaded_video.getvalue()

        st.markdown("#### 📹 Original Video")
        st.video(video_bytes)

        if st.button("🚀 Process Video", key="video_detect", use_container_width=True):

            with st.spinner("Processing video... This may take some time."):

                try:
                    video_suffix = Path(uploaded_video.name).suffix or ".mp4"

                    with tempfile.TemporaryDirectory() as temp_dir:

                        input_path = Path(temp_dir) / f"input{video_suffix}"
                        output_path = Path(temp_dir) / "traffic_detection.mp4"
                        converted_path = Path(temp_dir) / "traffic_detection_h264.mp4"

                        input_path.write_bytes(video_bytes)

                        predict_video(
                            input_path,
                            output_path,
                            conf=confidence
                        )

                        if not output_path.exists() or output_path.stat().st_size == 0:
                            raise ValueError("The processed video could not be created.")

                        # Convert video to H.264 for browser compatibility
                        subprocess.run(
                            [
                                "ffmpeg", "-y",
                                "-i", str(output_path),
                                "-c:v", "libx264",
                                "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart",
                                "-an",
                                str(converted_path)
                            ],
                            check=True,
                            capture_output=True,
                            text=True
                        )

                        if not converted_path.exists() or converted_path.stat().st_size == 0:
                            raise ValueError("Video conversion failed.")

                        processed_video = converted_path.read_bytes()

                    st.markdown("#### ✨ Processed Video")

                    st.video(processed_video)

                    st.download_button(
                        label="⬇️ Download Processed Video",
                        data=processed_video,
                        file_name="traffic_detection.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )

                    st.success("Video processing completed successfully!")

                except Exception as error:
                    st.error(f"Video processing failed: {error}")


# ==========================================
# FOOTER
# ==========================================


st.markdown("""
<div class="footer">
    TrafficVision AI • Intelligent Traffic Light Detection System
    <br>
    Powered by YOLOv8 & Streamlit
</div>
""", unsafe_allow_html=True)
