import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config.config import DATA_DIR, MODEL_PATH, HISTORY_PATH
from src.predict import predict_tumor
from src.report_generator import save_prediction

st.set_page_config(
    page_title="Medical AI Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
header, footer, #MainMenu {visibility: hidden;}
[data-testid="collapsedControl"] {display: none !important;}
section[data-testid="stSidebar"] {display: none !important;}

.block-container {
    padding: 1rem 1.7rem !important;
    max-width: 100% !important;
}

.stApp {
    background: linear-gradient(135deg, #eef7ff 0%, #f8fbff 45%, #edfdf9 100%);
    font-family: "Segoe UI", sans-serif;
    color: #0f172a;
}

.hero {
    background: linear-gradient(120deg, #0f4c81 0%, #0ea5e9 48%, #14b8a6 100%);
    color: white;
    padding: 24px 30px;
    border-radius: 22px;
    box-shadow: 0 12px 28px rgba(15, 76, 129, 0.22);
    margin-bottom: 18px;
}

.hero-title {
    font-size: 34px;
    font-weight: 900;
    margin-bottom: 5px;
}

.hero-subtitle {
    font-size: 15px;
    color: #e0f2fe;
}

.stButton button {
    background: #0f4c81 !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    height: 44px !important;
    font-weight: 800 !important;
}

.stButton button:hover {
    background: #0b3a63 !important;
    color: white !important;
}

.stat-card {
    background: white;
    border: 1px solid #d7e8f5;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 8px 22px rgba(15, 76, 129, 0.09);
    min-height: 112px;
}

.stat-label {
    color: #64748b;
    font-size: 13px;
    font-weight: 750;
}

.stat-value {
    color: #0f4c81;
    font-size: 30px;
    font-weight: 900;
}

.panel {
    background: white;
    border: 1px solid #d7e8f5;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 8px 22px rgba(15, 76, 129, 0.09);
    margin-bottom: 16px;
}

.result-card {
    background: linear-gradient(90deg, #ecfeff 0%, #ffffff 100%);
    border: 1px solid #99f6e4;
    border-radius: 18px;
    padding: 18px;
    margin-top: 16px;
    margin-bottom: 16px;
}

.result-label {
    color: #64748b;
    font-size: 13px;
    font-weight: 750;
}

.result-value {
    font-size: 31px;
    font-weight: 900;
}

.risk-low {color: #16a34a;}
.risk-medium {color: #f59e0b;}
.risk-high {color: #dc2626;}

.info-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
    color: #334155;
    line-height: 1.65;
}

.small-text {
    color: #475569;
    font-size: 14px;
    line-height: 1.7;
}

label, .stTextInput label {
    color: #0f172a !important;
    font-weight: 700 !important;
}

.stTextInput input {
    background: #ffffff !important;
    color: #0f172a !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="hero-title">🧠 Real-Time Medical AI Tumor Detection Dashboard</div>
    <div class="hero-subtitle">
        Educational clinical decision-support system for MRI-based tumor / no-tumor image classification.
    </div>
</div>
""", unsafe_allow_html=True)

n1, n2, n3 = st.columns(3)
with n1:
    dash = st.button("🩺 Detection Dashboard", use_container_width=True)
with n2:
    about = st.button("ℹ️ About Project", use_container_width=True)
with n3:
    hist = st.button("📁 Prediction History", use_container_width=True)

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if dash:
    st.session_state.page = "Dashboard"
if about:
    st.session_state.page = "About"
if hist:
    st.session_state.page = "History"

yes_count = len(list((DATA_DIR / "yes").glob("*"))) if (DATA_DIR / "yes").exists() else 0
no_count = len(list((DATA_DIR / "no").glob("*"))) if (DATA_DIR / "no").exists() else 0
total_count = yes_count + no_count

if st.session_state.page == "Dashboard":
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Total MRI Images</div><div class="stat-value">{total_count}</div><div class="small-text">Educational dataset samples</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Tumor Images</div><div class="stat-value risk-high">{yes_count}</div><div class="small-text">Positive class</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-label">No Tumor Images</div><div class="stat-value risk-low">{no_count}</div><div class="small-text">Negative class</div></div>', unsafe_allow_html=True)
    with c4:
        status = "Ready" if MODEL_PATH.exists() else "Train First"
        st.markdown(f'<div class="stat-card"><div class="stat-label">CNN Model</div><div class="stat-value">{status}</div><div class="small-text">Simple CNN classifier</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("### Upload Medical Image")
            st.caption("Upload a brain MRI image from the dataset or any similar educational sample.")

            patient_id = st.text_input("Patient / Case ID", value="CASE-001")
            uploaded_file = st.file_uploader(
                "Upload MRI image",
                type=["jpg", "jpeg", "png"]
            )

            detect_btn = st.button("Run AI Tumor Detection", use_container_width=True)

    with right:
        st.markdown("""
        <div class="panel">
            <h3>Clinical Use Guide</h3>
            <div class="small-text">
            <b>Tumor Detected:</b> suspicious abnormal tissue pattern found.<br>
            <b>No Tumor Detected:</b> no tumor-like visual pattern found.<br><br>
            This application is designed only for educational demonstration and must not replace a radiologist.
            </div>
        </div>
        <div class="panel">
            <h3>AI Workflow</h3>
            <div class="small-text">
            MRI Image → Preprocessing → CNN Model → Tumor Probability → Risk Level → Clinical Recommendation
            </div>
        </div>
        """, unsafe_allow_html=True)

    if uploaded_file is not None:
        st.markdown("### Uploaded MRI Image")
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Medical Image", width=420)

        if detect_btn:
            if not MODEL_PATH.exists():
                st.error("Model file not found. Please run: python src/train_model.py")
            else:
                result = predict_tumor(uploaded_file)
                save_prediction(
                    patient_id=patient_id,
                    file_name=uploaded_file.name,
                    prediction_label=result["prediction"],
                    confidence=result["confidence"],
                    risk_level=result["risk_level"],
                    recommendation=result["recommendation"]
                )

                risk_class = "risk-low"
                if result["risk_level"] == "Medium":
                    risk_class = "risk-medium"
                elif result["risk_level"] == "High":
                    risk_class = "risk-high"

                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                r1, r2, r3 = st.columns(3)
                with r1:
                    st.markdown('<div class="result-label">AI Prediction</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-value {risk_class}">{result["prediction"]}</div>', unsafe_allow_html=True)
                with r2:
                    st.markdown('<div class="result-label">Confidence Score</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-value">{result["confidence"]:.2f}%</div>', unsafe_allow_html=True)
                with r3:
                    st.markdown('<div class="result-label">Risk Level</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-value {risk_class}">{result["risk_level"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                cnote, crec = st.columns(2)
                with cnote:
                    st.markdown("### Clinical Interpretation")
                    st.markdown(f'<div class="info-box">{result["message"]}</div>', unsafe_allow_html=True)
                with crec:
                    st.markdown("### Recommendation")
                    st.markdown(f'<div class="info-box">{result["recommendation"]}</div>', unsafe_allow_html=True)

                st.warning("Educational disclaimer: This system is not a certified medical diagnostic tool. Always consult a qualified clinician.")

elif st.session_state.page == "About":
    st.markdown("## ℹ️ About Project")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("""
        <div class="panel">
            <h3>Project Objective</h3>
            <div class="small-text">
            This project demonstrates AI-based medical image classification for educational clinical decision support.
            It detects tumor and no-tumor patterns from MRI images using a simple CNN model.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with a2:
        st.markdown("""
        <div class="panel">
            <h3>Dataset</h3>
            <div class="small-text">
            The dataset contains two folders: yes and no. The yes folder contains tumor-positive MRI images,
            while the no folder contains tumor-negative MRI images.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
        <h3>System Pipeline</h3>
        <div class="small-text">
        Dataset → Image preprocessing → CNN training → Model evaluation → Streamlit deployment → Image upload → AI prediction → Clinical recommendation → Prediction history
        </div>
    </div>
    """, unsafe_allow_html=True)

elif st.session_state.page == "History":
    st.markdown("## 📁 Prediction History")
    if HISTORY_PATH.exists():
        df = pd.read_csv(HISTORY_PATH)
        st.dataframe(df, use_container_width=True, height=430)
        st.download_button(
            "Download Prediction History CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="tumor_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.info("No prediction history found yet. Run one prediction first.")

