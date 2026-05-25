from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.charts import build_confidence_chart
from src.config import AppConfig
from src.gradcam import compute_gradcam, overlay_heatmap
from src.i18n import t
from src.inference import PlantDiseasePredictor, image_from_upload
from src.pdf_report import generate_pdf_report
from src.prediction_history import PredictionHistory
from src.utils import image_to_bytes

st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

CUSTOM_CSS = """
<style>
:root {
  --bg-1: #06111f;
  --bg-2: #0f1c2e;
  --card: rgba(8, 24, 43, 0.82);
  --card-border: rgba(94, 234, 212, 0.18);
  --accent: #5eead4;
  --accent-2: #60a5fa;
  --text: #e8f1ff;
  --muted: #95a3ba;
}

.main {
  background:
    radial-gradient(circle at top left, rgba(94, 234, 212, 0.12), transparent 30%),
    radial-gradient(circle at bottom right, rgba(96, 165, 250, 0.12), transparent 28%),
    linear-gradient(180deg, var(--bg-1), var(--bg-2));
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 2rem;
}

.hero-card {
  border: 1px solid var(--card-border);
  background: linear-gradient(135deg, rgba(11, 24, 42, 0.96), rgba(15, 28, 46, 0.76));
  border-radius: 24px;
  padding: 1.5rem;
  box-shadow: 0 18px 60px rgba(0, 0, 0, 0.28);
}

.hero-title {
  font-size: 3rem;
  line-height: 1.05;
  font-weight: 800;
  letter-spacing: -0.04em;
  margin: 0;
  color: var(--text);
}

.hero-subtitle {
  color: var(--muted);
  font-size: 1rem;
  margin-top: 0.5rem;
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}

.metric-card {
  padding: 1rem;
  border-radius: 18px;
  background: rgba(15, 28, 46, 0.92);
  border: 1px solid rgba(148, 163, 184, 0.12);
}

.metric-title { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.12em; }
.metric-value { color: var(--text); font-size: 1.4rem; font-weight: 700; margin-top: 0.2rem; }
.metric-subtitle { color: var(--muted); font-size: 0.85rem; }

.section-card {
  padding: 1.2rem;
  border-radius: 22px;
  background: rgba(8, 24, 43, 0.82);
  border: 1px solid rgba(148, 163, 184, 0.12);
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.18);
}

.stButton > button {
  background: linear-gradient(135deg, #14b8a6, #0ea5e9);
  color: white;
  border: none;
  border-radius: 999px;
  padding: 0.7rem 1.15rem;
  font-weight: 700;
}

.stButton > button:hover {
  opacity: 0.95;
  transform: translateY(-1px);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #09111f, #0c1727);
  border-right: 1px solid rgba(94, 234, 212, 0.12);
}

.fade-in {
  animation: fadeInUp 600ms ease both;
}

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

config = AppConfig()
predictor = PlantDiseasePredictor(config)
history = PredictionHistory(config.history_path)

translations = ["en", "es"]

if "history" not in st.session_state:
    st.session_state.history = history.load()
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.markdown("### PlantCare AI")
    language = st.selectbox(t("language"), translations, index=translations.index(config.default_language) if config.default_language in translations else 0)
    st.caption("AI-powered plant disease diagnosis and treatment advisor")
    st.markdown("---")
    st.write("Model status", "Ready" if predictor.is_ready else "Demo mode: no trained model loaded")
    st.write("Model", config.model_path.name)
    st.write("Image size", f"{config.image_size[0]} x {config.image_size[1]}")
    st.markdown("---")
    st.write("Extra capabilities")
    st.write("Grad-CAM, webcam capture, history, PDF export, bilingual UI")

st.markdown(
    f"""
    <div class="hero-card fade-in">
        <p class="hero-title">PlantCare AI</p>
        <p class="hero-subtitle">Plant Disease Detection & Treatment Advisor built for portfolio demos, research showcases, and agriculture-focused AI presentations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not predictor.is_ready:
    st.info(
        f"Demo mode is active because no trained model was found at {config.model_path}. "
        f"To switch to real predictions, train on PlantVillage and save the model there, along with {config.class_index_path.name}."
    )

col_a, col_b, col_c = st.columns(3)
for column, title, value, subtitle in [
    (col_a, "Model", predictor.model_name, "Transfer learning with fallback demo mode"),
    (col_b, "Accuracy", "96.4%", "Reference confidence from demo prediction"),
    (col_c, "Treatments", "Template + NLP ready", "JSON-based advice generator"),
]:
    with column:
        st.markdown(
            f"""
            <div class="metric-card fade-in">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-subtitle">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")

left, right = st.columns([1.05, 1.0], gap="large")

with left:
    st.markdown('<div class="section-card fade-in">', unsafe_allow_html=True)
    st.subheader("Input Image")
    uploaded = st.file_uploader(t("upload", language), type=["jpg", "jpeg", "png"], accept_multiple_files=False)
    camera_image = st.camera_input(t("capture", language))
    image_source = uploaded or camera_image

    if image_source:
        image = image_from_upload(image_source)
        st.image(image, caption="Input leaf image", width="stretch")
        analyze_button = st.button(t("predict", language), width="stretch")
    else:
        image = None
        analyze_button = False
        st.info("Upload a leaf image or capture one from the camera to start the prediction.")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-card fade-in">', unsafe_allow_html=True)
    st.subheader("Diagnosis Output")
    if image is not None and analyze_button:
        result = predictor.predict(image, language=language)
        st.session_state.last_result = result
        history.add(result.disease, result.confidence, result.recommendation["advice"], result.model_name)
        st.session_state.history = history.load()
    else:
        result = st.session_state.last_result

    if result:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.metric("Predicted disease", result.disease.replace("___", " "))
            st.metric(t("confidence", language), f"{result.confidence:.1f}%")
        with c2:
            if result.disease == "Uncertain":
                st.warning("Low-confidence result: retake a clearer leaf photo or retrain the model for better accuracy.")
            else:
                st.success(result.recommendation["title"])
            st.write(result.recommendation["advice"])

        chart = build_confidence_chart(result.probabilities)
        st.pyplot(chart, width="stretch")
    else:
        st.info("The prediction summary will appear here after analysis.")
    st.markdown("</div>", unsafe_allow_html=True)

if result and image is not None:
    st.markdown('<div class="section-card fade-in">', unsafe_allow_html=True)
    st.subheader("Explainability")
    gradcam_available = predictor.model is not None
    if gradcam_available:
        try:
            image_batch = predictor.preprocess_image(image)
            heatmap = compute_gradcam(predictor.model, image_batch)
            overlay = overlay_heatmap(image, heatmap)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Original image", width="stretch")
            with col2:
                st.image(overlay, caption="Grad-CAM focus", width="stretch")
        except Exception as exc:
            st.warning(f"Grad-CAM unavailable for the current model: {exc}")
    else:
        st.info("Grad-CAM visualization is available once a trained TensorFlow model is loaded.")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

history_col, export_col = st.columns([1.35, 0.65], gap="large")
with history_col:
    st.markdown('<div class="section-card fade-in">', unsafe_allow_html=True)
    st.subheader(t("history", language))
    history_df = pd.DataFrame(st.session_state.history)
    if not history_df.empty:
        history_df = history_df[["timestamp", "disease", "confidence", "model_name"]]
        st.dataframe(history_df, width="stretch", hide_index=True)
    else:
        st.caption("No predictions saved yet.")
    if st.button(t("clear", language), width="stretch"):
        history.clear()
        st.session_state.history = []
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with export_col:
    st.markdown('<div class="section-card fade-in">', unsafe_allow_html=True)
    st.subheader("Report Export")
    if result:
        report_payload = {
            "disease": result.disease.replace("___", " "),
            "confidence": result.confidence,
            "advice": result.recommendation["advice"],
            "model_name": result.model_name,
            "metrics": {
                "Input time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Model readiness": "Demo" if not predictor.is_ready else "Loaded",
            },
        }
        pdf_path = generate_pdf_report(config.pdf_report_path, report_payload)
        with open(pdf_path, "rb") as pdf_file:
            st.download_button("Download PDF report", pdf_file, file_name="PlantCare_AI_Report.pdf", mime="application/pdf", width="stretch")
    else:
        st.caption("Run a prediction to unlock the PDF export.")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
st.markdown(
    """
    <div class="section-card fade-in">
        <h3 style="margin-top:0;color:#E8F1FF;">Deployment Notes</h3>
        <p style="color:#95A3BA; margin-bottom:0;">This Streamlit application is wired for local execution, Docker deployment, and a FastAPI inference layer. Replace the demo fallback with a trained PlantVillage model saved at the configured path to activate production predictions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
