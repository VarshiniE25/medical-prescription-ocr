"""
Medical Prescription OCR - Main Streamlit Application
=====================================================
Entry point for the AI-powered medical prescription processing dashboard.
"""

import streamlit as st
import json
import time
import logging
from pathlib import Path
from PIL import Image
import io

from utils.preprocessing import preprocess_image
from utils.ocr_engine import extract_text
from utils.llm_parser import parse_with_llm
from utils.json_formatter import format_output
from utils.validators import validate_prescription_output
from utils.helpers import (
    load_css,
    save_output,
    generate_download_json,
    format_processing_time,
    get_confidence_color,
)

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedScript AI – Prescription OCR",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS ────────────────────────────────────────────────────────────────────
load_css("assets/styles.css")

# ─── UI COLOR FIX ───────────────────────────────────────────────────────────

st.markdown("""
<style>

/* Main app */
.stApp {
    background-color: #f4f7fb;
    color: #1f2937;
}

/* Fix all markdown text visibility */
html, body, [class*="css"] {
    color: #1f2937 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background-color: #dbeafe;
    color: #1e3a8a !important;
    border-radius: 10px 10px 0px 0px;
    padding: 10px 20px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background-color: #2563eb !important;
    color: white !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background-color: #e0f2fe !important;
    color: #0f172a !important;
    border-radius: 10px;
    font-weight: 600;
}

/* Text area */
textarea {
    background-color: white !important;
    color: #111827 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}

/* JSON code block */
pre {
    background-color: #111827 !important;
    color: #38bdf8 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

/* Dataframe */
thead tr th {
    background-color: #2563eb !important;
    color: white !important;
}

tbody tr td {
    background-color: white !important;
    color: #111827 !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: linear-gradient(
        90deg,
        #22c55e,
        #16a34a
    ) !important;

    color: white !important;

    border-radius: 12px !important;

    border: none !important;

    font-weight: 600 !important;

    padding: 10px 18px !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 14px;
    padding: 16px;
}

/* Footer */
.footer {
    color: #475569 !important;
    text-align: center;
}

/* Confidence badge */
.confidence-badge {
    color: white !important;
    padding: 12px 18px;
    border-radius: 999px;
    font-weight: 700;
    margin-top: 20px;
    display: inline-block;
}

/* Fix invisible text inside structured output */
.stMarkdown,
.stText,
p,
li,
label,
div {
    color: #111827 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1e3a8a;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# ─── Header ─────────────────────────────────────────────────────────────────
def render_header():
    st.markdown(
        """
        <div class="header-container">
            <div class="header-icon">💊</div>
            <div>
                <h1 class="header-title">MedScript AI</h1>
                <p class="header-subtitle">
                    AI-Powered Medical Prescription OCR &amp; Structuring System
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")


# ─── Sidebar ────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        ocr_confidence = st.slider(
            "OCR Confidence Threshold", 0.0, 1.0, 0.3, 0.05,
            help="Minimum confidence score for OCR text inclusion.",
        )
        enhance_contrast = st.checkbox("Enhance Image Contrast", value=True)
        denoise = st.checkbox("Apply Denoising", value=True)
        sharpen = st.checkbox("Sharpen Image", value=True)
        st.markdown("---")
        st.markdown("## ℹ️ About")
        st.info(
            "MedScript AI uses EasyOCR for text extraction and Llama3 via Ollama "
            "to structure prescription data into validated JSON."
        )
        st.markdown("**Version:** 1.0.0")
        st.markdown("**Model:** llama3 (Ollama)")
        return {
            "ocr_confidence": ocr_confidence,
            "enhance_contrast": enhance_contrast,
            "denoise": denoise,
            "sharpen": sharpen,
        }


# ─── Upload Section ──────────────────────────────────────────────────────────
def render_upload_section():
    st.markdown("### 📤 Upload Prescription Image")
    uploaded_file = st.file_uploader(
        "Drag & drop or browse a prescription image",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        help="Supports JPG, PNG, BMP, TIFF, WEBP formats.",
    )
    return uploaded_file


# ─── Image Preview ───────────────────────────────────────────────────────────
def render_image_preview(uploaded_file, preprocessed_img=None):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🖼️ Original Image")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True, caption="Uploaded Prescription")
    with col2:
        if preprocessed_img is not None:
            st.markdown("#### 🔬 Preprocessed Image")
            st.image(preprocessed_img, use_column_width=True, caption="After Preprocessing")
        else:
            st.markdown("#### 🔬 Preprocessed Image")
            st.info("Click **Process Prescription** to see the preprocessed image.")
    return image


# ─── Results Display ─────────────────────────────────────────────────────────
def render_results(ocr_text: str, structured_data: dict, proc_time: float):
    st.markdown("---")
    st.markdown("### 📊 Processing Results")

    # Metrics row
    conf_raw = structured_data.get("confidence_score", "0%")
    try:
        conf_val = float(str(conf_raw).strip("%")) / 100
    except (ValueError, TypeError):
        conf_val = 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("⏱️ Processing Time", format_processing_time(proc_time))
    m2.metric("📝 OCR Characters", f"{len(ocr_text):,}")
    m3.metric("💊 Medications Found", len(structured_data.get("prescriptions", [])))
    m4.metric("🎯 Confidence Score", conf_raw)

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📄 OCR Text", "🧬 Structured Output", "📋 Raw JSON"])

    with tab1:
        st.markdown("#### Extracted Text from Prescription")
        st.text_area("OCR Output", ocr_text, height=300, label_visibility="collapsed")

    with tab2:
        _render_structured_output(structured_data)

    with tab3:
        st.markdown("#### Raw JSON Output")
        st.code(json.dumps(structured_data, indent=2), language="json")

    # Download button
    st.markdown("---")
    col_dl, _ = st.columns([1, 3])
    with col_dl:
        json_bytes = generate_download_json(structured_data)
        st.download_button(
            label="⬇️ Download JSON",
            data=json_bytes,
            file_name="prescription_output.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_structured_output(data: dict):
    """Render structured output with expanders and styled sections."""
    # Patient Info
    with st.expander("👤 Customer / Patient Information", expanded=True):
        info = data.get("customer_information", {})
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Name:** {info.get('name', 'N/A')}")
        c2.markdown(f"**Age:** {info.get('age', 'N/A')}")
        c3.markdown(f"**Gender:** {info.get('gender', 'N/A')}")

    # Symptoms
    with st.expander("🤒 Symptoms", expanded=True):
        symptoms = data.get("symptoms", [])
        if symptoms:
            for i, s in enumerate(symptoms, 1):
                st.markdown(f"- {s}")
        else:
            st.info("No symptoms extracted.")

    # Prescriptions
    with st.expander("💊 Prescribed Medications", expanded=True):
        prescriptions = data.get("prescriptions", [])
        if prescriptions:
            import pandas as pd
            df = pd.DataFrame(prescriptions)
            df.columns = [c.title() for c in df.columns]
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No medications extracted.")

    # Next Steps
    with st.expander("📌 Next Steps / Follow-up", expanded=True):
        steps = data.get("next_steps", [])
        if steps:
            for s in steps:
                st.markdown(f"- {s}")
        else:
            st.info("No next steps extracted.")

    # Confidence
    conf = data.get("confidence_score", "N/A")
    color = get_confidence_color(conf)
    st.markdown(
        f'<div class="confidence-badge" style="background:{color}">🎯 Confidence: {conf}</div>',
        unsafe_allow_html=True,
    )


# ─── Footer ──────────────────────────────────────────────────────────────────
def render_footer():
    st.markdown("---")
    st.markdown(
        """
        <div class="footer">
            <p>⚕️ <strong>MedScript AI</strong> — For demonstration purposes only.
            Not intended for clinical use. Always consult a licensed medical professional.</p>
            <p>Built with ❤️ using Streamlit · EasyOCR · Ollama · Llama3</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    render_header()
    settings = render_sidebar()

    uploaded_file = render_upload_section()

    if uploaded_file is None:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">🏥</div>
                <h3>No Prescription Uploaded</h3>
                <p>Upload a prescription image above to get started.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_footer()
        return

    # Read image bytes
    image_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    preprocessed_img = None
    if "preprocessed" in st.session_state:
        preprocessed_img = st.session_state["preprocessed"]

    render_image_preview(uploaded_file, preprocessed_img)

    st.markdown("---")
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        process_clicked = st.button(
            "🔬 Process Prescription",
            use_container_width=True,
            type="primary",
        )

    if process_clicked:
        start_time = time.time()

        with st.spinner("🔄 Preprocessing image…"):
            try:
                preprocessed_np, preprocessed_pil = preprocess_image(
                    image_bytes,
                    enhance_contrast=settings["enhance_contrast"],
                    denoise=settings["denoise"],
                    sharpen=settings["sharpen"],
                )
                st.session_state["preprocessed"] = preprocessed_pil
                logger.info("Image preprocessing complete.")
            except Exception as e:
                st.error(f"❌ Preprocessing failed: {e}")
                logger.exception("Preprocessing error")
                render_footer()
                return

        with st.spinner("📖 Extracting text via OCR…"):
            try:
                ocr_text, ocr_raw = extract_text(
                    preprocessed_np,
                    confidence_threshold=settings["ocr_confidence"],
                )
                logger.info(f"OCR complete. Extracted {len(ocr_text)} characters.")
            except Exception as e:
                st.error(f"❌ OCR extraction failed: {e}")
                logger.exception("OCR error")
                render_footer()
                return

        if not ocr_text.strip():
            st.warning("⚠️ No text could be extracted from the image. Try a clearer image.")
            render_footer()
            return

        with st.spinner("🤖 Parsing with Llama3 via Ollama…"):
            try:
                raw_llm_output = parse_with_llm(ocr_text)
                logger.info("LLM parsing complete.")
            except Exception as e:
                st.error(
                    f"❌ LLM parsing failed: {e}\n\n"
                    "Ensure Ollama is running: `ollama serve` and `ollama pull llama3`"
                )
                logger.exception("LLM error")
                render_footer()
                return

        with st.spinner("✅ Formatting and validating output…"):
            try:
                structured_data = format_output(raw_llm_output)
                is_valid, errors = validate_prescription_output(structured_data)
                if not is_valid:
                    st.warning(f"⚠️ Validation warnings: {', '.join(errors)}")
                save_output(structured_data)
                logger.info("Output formatted and saved.")
            except Exception as e:
                st.error(f"❌ Output formatting failed: {e}")
                logger.exception("Formatting error")
                render_footer()
                return

        proc_time = time.time() - start_time
        st.success(f"✅ Prescription processed successfully in {format_processing_time(proc_time)}!")

        # Store results and trigger rerun to show updated preview + results
        st.session_state["last_result"] = {
            "ocr_text": ocr_text,
            "structured_data": structured_data,
            "proc_time": proc_time,
        }
        st.rerun()

    # Show results if available in session state
    if st.session_state.get("last_result"):
        r = st.session_state["last_result"]
        render_results(r["ocr_text"], r["structured_data"], r["proc_time"])

    render_footer()


if __name__ == "__main__":
    main()
