"""
CIFAR-10 Image Classifier
High-level, accessible Streamlit web application:
  - Classify uploaded images, live camera photos, or CIFAR-10 samples
  - Compare all 3 trained deep learning models side-by-side
  - Browse visualisations and training curves from ./plots/
  - Explore model benchmarks and architecture overview
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow import keras

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths & Constants ─────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"
METADATA_PATH = MODELS_DIR / "models_metadata.json"

DEFAULT_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CLASS_ICONS = {
    "airplane": "✈️",
    "automobile": "🚗",
    "bird": "🐦",
    "cat": "🐱",
    "deer": "🦌",
    "dog": "🐶",
    "frog": "🐸",
    "horse": "🐴",
    "ship": "🚢",
    "truck": "🚚",
}

DEFAULT_BENCHMARK_RESULTS = [
    {"Model": "LeNet-5", "Architecture": "LeNet-5", "Augmentation": "No", "Transfer Learning": "No", "Test Accuracy": 0.4337, "Parameters": 62006},
    {"Model": "CNN Scratch (No Aug)", "Architecture": "Custom CNN", "Augmentation": "No", "Transfer Learning": "No", "Test Accuracy": 0.7839, "Parameters": 175018},
    {"Model": "CNN Scratch + Aug", "Architecture": "Custom CNN", "Augmentation": "ImageDataGenerator", "Transfer Learning": "No", "Test Accuracy": 0.8484, "Parameters": 175018},
    {"Model": "CNN + Keras Aug Layers", "Architecture": "Custom CNN", "Augmentation": "Keras Layers", "Transfer Learning": "No", "Test Accuracy": 0.7864, "Parameters": 175018},
    {"Model": "MobileNetV2 Feature Extraction", "Architecture": "MobileNetV2", "Augmentation": "No", "Transfer Learning": "Feature Extraction", "Test Accuracy": 0.7808, "Parameters": 2423242},
    {"Model": "MobileNetV2 Fine-Tuned", "Architecture": "MobileNetV2", "Augmentation": "No", "Transfer Learning": "Fine-Tuning", "Test Accuracy": 0.8375, "Parameters": 2423242},
]

PLOT_CATALOG = [
    ("01_cifar10_samples_grid.png", "Dataset & Preprocessing", "CIFAR-10 — 5 Samples per Class",
     "Five sample images from each of the 10 classes. Visually similar pairs like cat/dog and automobile/truck are the most challenging."),
    ("02_pixel_dist_before_norm.png", "Dataset & Preprocessing", "Pixel Distribution Before Normalisation",
     "Raw uint8 pixel values span [0, 255] roughly uniformly across all images."),
    ("03_pixel_dist_after_norm.png", "Dataset & Preprocessing", "Pixel Distribution After Normalisation",
     "Scaled float32 pixel values lie in [0, 1] for faster and more stable gradient descent."),
    ("04_manual_convolution.png", "Convolution & Padding", "Manual 2D Convolution (Edge Detection)",
     "Original grayscale image compared against a 3×3 Laplacian edge-detection filter output."),
    ("05_zero_padded_image.png", "Convolution & Padding", "Zero Padding Demonstration (32×32 → 34×34)",
     "SAME padding adds a 1-pixel border of zeros so a 3×3 filter preserves spatial size."),
    ("06_feature_maps_16.png", "Convolution & Padding", "16 Conv2D Feature Maps (4×4 Grid)",
     "Filter responses produced by a single Conv2D(16, 3×3, padding='same') layer."),
    ("07_feature_maps_before_pooling.png", "Pooling & Feature Maps", "Feature Maps Before Pooling (32×32)",
     "Full-resolution feature maps prior to spatial downsampling."),
    ("08_feature_maps_after_avgpool.png", "Pooling & Feature Maps", "After AveragePooling2D (16×16)",
     "Averages each 2×2 window, producing smoother and less sharp activations."),
    ("09_feature_maps_after_maxpool.png", "Pooling & Feature Maps", "After MaxPooling2D (16×16)",
     "Retains the strongest activation in each 2×2 window for translation invariance."),
    ("10_cnn_training_curves.png", "Baseline CNN", "Baseline Custom CNN Training Curves",
     "Training vs validation loss and accuracy with EarlyStopping and ReduceLROnPlateau."),
    ("11_cnn_confusion_matrix.png", "Baseline CNN", "Baseline CNN Confusion Matrix (10×10)",
     "Shows per-class accuracy and top confused pairs: cat ↔ dog, bird ↔ deer, and automobile ↔ truck."),
    ("12_cnn_misclassified_images.png", "Baseline CNN", "10 Misclassified CIFAR-10 Images",
     "Low-resolution 32×32 examples where fine visual cues between similar classes overlap."),
    ("13_data_augmentation_grid.png", "Data Augmentation", "Original + 9 Random Transformations",
     "Random rotation, shift, horizontal flip, and zoom expand the effective training set."),
    ("14_cnn_vs_augmented_curves.png", "Data Augmentation", "No Augmentation vs ImageDataGenerator",
     "Augmentation reduces the gap between training and validation curves, limiting overfitting."),
    ("15_augmentation_accuracy_comparison.png", "Data Augmentation", "Augmentation Methods Accuracy Comparison",
     "Test accuracy across Original CNN, ImageDataGenerator, and Keras preprocessing layers."),
    ("16_mobilenetv2_fe_curves.png", "Transfer Learning & Comparison", "MobileNetV2 Feature Extraction Curves",
     "Frozen ImageNet MobileNetV2 backbone with a custom Dense classification head."),
    ("17_mobilenetv2_fe_ft_combined_curves.png", "Transfer Learning & Comparison", "MobileNetV2 FE + Fine-Tuning Curves",
     "Combined training history across Feature Extraction and Fine-Tuning stages."),
    ("17_mobilenetv2_fixed_fe_ft_curves.png", "Transfer Learning & Comparison", "MobileNetV2 Fine-Tuning ([-1, 1] Scaling)",
     "Training curve with proper [-1, 1] preprocessing and top-30 layer fine-tuning."),
    ("18_all_models_comparison.png", "Transfer Learning & Comparison", "All 6 Models Accuracy Comparison",
     "Benchmark test accuracy across LeNet-5, Custom CNN variants, and MobileNetV2 models."),
    ("19_exported_top3_models.png", "Transfer Learning & Comparison", "Top 3 Deployed Models Accuracy",
     "Comparison chart of the three strongest architectures deployed in this app."),
]

# ── High-Level Premium CSS ────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Global Typography & Spacing */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 16px;
        color: #0F172A;
    }

    .stApp {
        background: #F8FAFC;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3.5rem;
        max-width: 1280px;
    }

    /* Larger readable text everywhere */
    p, li, label, .stMarkdown {
        font-size: 1.03rem;
        line-height: 1.6;
        color: #1E293B;
    }

    h1 { font-size: 2.35rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }
    h2 { font-size: 1.75rem !important; font-weight: 700 !important; color: #0F172A; letter-spacing: -0.015em; }
    h3 { font-size: 1.32rem !important; font-weight: 700 !important; color: #0F172A; }
    h4 { font-size: 1.12rem !important; font-weight: 700 !important; color: #0F172A; }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }
    section[data-testid="stSidebar"] label p {
        font-size: 1.06rem !important;
        font-weight: 600 !important;
    }

    /* Segmented Pill Radio Buttons */
    div[role="radiogroup"] {
        gap: 0.55rem;
    }
    div[role="radiogroup"] > label {
        background: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-radius: 12px;
        padding: 0.65rem 1.05rem !important;
        transition: all 0.18s ease;
        cursor: pointer;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[role="radiogroup"] > label:hover {
        border-color: #0F766E;
        background: #F0FDFA;
    }
    div[role="radiogroup"] > label:has(input:checked) {
        background: #0F766E;
        border-color: #0F766E;
        box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22);
    }
    div[role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div[role="radiogroup"] > label p {
        font-size: 1.03rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
        color: #0F172A !important;
    }
    /* Hide default radio circle for clean pill look */
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    /* Selectbox, Number Input & Buttons */
    div[data-baseweb="select"] > div {
        font-size: 1.04rem !important;
        min-height: 48px;
        border-radius: 12px !important;
        border: 1.5px solid #CBD5E1 !important;
        background: #FFFFFF !important;
    }
    input[type="number"] {
        font-size: 1.06rem !important;
        font-weight: 600 !important;
    }
    .stNumberInput > div > div {
        border-radius: 12px !important;
    }
    .stButton > button {
        font-size: 1.02rem !important;
        font-weight: 700 !important;
        min-height: 48px;
        border-radius: 12px !important;
        border: none !important;
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%) !important;
        color: #FFFFFF !important;
        padding: 0.55rem 1.25rem !important;
        box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(15, 118, 110, 0.30) !important;
    }
    .stButton > button p {
        color: #FFFFFF !important;
        font-size: 1.02rem !important;
        font-weight: 700 !important;
    }

    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 2px dashed #94A3B8;
        border-radius: 16px;
        padding: 0.9rem 1.1rem;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #0F766E;
        background: #F0FDFA;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0F766E 100%);
        color: #FFFFFF;
        padding: 2rem 2.3rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 14px 30px rgba(15, 23, 42, 0.14);
    }
    .hero-eyebrow {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #CCFBF1;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.85rem;
    }
    .hero-title {
        font-size: 2.45rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.18;
        color: #FFFFFF;
        letter-spacing: -0.025em;
    }
    .hero-sub {
        margin: 0.6rem 0 1.25rem 0;
        font-size: 1.12rem;
        color: #E2E8F0;
        max-width: 780px;
        line-height: 1.55;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.7rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #FFFFFF;
        padding: 0.45rem 1rem;
        border-radius: 999px;
        font-size: 0.98rem;
        font-weight: 600;
    }

    /* 3-Step Guide Strip */
    .steps-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin-bottom: 1.4rem;
    }
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.95rem 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: #CCFBF1;
        color: #0F766E;
        font-weight: 800;
        font-size: 1.05rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .step-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    .step-desc {
        font-size: 0.92rem;
        color: #475569;
        margin: 0.1rem 0 0 0;
    }

    /* Section Card Wrapper */
    .ui-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.15rem;
    }

    /* Prediction Result Hero Card */
    .pred-hero {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border: 2px solid #10B981;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.12);
    }
    .pred-eyebrow {
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #047857;
        margin-bottom: 0.35rem;
    }
    .pred-main {
        font-size: 2.35rem;
        font-weight: 800;
        color: #064E3B;
        line-height: 1.15;
        margin: 0;
    }
    .pred-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-top: 0.9rem;
    }
    .pred-chip {
        background: #FFFFFF;
        border: 1px solid #A7F3D0;
        color: #065F46;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-size: 1rem;
        font-weight: 700;
    }

    /* Custom Large Probability Bars */
    .prob-row {
        margin-bottom: 0.72rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 1.03rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.28rem;
    }
    .prob-header.winner {
        font-weight: 800;
        color: #0F766E;
    }
    .prob-track {
        width: 100%;
        height: 13px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        background: #94A3B8;
    }
    .prob-fill.winner {
        background: linear-gradient(90deg, #0F766E 0%, #10B981 100%);
    }

    /* Sidebar Model Cards */
    .sb-model {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.65rem;
    }
    .sb-model-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.25rem 0;
    }
    .sb-model-meta {
        font-size: 0.9rem;
        color: #334155;
        margin: 0;
    }
    .acc-badge {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        padding: 0.12rem 0.52rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
    }

    /* Sidebar Class Grid */
    .cls-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.42rem;
    }
    .cls-chip {
        background: #F1F5F9;
        color: #0F172A;
        padding: 0.38rem 0.55rem;
        border-radius: 8px;
        font-size: 0.92rem;
        font-weight: 600;
    }

    /* Compare Cards */
    .cmp-card {
        background: #FFFFFF;
        border: 1.5px solid #E2E8F0;
        border-radius: 18px;
        padding: 1.35rem 1.35rem 1.15rem 1.35rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.8rem;
    }
    .cmp-rank {
        display: inline-block;
        background: #0F172A;
        color: #FFFFFF;
        font-size: 0.84rem;
        font-weight: 700;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .cmp-rank.top {
        background: #0F766E;
    }
    .cmp-pred {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.4rem 0 0.2rem 0;
    }
    .cmp-sub {
        font-size: 0.96rem;
        color: #475569;
        margin-bottom: 0.9rem;
    }

    /* Agreement Banners */
    .agree-ok {
        background: #DCFCE7;
        color: #14532D;
        padding: 1rem 1.35rem;
        border-radius: 14px;
        font-size: 1.15rem;
        font-weight: 700;
        border: 1.5px solid #86EFAC;
        text-align: center;
    }
    .agree-mix {
        background: #FEF3C7;
        color: #78350F;
        padding: 1rem 1.35rem;
        border-radius: 14px;
        font-size: 1.12rem;
        font-weight: 700;
        border: 1.5px solid #FCD34D;
        text-align: center;
    }

    /* KPI Stat Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.94rem;
        font-weight: 600;
        color: #475569;
        margin: 0;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0F766E;
        margin: 0.25rem 0 0 0;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.9rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
    }

    /* Info Strip */
    .model-info-strip {
        background: #F0FDFA;
        border: 1px solid #99F6E4;
        border-radius: 12px;
        padding: 0.85rem 1.15rem;
        font-size: 0.98rem;
        color: #134E4A;
        margin: 0.65rem 0 1rem 0;
    }

    /* Plot Card Title */
    .plot-title {
        font-size: 1.16rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.2rem 0;
    }
    .plot-cat {
        display: inline-block;
        background: #E0F2FE;
        color: #0369A1;
        font-size: 0.84rem;
        font-weight: 700;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .plot-desc {
        font-size: 0.98rem;
        color: #334155;
        margin-top: 0.55rem;
        line-height: 1.5;
    }

    /* Mobile Responsive Tweaks */
    @media (max-width: 768px) {
        .steps-row { grid-template-columns: 1fr; }
        .hero-title { font-size: 1.85rem; }
        .pred-main { font-size: 1.85rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helpers & Cached Loaders ──────────────────────────────────────────────────
@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"class_names": DEFAULT_CLASS_NAMES, "models": [], "original_notebook_results": DEFAULT_BENCHMARK_RESULTS}


@st.cache_resource(show_spinner="Loading AI model...")
def load_keras_model(model_path_str: str):
    return keras.models.load_model(model_path_str, compile=False)


@st.cache_data(show_spinner="Loading CIFAR-10 sample images...")
def load_cifar10_test_samples():
    _, (x_test, y_test) = keras.datasets.cifar10.load_data()
    return x_test, y_test.flatten()


def preprocess_image(pil_img: Image.Image, input_size, preprocessing: str):
    img_rgb = pil_img.convert("RGB")
    h, w = int(input_size[0]), int(input_size[1])
    resized = img_rgb.resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if preprocessing == "mobilenet_v2":
        batch = keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    else:
        batch = arr / 255.0

    batch = np.expand_dims(batch, axis=0)
    return resized, batch


def predict_single(model_info: dict, pil_img: Image.Image):
    model_path = MODELS_DIR / model_info["filename"]
    model = load_keras_model(str(model_path))
    resized_img, batch = preprocess_image(
        pil_img, model_info["input_size"], model_info["preprocessing"]
    )
    t0 = time.perf_counter()
    probs = model.predict(batch, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return resized_img, probs, elapsed_ms


def render_prob_bars(probs: np.ndarray, class_names: list[str], top_k: int = 5):
    order = np.argsort(probs)[::-1][:top_k]
    rows_html = []
    for pos, idx in enumerate(order):
        cls = class_names[int(idx)]
        pct = float(probs[int(idx)]) * 100.0
        win_cls = "winner" if pos == 0 else ""
        rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-header {win_cls}">
                    <span>{CLASS_ICONS[cls]} {cls.title()}</span>
                    <span>{pct:.2f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill {win_cls}" style="width: {max(pct, 0.8):.2f}%"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def get_input_image(key_prefix: str, class_names: list[str]):
    """Let users upload an image, capture via live camera, or pick a CIFAR-10 sample."""
    source = st.radio(
        "Step 1 — Choose your image source:",
        ["Upload an Image", "📷 Take a Photo (Camera)", "Pick from CIFAR-10 Test Set"],
        horizontal=True,
        key=f"{key_prefix}_src",
    )

    pil_img = None
    true_label = None

    if source == "Upload an Image":
        uploaded = st.file_uploader(
            "Upload a JPG, JPEG, PNG, or WEBP image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key_prefix}_uploader",
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
    elif source == "📷 Take a Photo (Camera)":
        camera_photo = st.camera_input(
            "Snap a photo with your webcam to classify it instantly",
            key=f"{key_prefix}_camera",
        )
        if camera_photo is not None:
            pil_img = Image.open(camera_photo).convert("RGB")
    else:
        x_test, y_test = load_cifar10_test_samples()
        idx_key = f"{key_prefix}_sample_idx"
        num_key = f"{key_prefix}_num"
        prev_cls_key = f"{key_prefix}_prev_cls_filter"

        if idx_key not in st.session_state:
            st.session_state[idx_key] = 3
        if num_key not in st.session_state:
            st.session_state[num_key] = st.session_state[idx_key]

        def get_class_pool(selected_label: str):
            if selected_label == "Any Class":
                return np.arange(len(x_test))
            cls_idx = class_names.index(selected_label.split(" ", 1)[1].lower())
            return np.where(y_test == cls_idx)[0]

        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        with c1:
            filter_class = st.selectbox(
                "Filter by class (optional):",
                ["Any Class"] + [f"{CLASS_ICONS[c]} {c.title()}" for c in class_names],
                key=f"{key_prefix}_cls_filter",
            )

        # Auto-jump to a sample from the newly selected class
        if st.session_state.get(prev_cls_key) != filter_class:
            st.session_state[prev_cls_key] = filter_class
            if filter_class != "Any Class":
                pool = get_class_pool(filter_class)
                new_idx = int(pool[0])
                st.session_state[idx_key] = new_idx
                st.session_state[num_key] = new_idx

        with c2:
            if st.button("🎲 Random Sample", key=f"{key_prefix}_rand", width="stretch"):
                pool = get_class_pool(filter_class)
                new_idx = int(np.random.choice(pool))
                st.session_state[idx_key] = new_idx
                st.session_state[num_key] = new_idx

        sample_idx = st.number_input(
            "Sample Image Index (0–9999):",
            min_value=0,
            max_value=len(x_test) - 1,
            step=1,
            key=num_key,
        )
        st.session_state[idx_key] = int(sample_idx)
        pil_img = Image.fromarray(x_test[int(sample_idx)])
        true_label = class_names[int(y_test[int(sample_idx)])]

    return pil_img, true_label


# ── Load Metadata ─────────────────────────────────────────────────────────────
meta = load_metadata()
class_names = meta.get("class_names", DEFAULT_CLASS_NAMES)
exported_models = meta.get("models", [])
available_models = [m for m in exported_models if (MODELS_DIR / m["filename"]).exists()]
best_acc_pct = max((m["test_accuracy"] * 100 for m in available_models), default=0.0)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 VisionAI")
    st.markdown(
        "<p style='font-size:0.95rem; color:#475569; margin-top:-0.5rem;'>Smart CIFAR-10 Image Classifier</p>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        [
            "🔍 Image Classifier",
            "⚖️ Compare All 3 Models",
            "📊 Plots Gallery",
            "📋 Benchmarks & Info",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### 🏆 Available Models")
    if available_models:
        for m in available_models:
            st.markdown(
                f"""
                <div class="sb-model">
                    <p class="sb-model-title">#{m['rank']} {m['name']}</p>
                    <p class="sb-model-meta">
                        <span class="acc-badge">{m['test_accuracy'] * 100:.2f}% Acc</span>
                        &nbsp;·&nbsp; {m['input_size'][0]}×{m['input_size'][1]} px
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.warning("No exported `.h5` models found in `models/`. Run `work.ipynb` to export models.")

    st.divider()
    st.markdown("### 🏷️ Recognizable Classes")
    chips_html = "".join(
        f"<div class='cls-chip'>{CLASS_ICONS[c]} {c.title()}</div>" for c in class_names
    )
    st.markdown(f"<div class='cls-grid'>{chips_html}</div>", unsafe_allow_html=True)

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-eyebrow">✨ Deep Learning Image Recognition</div>
        <h1 class="hero-title">CIFAR-10 Image Classifier</h1>
        <p class="hero-sub">
            Upload any photo, snap one with your camera, or explore test images — classify objects in milliseconds and compare 3 trained AI models side by side.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">🎯 Best Accuracy: {best_acc_pct:.2f}%</span>
            <span class="hero-pill">🤖 {len(available_models)} Trained AI Models</span>
            <span class="hero-pill">📷 Live Camera Ready</span>
            <span class="hero-pill">🏷️ 10 Object Classes</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Page 1: Single-Model Classifier ───────────────────────────────────────────
if page == "🔍 Image Classifier":
    st.markdown(
        """
        <div class="steps-row">
            <div class="step-card">
                <div class="step-num">1</div>
                <div>
                    <p class="step-title">Pick an Image</p>
                    <p class="step-desc">Upload, take a photo, or pick a sample</p>
                </div>
            </div>
            <div class="step-card">
                <div class="step-num">2</div>
                <div>
                    <p class="step-title">Choose a Model</p>
                    <p class="step-desc">Switch between 3 trained CNNs</p>
                </div>
            </div>
            <div class="step-card">
                <div class="step-num">3</div>
                <div>
                    <p class="step-title">Instant Result</p>
                    <p class="step-desc">See confidence &amp; top probabilities</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not available_models:
        st.error("Exported models are missing in the `models/` folder.")
        st.stop()

    with st.container(border=True):
        labels = [
            f"#{m['rank']}  {m['name']}  —  {m['test_accuracy'] * 100:.2f}% Accuracy"
            for m in available_models
        ]
        selected_label = st.selectbox("Select AI Model:", labels)
        model_info = available_models[labels.index(selected_label)]

        st.markdown(
            f"""
            <div class="model-info-strip">
                <strong>{model_info['name']}</strong> — {model_info['description']}<br>
                Input: <strong>{model_info['input_size'][0]}×{model_info['input_size'][1]} RGB</strong>
                &nbsp;·&nbsp; Parameters: <strong>{model_info['parameters']:,}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pil_img, true_label = get_input_image("single", class_names)

    if pil_img is not None:
        resized_img, probs, elapsed_ms = predict_single(model_info, pil_img)
        top_idx = int(np.argmax(probs))
        pred_class = class_names[top_idx]
        confidence = float(probs[top_idx]) * 100.0

        st.write("")
        col_img, col_pred = st.columns([1, 1.35], gap="large")
        with col_img:
            with st.container(border=True):
                st.markdown("#### 🖼️ Input Preview")
                st.image(pil_img, width="stretch")
                st.markdown(
                    f"<p style='font-size:0.95rem; color:#475569; margin-top:0.5rem;'>Resized for model: <strong>{model_info['input_size'][0]}×{model_info['input_size'][1]} px</strong></p>",
                    unsafe_allow_html=True,
                )
                st.image(resized_img, width=140)

        with col_pred:
            st.markdown(
                f"""
                <div class="pred-hero">
                    <div class="pred-eyebrow">Predicted Object</div>
                    <p class="pred-main">{CLASS_ICONS[pred_class]} {pred_class.title()}</p>
                    <div class="pred-meta-row">
                        <span class="pred-chip">🎯 {confidence:.2f}% Confidence</span>
                        <span class="pred-chip">⚡ {elapsed_ms:.1f} ms</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if true_label is not None:
                if pred_class == true_label:
                    st.success(f"✅ **Correct match!** True label is **{CLASS_ICONS[true_label]} {true_label.upper()}**.")
                else:
                    st.error(f"❌ **Different prediction** — True label is **{CLASS_ICONS[true_label]} {true_label.upper()}**.")

            with st.container(border=True):
                st.markdown("#### Top 5 Class Probabilities")
                render_prob_bars(probs, class_names, top_k=5)

                with st.expander("View all 10 class probabilities"):
                    prob_df = pd.DataFrame({
                        "Class": [f"{CLASS_ICONS[c]} {c.title()}" for c in class_names],
                        "Probability (%)": [round(float(p) * 100, 2) for p in probs],
                    }).sort_values("Probability (%)", ascending=False)
                    st.dataframe(prob_df, width="stretch", hide_index=True)

# ── Page 2: Compare All 3 Models Side-by-Side ─────────────────────────────────
elif page == "⚖️ Compare All 3 Models":
    st.markdown("## ⚖️ Compare All 3 Models Side-by-Side")
    st.markdown(
        "<p style='font-size:1.08rem; color:#475569; margin-top:-0.5rem;'>Test the exact same image on all three AI models at once to see which one is most confident.</p>",
        unsafe_allow_html=True,
    )

    if len(available_models) < 1:
        st.error("Exported models are missing in the `models/` folder.")
        st.stop()

    with st.container(border=True):
        pil_img, true_label = get_input_image("compare", class_names)

    if pil_img is not None:
        st.write("")
        img_col, info_col = st.columns([1, 2.3], gap="large")
        with img_col:
            with st.container(border=True):
                st.image(pil_img, width="stretch")
        with info_col:
            st.markdown("### Selected Image")
            if true_label is not None:
                st.markdown(
                    f"<p style='font-size:1.3rem; font-weight:700; color:#0F172A;'>True Label: {CLASS_ICONS[true_label]} {true_label.upper()}</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<p style='font-size:1.08rem; color:#334155;'>Running inference on all 3 trained models independently.</p>",
                    unsafe_allow_html=True,
                )

            cols = st.columns(len(available_models), gap="medium")
            preds = []
            for col, m_info in zip(cols, available_models):
                _, probs, elapsed_ms = predict_single(m_info, pil_img)
                top_idx = int(np.argmax(probs))
                pred_cls = class_names[top_idx]
                conf = float(probs[top_idx]) * 100.0
                preds.append(pred_cls)
                top_badge = "top" if m_info["rank"] == 1 else ""

                with col:
                    st.markdown(
                        f"""
                        <div class="cmp-card">
                            <span class="cmp-rank {top_badge}">#{m_info['rank']} {'BEST MODEL' if m_info['rank'] == 1 else 'MODEL'}</span>
                            <h4 style="margin:0;">{m_info['name']}</h4>
                            <p class="cmp-pred">{CLASS_ICONS[pred_cls]} {pred_cls.title()}</p>
                            <p class="cmp-sub">
                                <strong>{conf:.1f}%</strong> conf · {elapsed_ms:.0f} ms<br>
                                Benchmark: <strong>{m_info['test_accuracy'] * 100:.2f}%</strong>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if true_label is not None:
                        if pred_cls == true_label:
                            st.success("Matches true label")
                        else:
                            st.error(f"Expected {true_label}")

                    render_prob_bars(probs, class_names, top_k=3)

        st.write("")
        unique_preds = set(preds)
        if len(unique_preds) == 1:
            agreed = preds[0]
            st.markdown(
                f"<div class='agree-ok'>🤝 All {len(preds)} Models Agree: {CLASS_ICONS[agreed]} {agreed.upper()}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='agree-mix'>⚠️ Mixed Predictions ({', '.join(sorted(p.title() for p in unique_preds))}) — check the confidence bars above.</div>",
                unsafe_allow_html=True,
            )

# ── Page 3: Plots Gallery ─────────────────────────────────────────────────────
elif page == "📊 Plots Gallery":
    st.markdown("## 📊 Visualisations & Training Plots")
    st.markdown(
        "<p style='font-size:1.08rem; color:#475569; margin-top:-0.5rem;'>Explore dataset samples, feature maps, training curves, confusion matrix, and accuracy comparisons.</p>",
        unsafe_allow_html=True,
    )

    available_plots = [entry for entry in PLOT_CATALOG if (PLOTS_DIR / entry[0]).exists()]
    categories = ["All Plots"] + list(dict.fromkeys(entry[1] for entry in available_plots))
    selected_cat = st.selectbox("Filter by category:", categories)

    shown = [e for e in available_plots if selected_cat == "All Plots" or e[1] == selected_cat]
    st.markdown(
        f"<p style='font-size:1rem; color:#475569; margin-bottom:1rem;'>Showing <strong>{len(shown)}</strong> of <strong>{len(available_plots)}</strong> visualisations.</p>",
        unsafe_allow_html=True,
    )

    if not shown:
        st.warning("No plots found in `plots/`. Run `work.ipynb` to generate plots.")
    else:
        for i in range(0, len(shown), 2):
            cols = st.columns(2, gap="large")
            for col, (fname, cat, title, caption) in zip(cols, shown[i : i + 2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"<p class='plot-title'>{title}</p>", unsafe_allow_html=True)
                        st.markdown(f"<span class='plot-cat'>{cat}</span>", unsafe_allow_html=True)
                        st.image(str(PLOTS_DIR / fname), width="stretch")
                        st.markdown(f"<p class='plot-desc'>{caption}</p>", unsafe_allow_html=True)

# ── Page 4: Benchmarks & Architecture Overview ────────────────────────────────
else:
    st.markdown("## 📋 Model Benchmarks & Architecture Overview")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"<div class='kpi-card'><p class='kpi-label'>Top Model Accuracy</p><p class='kpi-value'>{best_acc_pct:.2f}%</p><p class='kpi-sub'>CIFAR-10 Test Set</p></div>",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"<div class='kpi-card'><p class='kpi-label'>Deployed Models</p><p class='kpi-value'>{len(available_models)}</p><p class='kpi-sub'>Ready for instant use</p></div>",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            "<div class='kpi-card'><p class='kpi-label'>Dataset Size</p><p class='kpi-value'>60,000</p><p class='kpi-sub'>50k train · 10k test</p></div>",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"<div class='kpi-card'><p class='kpi-label'>Object Classes</p><p class='kpi-value'>{len(class_names)}</p><p class='kpi-sub'>RGB 32×32 categories</p></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    if available_models:
        st.markdown("### 🏆 Deployed Top 3 Models")
        exp_df = pd.DataFrame([
            {
                "Rank": f"#{m['rank']}",
                "Model": m["name"],
                "Input Size": f"{m['input_size'][0]}×{m['input_size'][1]}",
                "Test Accuracy (%)": round(m["test_accuracy"] * 100, 2),
                "Parameters": m["parameters"],
            }
            for m in available_models
        ])
        st.dataframe(
            exp_df.style.highlight_max(subset=["Test Accuracy (%)"], color="#BBF7D0").format({
                "Test Accuracy (%)": "{:.2f}%",
                "Parameters": "{:,}",
            }),
            width="stretch",
            hide_index=True,
        )

    bench_rows = meta.get("original_notebook_results") or DEFAULT_BENCHMARK_RESULTS
    st.markdown("### 📊 Full 6-Model Benchmark Comparison")
    bench_df = pd.DataFrame(bench_rows)
    bench_df["Test Accuracy (%)"] = (bench_df["Test Accuracy"] * 100).round(2)
    bench_df = bench_df.drop(columns=["Test Accuracy"])
    st.dataframe(
        bench_df.style.highlight_max(subset=["Test Accuracy (%)"], color="#BBF7D0").format({
            "Test Accuracy (%)": "{:.2f}%",
            "Parameters": "{:,}",
        }),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2, gap="large")
    if (PLOTS_DIR / "18_all_models_comparison.png").exists():
        with c1:
            with st.container(border=True):
                st.markdown("<p class='plot-title'>All 6 Models Accuracy</p>", unsafe_allow_html=True)
                st.image(str(PLOTS_DIR / "18_all_models_comparison.png"), width="stretch")
    if (PLOTS_DIR / "19_exported_top3_models.png").exists():
        with c2:
            with st.container(border=True):
                st.markdown("<p class='plot-title'>Top 3 Models Overview</p>", unsafe_allow_html=True)
                st.image(str(PLOTS_DIR / "19_exported_top3_models.png"), width="stretch")

    st.write("")
    st.markdown("### 🧠 Pipeline & Architecture Highlights")
    h1, h2 = st.columns(2, gap="large")
    with h1:
        with st.container(border=True):
            st.markdown(
                """
                - **Dataset & Preprocessing:** 60,000 CIFAR-10 RGB images, normalized scaling, and one-hot encoded labels.
                - **Convolution, Padding & Strides:** 2D edge detection, VALID vs SAME padding, stride downsampling, and feature map inspection.
                - **Pooling & CNN Design:** MaxPooling vs AveragePooling, LeNet-5 (62K params), and compact VGG-style CNN (175K params).
                """
            )
    with h2:
        with st.container(border=True):
            st.markdown(
                """
                - **Training & Evaluation:** `EarlyStopping` + `ReduceLROnPlateau` callbacks, training curves, confusion matrix, and error analysis.
                - **Data Augmentation:** `ImageDataGenerator` transforms and in-model Keras augmentation layers.
                - **Transfer Learning:** MobileNetV2 Feature Extraction, Top-30 layer Fine-Tuning, and ResNet residual skip block.
                """
            )
