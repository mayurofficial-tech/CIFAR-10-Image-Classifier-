"""
CIFAR-10 Deep Learning Image Classifier
Streamlit Web Application:
  - Classify uploaded images, live camera photos, or CIFAR-10 samples using the Top 3 trained models
  - Compare all 3 models side-by-side
  - Browse visualisations and training curves from ./plots/
  - View model accuracy comparison & architecture overview
"""

import json
import os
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

# ── Paths ─────────────────────────────────────────────────────────────────────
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

PLOT_CATALOG = [
    ("01_cifar10_samples_grid.png", "Dataset & Preprocessing", "CIFAR-10 — 5 Samples per Class (5×10 Grid)",
     "Shows 5 sample images from each of the 10 classes. Visually similar pairs like cat/dog and automobile/truck are the hardest for CNNs."),
    ("02_pixel_dist_before_norm.png", "Dataset & Preprocessing", "Pixel Distribution Before Normalisation",
     "Raw uint8 pixel values span [0, 255] roughly uniformly."),
    ("03_pixel_dist_after_norm.png", "Dataset & Preprocessing", "Pixel Distribution After Normalisation",
     "Scaled float32 pixel values lie in [0, 1] for faster and more stable gradient descent convergence."),
    ("04_manual_convolution.png", "Convolution & Padding", "Manual 2D Convolution (Edge Detection Kernel)",
     "Original grayscale CIFAR-10 image vs output after applying a 3×3 Laplacian edge-detection kernel via scipy.signal.convolve2d."),
    ("05_zero_padded_image.png", "Convolution & Padding", "Zero Padding Demonstration (32×32 → 34×34)",
     "SAME padding adds a 1-pixel zero border around the image so a 3×3 filter preserves spatial dimensions."),
    ("06_feature_maps_16.png", "Convolution & Padding", "16 Conv2D Feature Maps (4×4 Grid)",
     "Individual filter responses from a single Conv2D(16, 3×3, padding='same') layer."),
    ("07_feature_maps_before_pooling.png", "Pooling & Feature Maps", "Feature Maps Before Pooling (32×32)",
     "Full-resolution feature maps prior to spatial downsampling."),
    ("08_feature_maps_after_avgpool.png", "Pooling & Feature Maps", "Feature Maps After AveragePooling2D (16×16)",
     "AveragePooling takes the mean over each 2×2 window, producing smoother and less sharp maps."),
    ("09_feature_maps_after_maxpool.png", "Pooling & Feature Maps", "Feature Maps After MaxPooling2D (16×16)",
     "MaxPooling retains the strongest activation in each 2×2 window, providing translation invariance."),
    ("10_cnn_training_curves.png", "Baseline CNN", "Baseline Custom CNN Training Curves",
     "Training vs validation loss and accuracy with EarlyStopping (restoring best weights) and ReduceLROnPlateau."),
    ("11_cnn_confusion_matrix.png", "Baseline CNN", "Baseline CNN Confusion Matrix (10×10)",
     "Highlights top confused pairs: cat ↔ dog (256), bird ↔ deer (141), and automobile ↔ truck (112)."),
    ("12_cnn_misclassified_images.png", "Baseline CNN", "10 Misclassified CIFAR-10 Images",
     "Examples where low 32×32 resolution compresses distinguishing details between visually similar classes."),
    ("13_data_augmentation_grid.png", "Data Augmentation", "Data Augmentation — Original + 9 Random Transforms",
     "ImageDataGenerator applies rotation, shift, horizontal flip, and zoom to expand the effective training set."),
    ("14_cnn_vs_augmented_curves.png", "Data Augmentation", "CNN No-Aug vs ImageDataGenerator Curves",
     "Augmented CNN exhibits a smaller train/validation gap (less overfitting) and stronger generalization."),
    ("15_augmentation_accuracy_comparison.png", "Data Augmentation", "Augmentation Methods Accuracy Comparison",
     "Test accuracy comparison: Original CNN vs ImageDataGenerator vs Modern Keras Augmentation Layers."),
    ("16_mobilenetv2_fe_curves.png", "Transfer Learning & Comparison", "MobileNetV2 Feature Extraction Curves",
     "Training curves for frozen MobileNetV2 base with a custom Dense classification head."),
    ("17_mobilenetv2_fe_ft_combined_curves.png", "Transfer Learning & Comparison", "MobileNetV2 FE + Fine-Tuning Combined Curves (Baseline Run)",
     "Concatenated Feature Extraction and Fine-Tuning training history."),
    ("17_mobilenetv2_fixed_fe_ft_curves.png", "Transfer Learning & Comparison", "MobileNetV2 FE + Fine-Tuning Curves (Deployed Model)",
     "Trained with [-1, 1] MobileNetV2 preprocessing and top-30 layer fine-tuning."),
    ("18_all_models_comparison.png", "Transfer Learning & Comparison", "All 6 Models Test Accuracy Comparison",
     "Side-by-side accuracy chart across LeNet-5, Custom CNN variants, and MobileNetV2 models."),
    ("19_exported_top3_models.png", "Transfer Learning & Comparison", "Top 3 Deployed Models Test Accuracy",
     "Test accuracy of the 3 models loaded inside this application."),
]

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0d9488 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .pred-badge {
        background: #ecfdf5;
        border: 1.5px solid #10b981;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin: 0.6rem 0;
        color: #065f46;
    }
    .pred-badge .label {
        font-size: 1.35rem;
        font-weight: 700;
    }
    .pred-badge .conf {
        font-size: 0.95rem;
        color: #047857;
    }
    .agree-ok {
        background: #dcfce7;
        color: #166534;
        padding: 0.55rem 0.9rem;
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid #86efac;
    }
    .agree-mix {
        background: #fef3c7;
        color: #92400e;
        padding: 0.55rem 0.9rem;
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid #fcd34d;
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
    return {"class_names": DEFAULT_CLASS_NAMES, "models": [], "original_notebook_results": []}


@st.cache_resource(show_spinner="Loading exported deep learning model...")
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


def get_input_image(key_prefix: str, class_names: list[str]):
    """Allow user to upload their own image, capture from camera, or select a CIFAR-10 test image."""
    source = st.radio(
        "Choose image source:",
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
            "Take a photo using your webcam to classify it",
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

        c1, c2 = st.columns([2, 1])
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
            st.write("")
            st.write("")
            if st.button("🎲 Random Sample", key=f"{key_prefix}_rand"):
                pool = get_class_pool(filter_class)
                new_idx = int(np.random.choice(pool))
                st.session_state[idx_key] = new_idx
                st.session_state[num_key] = new_idx

        sample_idx = st.number_input(
            "CIFAR-10 Test Image Index (0–9999):",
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

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-card">
        <h1>🧠 CIFAR-10 Image Classifier</h1>
        <p>Deep Learning &amp; Transfer Learning — Upload, Capture with Camera, Compare Top 3 Models &amp; Explore Visualisations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📌 Navigation")
    page = st.radio(
        "Go to:",
        [
            "🔍 Image Classifier",
            "⚖️ Compare All 3 Models",
            "📊 Plots Gallery",
            "📋 Results & Summary",
        ],
    )

    st.divider()
    st.subheader("🏆 Exported Top 3 Models")
    if available_models:
        for m in available_models:
            st.markdown(
                f"**#{m['rank']} {m['name']}**  \n"
                f"Acc: `{m['test_accuracy'] * 100:.2f}%` · Input: `{m['input_size'][0]}×{m['input_size'][1]}`  \n"
                f"Params: `{m['parameters']:,}`"
            )
    else:
        st.warning("No exported `.h5` models found in `models/`. Run `train_and_export_models.py` first.")

    st.divider()
    st.subheader("🏷️ 10 CIFAR-10 Classes")
    st.caption("  ".join(f"{CLASS_ICONS[c]} {c.title()}" for c in class_names))

# ── Page 1: Single-Model Classifier ───────────────────────────────────────────
if page == "🔍 Image Classifier":
    st.subheader("Classify an Image Using Any of the Top 3 Exported Models")
    if not available_models:
        st.error("Exported models are missing in the `models/` folder.")
        st.stop()

    selected_label = st.selectbox(
        "Select exported model:",
        [
            f"#{m['rank']} {m['name']} — {m['test_accuracy'] * 100:.2f}% Test Acc"
            for m in available_models
        ],
    )
    selected_idx = [
        f"#{m['rank']} {m['name']} — {m['test_accuracy'] * 100:.2f}% Test Acc"
        for m in available_models
    ].index(selected_label)
    model_info = available_models[selected_idx]

    st.info(
        f"**{model_info['name']}** · {model_info['description']}  \n"
        f"File: `models/{model_info['filename']}` · Input Shape: `({model_info['input_size'][0]}, {model_info['input_size'][1]}, 3)` · "
        f"Preprocessing: `{model_info['preprocessing']}`"
    )

    pil_img, true_label = get_input_image("single", class_names)

    if pil_img is not None:
        resized_img, probs, elapsed_ms = predict_single(model_info, pil_img)
        top_idx = int(np.argmax(probs))
        pred_class = class_names[top_idx]
        confidence = float(probs[top_idx]) * 100.0

        col_img, col_pred = st.columns([1, 1.3], gap="large")
        with col_img:
            st.image(pil_img, caption="Original Input Image", width="stretch")
            st.image(
                resized_img,
                caption=f"Model Input ({model_info['input_size'][0]}×{model_info['input_size'][1]})",
                width=180,
            )

        with col_pred:
            st.markdown(
                f"""
                <div class="pred-badge">
                    <div class="label">{CLASS_ICONS[pred_class]} Prediction: {pred_class.upper()}</div>
                    <div class="conf">Confidence: <strong>{confidence:.2f}%</strong> · Inference: {elapsed_ms:.1f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if true_label is not None:
                if pred_class == true_label:
                    st.success(f"✅ Correct! True label is **{CLASS_ICONS[true_label]} {true_label.upper()}**.")
                else:
                    st.error(f"❌ Mismatch — True label is **{CLASS_ICONS[true_label]} {true_label.upper()}**.")

            prob_df = pd.DataFrame({
                "Class": [f"{CLASS_ICONS[c]} {c.title()}" for c in class_names],
                "Probability (%)": [round(float(p) * 100, 2) for p in probs],
            }).sort_values("Probability (%)", ascending=False)

            st.markdown("#### Class Probabilities")
            st.bar_chart(prob_df.set_index("Class")["Probability (%)"], height=260)

            with st.expander("View Top-5 Exact Probabilities"):
                st.dataframe(prob_df.head(5), width="stretch", hide_index=True)

# ── Page 2: Compare All 3 Models Side-by-Side ─────────────────────────────────
elif page == "⚖️ Compare All 3 Models":
    st.subheader("Side-by-Side Prediction Comparison — All 3 Exported Models")
    if len(available_models) < 1:
        st.error("Exported models are missing in the `models/` folder.")
        st.stop()

    pil_img, true_label = get_input_image("compare", class_names)

    if pil_img is not None:
        img_col, info_col = st.columns([1, 2])
        with img_col:
            st.image(pil_img, caption="Input Image", width=220)
        with info_col:
            if true_label is not None:
                st.markdown(f"### True Label: {CLASS_ICONS[true_label]} **{true_label.upper()}**")
            else:
                st.markdown("### Captured / Uploaded Image Comparison")
            st.caption("All 3 exported models run inference independently on the exact same image.")

        cols = st.columns(len(available_models))
        preds = []
        for col, m_info in zip(cols, available_models):
            _, probs, elapsed_ms = predict_single(m_info, pil_img)
            top_idx = int(np.argmax(probs))
            pred_cls = class_names[top_idx]
            conf = float(probs[top_idx]) * 100.0
            preds.append(pred_cls)

            with col:
                st.markdown(f"#### #{m_info['rank']} {m_info['name']}")
                st.caption(f"Test Acc: `{m_info['test_accuracy'] * 100:.2f}%` · Time: `{elapsed_ms:.1f} ms`")
                st.metric(
                    label="Predicted Class",
                    value=f"{CLASS_ICONS[pred_cls]} {pred_cls.title()}",
                    delta=f"{conf:.1f}% confidence",
                )
                if true_label is not None:
                    if pred_cls == true_label:
                        st.success("Matches true label")
                    else:
                        st.error(f"Wrong (true: {true_label})")

                top3_idx = np.argsort(probs)[::-1][:3]
                for i in top3_idx:
                    st.write(f"{CLASS_ICONS[class_names[i]]} **{class_names[i].title()}** — `{probs[i]*100:.1f}%`")
                    st.progress(float(probs[i]))

        unique_preds = set(preds)
        st.divider()
        if len(unique_preds) == 1:
            agreed = preds[0]
            st.markdown(
                f"<div class='agree-ok'>🤝 All {len(preds)} models agree on: {CLASS_ICONS[agreed]} {agreed.upper()}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='agree-mix'>⚠️ Models disagree ({', '.join(sorted(p.title() for p in unique_preds))}) — inspect confidence scores above.</div>",
                unsafe_allow_html=True,
            )

# ── Page 3: Plots Gallery ─────────────────────────────────────────────────────
elif page == "📊 Plots Gallery":
    st.subheader("Project Plots & Visualisations Gallery (`plots/` folder)")

    available_plots = [entry for entry in PLOT_CATALOG if (PLOTS_DIR / entry[0]).exists()]
    categories = ["All Plots"] + sorted(list(dict.fromkeys(entry[1] for entry in available_plots)))
    selected_cat = st.selectbox("Filter by section:", categories)

    shown = [e for e in available_plots if selected_cat == "All Plots" or e[1] == selected_cat]
    st.caption(f"Showing **{len(shown)}** of **{len(available_plots)}** saved plots from `{PLOTS_DIR}`.")

    if not shown:
        st.warning("No plots found in `plots/`. Run `train_and_export_models.py` to generate plots.")
    else:
        for i in range(0, len(shown), 2):
            cols = st.columns(2, gap="medium")
            for col, (fname, cat, title, caption) in zip(cols, shown[i : i + 2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.caption(f"{cat} · `plots/{fname}`")
                        st.image(str(PLOTS_DIR / fname), width="stretch")
                        st.write(caption)

# ── Page 4: Results & Project Summary ─────────────────────────────────────────
else:
    st.subheader("Model Benchmarks & Architecture Overview")

    if available_models:
        st.markdown("### 🏆 Exported Top 3 Models (Used in This App)")
        exp_df = pd.DataFrame([
            {
                "Rank": f"#{m['rank']}",
                "Model": m["name"],
                "File": f"models/{m['filename']}",
                "Input Size": f"{m['input_size'][0]}×{m['input_size'][1]}",
                "Preprocessing": m["preprocessing"],
                "Test Accuracy (%)": round(m["test_accuracy"] * 100, 2),
                "Parameters": m["parameters"],
            }
            for m in available_models
        ])
        st.dataframe(
            exp_df.style.highlight_max(subset=["Test Accuracy (%)"], color="#bbf7d0").format({
                "Test Accuracy (%)": "{:.2f}%",
                "Parameters": "{:,}",
            }),
            width="stretch",
            hide_index=True,
        )

    orig_rows = meta.get("original_notebook_results", [])
    if orig_rows:
        st.markdown("### 📊 Full 6-Model Benchmark Comparison")
        orig_df = pd.DataFrame(orig_rows)
        orig_df["Test Accuracy (%)"] = (orig_df["Test Accuracy"] * 100).round(2)
        orig_df = orig_df.drop(columns=["Test Accuracy"])
        st.dataframe(
            orig_df.style.highlight_max(subset=["Test Accuracy (%)"], color="#bbf7d0").format({
                "Test Accuracy (%)": "{:.2f}%",
                "Parameters": "{:,}",
            }),
            width="stretch",
            hide_index=True,
        )

    if (PLOTS_DIR / "18_all_models_comparison.png").exists():
        st.image(str(PLOTS_DIR / "18_all_models_comparison.png"), caption="All 6 Models — Benchmark Test Accuracy", width="stretch")
    if (PLOTS_DIR / "19_exported_top3_models.png").exists():
        st.image(str(PLOTS_DIR / "19_exported_top3_models.png"), caption="Top 3 Exported Models — Verified Test Accuracy", width="stretch")

    st.divider()
    st.markdown("### 🧠 Architecture & Pipeline Overview")
    st.markdown(
        """
        1. **Dataset & Preprocessing:** CIFAR-10 dataset (50k training / 10k test RGB images across 10 classes), normalized pixel scaling, and one-hot encoded labels.
        2. **Convolution, Padding & Strides:** 2D edge-detection convolution, VALID vs SAME padding behavior, stride downsampling, and Conv2D feature map inspection.
        3. **Pooling & CNN Architectures:** MaxPooling vs AveragePooling, LeNet-5 (62,006 params), and a compact VGG-style Custom CNN (175,018 params).
        4. **Training & Evaluation:** `EarlyStopping` + `ReduceLROnPlateau` callbacks, training curves, 10×10 confusion matrix, and misclassified sample analysis.
        5. **Data Augmentation:** `ImageDataGenerator` transforms and in-model Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`).
        6. **Transfer Learning:** MobileNetV2 Feature Extraction and Top-30 layer Fine-Tuning, plus a Functional API ResNet residual block.
        """
    )
