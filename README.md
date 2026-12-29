# Deep Learning PR3 — Project A: CNN from Scratch (CIFAR-10 Image Classifier)

> **Project Choice:** **Project A — CNN from Scratch (CIFAR-10 Image Classifier)**  
> **Course:** Red & White Skill Education — Deep Learning Practical Report 3 (PR 3)

This project builds, compares, and deploys CNN architectures on the **CIFAR-10** dataset using TensorFlow/Keras, including a complete Jupyter Notebook (`work.ipynb`), saved visualisations (`plots/`), exported top-3 trained models (`models/`), and an interactive **Streamlit Web App (`app.py`)**.

---

## 📁 Project Structure

```text
CIFAR-10-Image-Classifier-/
├── work.ipynb                    # PR3 Project A notebook (all 6 tasks + plot & model saving)
├── DL_PR4A.html                  # Exported HTML report of the notebook
├── app.py                        # Streamlit web app (Upload + Camera + 3-Model Compare + Plots Gallery)
├── train_and_export_models.py    # Clean script to train & export the best 3 models
├── requirements.txt              # Python dependencies (Streamlit Cloud ready)
├── README.md                     # Project documentation
├── plots/                        # All saved PNG visualisations (20 charts & grids)
└── models/                       # Exported top 3 trained Keras .h5 models + metadata JSON
    ├── mobilenetv2_finetuned.h5
    ├── cnn_scratch_aug.h5
    ├── cnn_keras_aug.h5
    └── models_metadata.json
```

---

## 📊 Dataset — CIFAR-10

- **Source:** Built into Keras (`tensorflow.keras.datasets.cifar10.load_data()`)
- **Total Images:** 60,000 RGB colour images (`32 × 32 × 3`)
- **Split:** 50,000 training images (5,000/class) · 10,000 test images (1,000/class)
- **Classes (10):** `0=airplane`, `1=automobile`, `2=bird`, `3=cat`, `4=deer`, `5=dog`, `6=frog`, `7=horse`, `8=ship`, `9=truck`
- **Preprocessing:** Normalised to `[0, 1]` (`float32`) for scratch CNNs; resized to `96×96` and scaled to `[-1, 1]` via `mobilenet_v2.preprocess_input` for MobileNetV2. Labels one-hot encoded to `(N, 10)`.

---

## 🧠 Topics & Tasks Covered

1. **Task A1 — Data Loading, EDA & Preprocessing:** 5×10 sample grid, pixel intensity histograms before/after normalisation, one-hot encoding, and CNN vs ANN comparison (spatial structure, translation invariance, parameter sharing).
2. **Task A2 — Convolution Operation, Padding & Strides:** Manual 3×3 edge-detection convolution (`scipy.signal.convolve2d`), VALID vs SAME padding output-size formula, stride=1 vs stride=2 downsampling, and 16 Conv2D feature maps in a 4×4 grid.
3. **Task A3 — Pooling, Flatten & CNN Architecture:** MaxPooling vs AveragePooling feature maps (`32×32 → 16×16`), Flatten shape check (`4096`), LeNet-5 (62,006 params with manual calculation verification), and modern VGG-style custom CNN (175,018 params < 2M).
4. **Task A4 — Backpropagation in CNN & Training:** Complete backprop derivation (forward pass, conv gradients, max-location switch in MaxPool, equal split in AvgPool, reshape in Flatten), `EarlyStopping` + `ReduceLROnPlateau`, annotated training curves, 10×10 confusion matrix, top-3 confused pairs (`cat↔dog`, `bird↔deer`, `automobile↔truck`), and 10 misclassified samples grid.
5. **Task A5 — Data Augmentation:** `ImageDataGenerator` 9-transform grid, retraining comparison (no-aug vs aug), and modern Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`).
6. **Task A6 — Transfer Learning & Residual Block:** MobileNetV2 Feature Extraction and Fine-Tuning (top 30 layers unfrozen at `lr=1e-5`), full 6-model comparison table & bar chart, Functional API ResNet residual skip-connection block, and top-3 model export.

---

## 🏆 Exported Top 3 Models (`models/` — Used in Streamlit App)

| Rank | Model | File | Input Size | Test Accuracy | Parameters |
|---|---|---|---|---:|---:|
| **#1** | MobileNetV2 Fine-Tuned | `models/mobilenetv2_finetuned.h5` | `96×96` (`[-1, 1]`) | **88.67%** | 2,423,242 |
| **#2** | CNN Scratch + ImageDataGenerator | `models/cnn_scratch_aug.h5` | `32×32` (`[0, 1]`) | **81.86%** | 175,018 |
| **#3** | CNN + Keras Aug Layers | `models/cnn_keras_aug.h5` | `32×32` (`[0, 1]`) | **75.22%** | 175,018 |

---

## 📈 Original Notebook 6-Model Results Table

| Model | Architecture | Augmentation | Transfer Learning | Test Accuracy | Parameters |
|---|---|---|---|---:|---:|
| LeNet-5 | LeNet-5 | No | No | 43.37% | 62,006 |
| CNN Scratch No Aug | Custom CNN | No | No | 78.39% | 175,018 |
| **CNN Scratch + Aug** | Custom CNN | ImageDataGenerator | No | **84.84%** | 175,018 |
| CNN + Keras Aug Layers | Custom CNN | Keras Layers | No | 78.64% | 175,018 |
| MobileNetV2 Feature Extraction | MobileNetV2 | No | Feature Extraction | 78.08% | 2,423,242 |
| MobileNetV2 Fine-Tuned | MobileNetV2 | No | Fine-Tuning | 83.75% | 2,423,242 |

> **Audit Note:** Two bugs were discovered and fixed in the notebook's MobileNetV2 section:
> - `x_Train_r = preprocess_input(x_train_r)` / `x_test_r - preprocess_input(x_test_r)` (variable typo & `-` operator, plus missing `* 255.0` scaling before `preprocess_input`).
> - `base_model.layers[:30]` froze the *bottom* 30 layers instead of keeping only the *top* 30 unfrozen (`base_model.layers[:-30]`).
> Both are fixed in `work.ipynb` and `train_and_export_models.py`!

---

## 🖼️ Key Plots (`plots/`)

![CIFAR-10 Sample Grid](plots/01_cifar10_samples_grid.png)
*Figure 1: CIFAR-10 — 5 Samples per Class.*

![16 Feature Maps](plots/06_feature_maps_16.png)
*Figure 2: 16 Conv2D Feature Maps (4×4 grid).*

![CNN Training Curves](plots/10_cnn_training_curves.png)
*Figure 3: Baseline Custom CNN Training & Validation Curves.*

![Confusion Matrix](plots/11_cnn_confusion_matrix.png)
*Figure 4: Baseline Custom CNN 10×10 Confusion Matrix.*

![Data Augmentation Grid](plots/13_data_augmentation_grid.png)
*Figure 5: ImageDataGenerator — Original + 9 Random Transformations.*

![All 6 Models Comparison](plots/18_all_models_comparison.png)
*Figure 6: All 6 Models Test Accuracy Comparison.*

---

## 🚀 How to Run the Streamlit App

```bash
# 1. Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-train & export the top 3 models
python train_and_export_models.py

# 4. Launch Streamlit app
streamlit run app.py
```

The Streamlit app includes:
- **🔍 Image Classifier:** Upload an image, capture a live photo via **Camera**, or pick a CIFAR-10 test sample and classify with any of the top 3 models.
- **⚖️ Compare All 3 Models:** Run all 3 models side-by-side with confidence scores and consensus indicator.
- **📊 Plots Gallery:** Browse all 20 saved plots in `plots/` filtered by category.
- **📋 Results & Summary:** Model benchmark comparison tables and architecture overview.

---

## 🛠️ Tools & Libraries Used

- **Python 3.13** · **TensorFlow / Keras 2.22**
- **NumPy · Pandas · Matplotlib · SciPy · Scikit-learn · Pillow**
- **Streamlit** (Interactive web deployment)
- **Jupyter Notebook**

---

## 🎥 Video Explanation

- **Link:** _Add your Google Drive / Unlisted YouTube video link here (`DL_PR4A_YourName_GRID.mp4`)_
