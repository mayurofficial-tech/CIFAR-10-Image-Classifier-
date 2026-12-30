<p align="center">
  <img src="assets/darkroom_header.svg" alt="CIFAR-10 CNN from Scratch" width="100%" />
</p>

<p align="center">
  <a href="https://youtu.be/arPJvPL5wTs"><b>🎥 &nbsp;WATCH VIDEO</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://cifar10-image-classifier-by-mm.streamlit.app/"><b>🚀 &nbsp;OPEN LIVE APP</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="DL_PR4A.html"><b>📄 &nbsp;HTML REPORT</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="work.ipynb"><b>📓 &nbsp;NOTEBOOK</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
</p>

---

## 🎞️ CONTACT SHEET

```text
┌──────────────────────────────────────────────────────────────┐
│  PROJECT     A · CNN from Scratch (CIFAR-10)                 │
│  COURSE      Red & White Skill Education                     │
│  REPORT      Deep Learning Practical Report 3 (PR 3)         │
│  AUTHOR      Mayur Makwana                                   │
│  DATASET     CIFAR-10 · 60,000 RGB images · 32x32x3          │
│  CLASSES     10  (5,000 train + 1,000 test per class)        │
│  BEST MODEL  MobileNetV2 Fine-Tuned · 88.67%                 │
│  DEPLOYED    Streamlit app with top 3 models                 │
└──────────────────────────────────────────────────────────────┘
```

This project builds, compares, and deploys **CNN architectures on the CIFAR-10 dataset** using TensorFlow/Keras, including a complete Jupyter Notebook (`work.ipynb`), saved visualisations (`plots/`), exported top-3 trained models (`models/`), and an interactive **Streamlit Web App (`app.py`)**.

---

## 🖼️ THE FILM ROLL (Dataset: CIFAR-10)

- **Source:** Built into Keras (`tensorflow.keras.datasets.cifar10.load_data()`)
- **Total images:** 60,000 RGB colour images (`32 × 32 × 3`)
- **Split:** 50,000 training images (5,000/class) · 10,000 test images (1,000/class)

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ✈️ | 🚗 | 🐦 | 🐱 | 🦌 | 🐶 | 🐸 | 🐴 | 🚢 | 🚚 |
| airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |

**Preprocessing**

| Model type | Input | Scaling |
|---|---|---|
| Scratch CNNs | `32×32` | Normalised to `[0, 1]` (`float32`) |
| MobileNetV2 | resized to `96×96` | `[-1, 1]` via `mobilenet_v2.preprocess_input` |

Labels are one-hot encoded to `(N, 10)`.

---

## 🧪 DEVELOPING STAGES (Topics & Tasks)

| Task | Focus | What was done |
|:-:|---|---|
| **A1** | 📊 **Data Loading, EDA & Preprocessing** | 5×10 sample grid, pixel intensity histograms before/after normalisation, one-hot encoding, and CNN vs ANN comparison (spatial structure, translation invariance, parameter sharing). |
| **A2** | 🔍 **Convolution, Padding & Strides** | Manual 3×3 edge-detection convolution (`scipy.signal.convolve2d`), VALID vs SAME padding output-size formula, stride=1 vs stride=2 downsampling, and 16 Conv2D feature maps in a 4×4 grid. |
| **A3** | 🏗️ **Pooling, Flatten & CNN Architecture** | MaxPooling vs AveragePooling feature maps (`32×32 → 16×16`), Flatten shape check (`4096`), LeNet-5 (62,006 params with manual calculation verification), and modern VGG-style custom CNN (175,018 params < 2M). |
| **A4** | 🔁 **Backpropagation & Training** | Complete backprop derivation (forward pass, conv gradients, max-location switch in MaxPool, equal split in AvgPool, reshape in Flatten), `EarlyStopping` + `ReduceLROnPlateau`, annotated training curves, 10×10 confusion matrix, top-3 confused pairs (`cat↔dog`, `bird↔deer`, `automobile↔truck`), and 10 misclassified samples grid. |
| **A5** | 🎨 **Data Augmentation** | `ImageDataGenerator` 9-transform grid, retraining comparison (no-aug vs aug), and modern Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`). |
| **A6** | 🚀 **Transfer Learning & Residual Block** | MobileNetV2 Feature Extraction and Fine-Tuning (top 30 layers unfrozen at `lr=1e-5`), full 6-model comparison table & bar chart, Functional API ResNet residual skip-connection block, and top-3 model export. |

---

## 🏆 HALL OF FAME (Exported Top 3 Models, used in the Streamlit app)

| Rank | Model | File | Input Size | Test Accuracy | Parameters |
|:-:|---|---|---|---:|---:|
| 🥇 | **MobileNetV2 Fine-Tuned** | `models/mobilenetv2_finetuned.h5` | `96×96` (`[-1, 1]`) | **88.67%** | 2,423,242 |
| 🥈 | **CNN Scratch + ImageDataGenerator** | `models/cnn_scratch_aug.h5` | `32×32` (`[0, 1]`) | **81.86%** | 175,018 |
| 🥉 | **CNN + Keras Aug Layers** | `models/cnn_keras_aug.h5` | `32×32` (`[0, 1]`) | **75.22%** | 175,018 |

```text
  MobileNetV2 Fine-Tuned            ████████████████████████████████░░░░  88.67%
  CNN Scratch + ImageDataGenerator  █████████████████████████████░░░░░░░  81.86%
  CNN + Keras Aug Layers            ███████████████████████████░░░░░░░░░  75.22%
```

---

## 📈 ORIGINAL NOTEBOOK: 6-MODEL RESULTS

| Model | Architecture | Augmentation | Transfer Learning | Test Accuracy | Parameters |
|---|---|---|---|---:|---:|
| LeNet-5 | LeNet-5 | No | No | 43.37% | 62,006 |
| CNN Scratch No Aug | Custom CNN | No | No | 78.39% | 175,018 |
| **CNN Scratch + Aug** | Custom CNN | ImageDataGenerator | No | **84.84%** | 175,018 |
| CNN + Keras Aug Layers | Custom CNN | Keras Layers | No | 78.64% | 175,018 |
| MobileNetV2 Feature Extraction | MobileNetV2 | No | Feature Extraction | 78.08% | 2,423,242 |
| MobileNetV2 Fine-Tuned | MobileNetV2 | No | Fine-Tuning | 83.75% | 2,423,242 |

```text
  LeNet-5                       █████████████████░░░░░░░░░░░░░░░░░░░░░░░  43.37%
  CNN Scratch No Aug            ███████████████████████████████░░░░░░░░░  78.39%
  CNN Scratch + Aug             ██████████████████████████████████░░░░░░  84.84%
  CNN + Keras Aug Layers        ███████████████████████████████░░░░░░░░░  78.64%
  MobileNetV2 Feat. Extraction  ███████████████████████████████░░░░░░░░░  78.08%
  MobileNetV2 Fine-Tuned        ██████████████████████████████████░░░░░░  83.75%
```

> [!WARNING]
> **Audit note:** Two bugs were discovered and fixed in the notebook's MobileNetV2 section:
>
> 1. `x_Train_r = preprocess_input(x_train_r)` / `x_test_r - preprocess_input(x_test_r)`: a variable typo and a `-` operator, plus missing `* 255.0` scaling before `preprocess_input`.
> 2. `base_model.layers[:30]` froze the *bottom* 30 layers instead of keeping only the *top* 30 unfrozen (`base_model.layers[:-30]`).
>
> Both are fixed in `work.ipynb` and reflected in the exported models in `models/`.

---

## 🖼️ DARKROOM PRINTS (Key Plots in `plots/`)

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/01_cifar10_samples_grid.png" alt="CIFAR-10 Sample Grid" /><br>
  <sub><b>Figure 1</b> · CIFAR-10, 5 samples per class</sub>
</td>
<td width="50%" align="center">
  <img src="plots/06_feature_maps_16.png" alt="16 Feature Maps" /><br>
  <sub><b>Figure 2</b> · 16 Conv2D feature maps (4×4 grid)</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="plots/10_cnn_training_curves.png" alt="CNN Training Curves" /><br>
  <sub><b>Figure 3</b> · Baseline custom CNN training and validation curves</sub>
</td>
<td width="50%" align="center">
  <img src="plots/11_cnn_confusion_matrix.png" alt="Confusion Matrix" /><br>
  <sub><b>Figure 4</b> · Baseline custom CNN 10×10 confusion matrix</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="plots/13_data_augmentation_grid.png" alt="Data Augmentation Grid" /><br>
  <sub><b>Figure 5</b> · ImageDataGenerator: original + 9 random transformations</sub>
</td>
<td width="50%" align="center">
  <img src="plots/18_all_models_comparison.png" alt="All 6 Models Comparison" /><br>
  <sub><b>Figure 6</b> · All 6 models, test accuracy comparison</sub>
</td>
</tr>
</table>

---

## 🚀 LIVE DEMO: STREAMLIT APP

```bash
# 1. Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit app
streamlit run app.py
```

| Tab | What it does |
|---|---|
| 🔍 **Image Classifier** | Upload an image, capture a live photo via **Camera**, or pick a CIFAR-10 test sample and classify with any of the top 3 models |
| ⚖️ **Compare All 3 Models** | Run all 3 models side-by-side with confidence scores and consensus indicator |
| 📊 **Plots Gallery** | Browse all 20 saved plots in `plots/` filtered by category |
| 📋 **Results & Summary** | Model benchmark comparison tables and architecture overview |

---

## 📁 PROJECT STRUCTURE

```text
📷 CIFAR-10-Image-Classifier-/
 ├─ 📓 work.ipynb              PR3 Project A notebook (all 6 tasks + plot & model saving)
 ├─ 📄 DL_PR4A.html            Exported HTML report of the notebook
 ├─ 📄 app.py                  Streamlit web app (Upload + Camera + 3-Model Compare + Plots Gallery)
 ├─ 📄 requirements.txt        Python dependencies (Streamlit Cloud ready)
 ├─ 📄 README.md               Project documentation
 ├─ 📁 assets/                 darkroom_header.svg (README header)
 ├─ 📁 plots/                  All saved PNG visualisations (20 charts & grids)
 └─ 📁 models/                 Exported top 3 trained Keras .h5 models + metadata JSON
     ├─ 🧠 mobilenetv2_finetuned.h5
     ├─ 🧠 cnn_scratch_aug.h5
     ├─ 🧠 cnn_keras_aug.h5
     └─ 📄 models_metadata.json
```

---

## 🧰 TOOLS & LIBRARIES

`Python 3.13` · `TensorFlow / Keras 2.22` · `NumPy` · `Pandas` · `Matplotlib` · `SciPy` · `Scikit-learn` · `Pillow` · `Streamlit` · `Jupyter Notebook`

---

## 🎥 VIDEO EXPLANATION

**[▶ Watch on YouTube](https://youtu.be/arPJvPL5wTs)**

---

<p align="center">
  <b>✍️ Mayur Makwana</b><br>
  <sub>Red &amp; White Skill Education · Deep Learning Practical Report 3 (PR 3) · Project A</sub>
</p>
