"""
Train and export the top 3 CIFAR-10 models for the Streamlit app (PR3 Project A).

Models exported into ./models/:
  1. mobilenetv2_finetuned.h5   (MobileNetV2 Transfer Learning, 96x96, [-1, 1] input)
  2. cnn_scratch_aug.h5         (Custom VGG-style CNN + ImageDataGenerator, 32x32, [0, 1] input)
  3. cnn_keras_aug.h5           (Custom VGG-style CNN + Keras Aug Layers, 32x32, [0, 1] input)

Also saves:
  - models/models_metadata.json (exact accuracies, param counts, input specs for app.py)
  - plots/19_exported_models_comparison.png (freshly evaluated test accuracies)
"""

import json
import math
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Reproducibility
tf.keras.utils.set_random_seed(42)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def load_cifar10():
    (x_train_raw, y_train), (x_test_raw, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train_raw.astype("float32") / 255.0
    x_test = x_test_raw.astype("float32") / 255.0
    y_train_ohe = keras.utils.to_categorical(y_train, 10)
    y_test_ohe = keras.utils.to_categorical(y_test, 10)
    return x_train_raw, x_train, y_train_ohe, x_test_raw, x_test, y_test_ohe

def build_custom_cnn(use_keras_aug=False):
    inputs = keras.Input(shape=(32, 32, 3))
    x = inputs
    if use_keras_aug:
        data_aug = keras.Sequential([
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.08),
            keras.layers.RandomZoom(0.08),
            keras.layers.RandomTranslation(0.08, 0.08),
        ], name="data_augmentation")
        x = data_aug(x)

    x = keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)

    x = keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)

    x = keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    outputs = keras.layers.Dense(10, activation="softmax")(x)

    return keras.Model(inputs=inputs, outputs=outputs)

def train_mobilenetv2_finetuned(x_train_raw, y_train_ohe, x_test_raw, y_test_ohe):
    log("=== [1/3] Training MobileNetV2 (Fixed preprocess_input + Top-30 Fine-Tuning) ===")
    t0 = time.time()
    preprocess_input = keras.applications.mobilenet_v2.preprocess_input

    def make_ds(images, labels=None, batch_size=128, shuffle=False):
        if labels is None:
            ds = tf.data.Dataset.from_tensor_slices(images)
            ds = ds.batch(batch_size).map(
                lambda x: preprocess_input(tf.image.resize(tf.cast(x, tf.float32), (96, 96))),
                num_parallel_calls=tf.data.AUTOTUNE
            ).prefetch(tf.data.AUTOTUNE)
        else:
            ds = tf.data.Dataset.from_tensor_slices((images, labels))
            if shuffle:
                ds = ds.shuffle(buffer_size=5000, seed=42)
            ds = ds.batch(batch_size).map(
                lambda x, y: (preprocess_input(tf.image.resize(tf.cast(x, tf.float32), (96, 96))), y),
                num_parallel_calls=tf.data.AUTOTUNE
            ).prefetch(tf.data.AUTOTUNE)
        return ds

    # Split 90/10 train/val without test leakage
    val_split = int(len(x_train_raw) * 0.9)
    x_tr_raw, x_va_raw = x_train_raw[:val_split], x_train_raw[val_split:]
    y_tr, y_va = y_train_ohe[:val_split], y_train_ohe[val_split:]

    # Build MobileNetV2 base (cached locally)
    base_model = keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    # Step A: Fast bottleneck feature extraction (low-RAM streaming tf.data!)
    log("Extracting MobileNetV2 GAP bottleneck features via streaming tf.data...")
    t_fe = time.time()
    feat_extractor = keras.Sequential([base_model, keras.layers.GlobalAveragePooling2D()])
    tr_feats = feat_extractor.predict(make_ds(x_tr_raw, batch_size=256), verbose=0)
    va_feats = feat_extractor.predict(make_ds(x_va_raw, batch_size=256), verbose=0)
    te_feats = feat_extractor.predict(make_ds(x_test_raw, batch_size=256), verbose=0)
    log(f"Features extracted: train={tr_feats.shape}, val={va_feats.shape}, test={te_feats.shape} (took {time.time() - t_fe:.1f}s)")

    # Train classification head quickly on extracted features
    head = keras.Sequential([
        keras.Input(shape=(1280,)),
        keras.layers.Dense(128, activation="relu", name="head_dense"),
        keras.layers.Dense(10, activation="softmax", name="head_out"),
    ], name="mobilenetv2_head")
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    es_head = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    hist_fe = head.fit(
        tr_feats, y_tr,
        epochs=25, batch_size=128,
        validation_data=(va_feats, y_va),
        callbacks=[es_head],
        verbose=2
    )
    fe_loss, fe_acc = head.evaluate(te_feats, y_test_ohe, verbose=0)
    log(f"MobileNetV2 Feature Extraction Test Accuracy: {fe_acc * 100:.2f}% (loss={fe_loss:.4f})")

    # Step B: Attach trained head weights to full MobileNetV2 model
    inputs = keras.Input(shape=(96, 96, 3))
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    outputs = keras.layers.Dense(10, activation="softmax", name="head_out")(x)
    full_model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Fine_Tuned")

    full_model.get_layer("head_dense").set_weights(head.get_layer("head_dense").get_weights())
    full_model.get_layer("head_out").set_weights(head.get_layer("head_out").get_weights())

    # Unfreeze TOP 30 layers (correctly using [:-30]!)
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    log(f"Fine-tuning top {unfrozen}/{len(base_model.layers)} MobileNetV2 layers at lr=1e-5...")

    full_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    es_ft = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    hist_ft = full_model.fit(
        make_ds(x_tr_raw, y_tr, batch_size=128, shuffle=True),
        epochs=4,
        validation_data=make_ds(x_va_raw, y_va, batch_size=128),
        callbacks=[es_ft],
        verbose=2
    )
    ft_loss, ft_acc = full_model.evaluate(make_ds(x_test_raw, y_test_ohe, batch_size=128), verbose=0)
    log(f"MobileNetV2 Fine-Tuned Test Accuracy: {ft_acc * 100:.2f}% (loss={ft_loss:.4f})")

    out_path = os.path.join(MODELS_DIR, "mobilenetv2_finetuned.h5")
    full_model.save(out_path)
    log(f"Saved {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB) in {time.time() - t0:.1f}s")

    # Save fresh FE+FT curve plot with fixed preprocessing!
    tr_acc = hist_fe.history["accuracy"] + hist_ft.history["accuracy"]
    va_acc = hist_fe.history["val_accuracy"] + hist_ft.history["val_accuracy"]
    tr_loss = hist_fe.history["loss"] + hist_ft.history["loss"]
    va_loss = hist_fe.history["val_loss"] + hist_ft.history["val_loss"]
    ft_start = len(hist_fe.history["accuracy"])
    ep_range = range(1, len(tr_acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ep_range, tr_acc, label="Train Accuracy")
    axes[0].plot(ep_range, va_acc, label="Validation Accuracy")
    axes[0].axvline(ft_start, color="red", linestyle="--", label="Fine-Tuning Start")
    axes[0].set_title(f"MobileNetV2 Fixed FE+FT — Accuracy (Test: {ft_acc*100:.2f}%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(ep_range, tr_loss, label="Train Loss")
    axes[1].plot(ep_range, va_loss, label="Validation Loss")
    axes[1].axvline(ft_start, color="red", linestyle="--", label="Fine-Tuning Start")
    axes[1].set_title("MobileNetV2 Fixed FE+FT — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "17_mobilenetv2_fixed_fe_ft_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "name": "MobileNetV2 Fine-Tuned",
        "filename": "mobilenetv2_finetuned.h5",
        "input_size": [96, 96],
        "preprocessing": "mobilenet_v2",
        "test_accuracy": float(ft_acc),
        "test_loss": float(ft_loss),
        "parameters": int(full_model.count_params()),
        "description": "ImageNet pre-trained MobileNetV2 (fixed [-1,1] scaling) with top 30 layers fine-tuned at lr=1e-5.",
        "fe_accuracy": float(fe_acc),
    }

def train_cnn_image_datagen(x_train, y_train_ohe, x_test, y_test_ohe):
    log("=== [2/3] Training Custom CNN + ImageDataGenerator ===")
    t0 = time.time()
    model = build_custom_cnn(use_keras_aug=False)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    val_split = int(len(x_train) * 0.9)
    x_tr, x_va = x_train[:val_split], x_train[val_split:]
    y_tr, y_va = y_train_ohe[:val_split], y_train_ohe[val_split:]

    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest"
    )
    datagen.fit(x_tr)

    batch_size = 128
    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=0)

    model.fit(
        datagen.flow(x_tr, y_tr, batch_size=batch_size),
        steps_per_epoch=math.ceil(len(x_tr) / batch_size),
        epochs=35,
        validation_data=(x_va, y_va),
        callbacks=[es, rlrop],
        verbose=2
    )

    test_loss, test_acc = model.evaluate(x_test, y_test_ohe, verbose=0)
    out_path = os.path.join(MODELS_DIR, "cnn_scratch_aug.h5")
    model.save(out_path)
    log(f"Saved {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB) | Test Acc: {test_acc*100:.2f}% | Time: {time.time()-t0:.1f}s")

    return {
        "name": "CNN Scratch + ImageDataGenerator",
        "filename": "cnn_scratch_aug.h5",
        "input_size": [32, 32],
        "preprocessing": "div255",
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "parameters": int(model.count_params()),
        "description": "VGG-style custom CNN (175K params) trained from scratch with ImageDataGenerator augmentation.",
    }

def train_cnn_keras_aug(x_train, y_train_ohe, x_test, y_test_ohe):
    log("=== [3/3] Training Custom CNN + Keras Augmentation Layers ===")
    t0 = time.time()
    model = build_custom_cnn(use_keras_aug=True)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=0)

    model.fit(
        x_train, y_train_ohe,
        batch_size=128,
        epochs=35,
        validation_split=0.1,
        callbacks=[es, rlrop],
        verbose=2
    )

    test_loss, test_acc = model.evaluate(x_test, y_test_ohe, verbose=0)
    out_path = os.path.join(MODELS_DIR, "cnn_keras_aug.h5")
    model.save(out_path)
    log(f"Saved {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB) | Test Acc: {test_acc*100:.2f}% | Time: {time.time()-t0:.1f}s")

    # Verify reload works cleanly with compile=False!
    reloaded = keras.models.load_model(out_path, compile=False)
    _ = reloaded.predict(x_test[:2], verbose=0)
    log("Verified reload of cnn_keras_aug.h5 with compile=False OK!")

    return {
        "name": "CNN + Keras Aug Layers",
        "filename": "cnn_keras_aug.h5",
        "input_size": [32, 32],
        "preprocessing": "div255",
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "parameters": int(model.count_params()),
        "description": "Custom CNN (175K params) with built-in Keras RandomFlip/Rotation/Zoom/Translation layers.",
    }

def main():
    t_start = time.time()
    log("Loading CIFAR-10 dataset...")
    x_train_raw, x_train, y_train_ohe, x_test_raw, x_test, y_test_ohe = load_cifar10()

    meta_models = []
    meta_models.append(train_mobilenetv2_finetuned(x_train_raw, y_train_ohe, x_test_raw, y_test_ohe))
    meta_models.append(train_cnn_image_datagen(x_train, y_train_ohe, x_test, y_test_ohe))
    meta_models.append(train_cnn_keras_aug(x_train, y_train_ohe, x_test, y_test_ohe))

    # Sort descending by test accuracy & assign ranks
    meta_models.sort(key=lambda m: m["test_accuracy"], reverse=True)
    for rank, m in enumerate(meta_models, start=1):
        m["rank"] = rank

    metadata = {
        "class_names": CLASS_NAMES,
        "models": meta_models,
        "original_notebook_results": [
            {"Model": "LeNet-5", "Architecture": "LeNet-5", "Augmentation": "No", "Transfer Learning": "No", "Test Accuracy": 0.4337, "Parameters": 62006},
            {"Model": "CNN Scratch No Aug", "Architecture": "Custom CNN", "Augmentation": "No", "Transfer Learning": "No", "Test Accuracy": 0.7839, "Parameters": 175018},
            {"Model": "CNN Scratch + Aug", "Architecture": "Custom CNN", "Augmentation": "ImageDataGenerator", "Transfer Learning": "No", "Test Accuracy": 0.8484, "Parameters": 175018},
            {"Model": "CNN + Keras Aug Layers", "Architecture": "Custom CNN", "Augmentation": "Keras Layers", "Transfer Learning": "No", "Test Accuracy": 0.7864, "Parameters": 175018},
            {"Model": "MobileNetV2 Feature Extraction", "Architecture": "MobileNetV2", "Augmentation": "No", "Transfer Learning": "Feature Extraction", "Test Accuracy": 0.7808, "Parameters": 2423242},
            {"Model": "MobileNetV2 Fine-Tuned", "Architecture": "MobileNetV2", "Augmentation": "No", "Transfer Learning": "Fine-Tuning", "Test Accuracy": 0.8375, "Parameters": 2423242},
        ]
    }
    meta_path = os.path.join(MODELS_DIR, "models_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    log(f"Saved {meta_path}")

    # Plot freshly exported top-3 model comparison
    names = [f"#{m['rank']} {m['name']}" for m in meta_models]
    accs = [m["test_accuracy"] * 100 for m in meta_models]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, accs, color=["#10b981", "#f59e0b", "#38bdf8"], edgecolor="#1e293b")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{acc:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Top 3 Exported Models — CIFAR-10 Test Accuracy", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "19_exported_top3_models.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log(f"ALL DONE in {(time.time() - t_start) / 60:.1f} min!")
    for m in meta_models:
        log(f"  #{m['rank']} {m['name']:35s} -> {m['filename']} | Test Acc: {m['test_accuracy']*100:.2f}% | Params: {m['parameters']:,}")

if __name__ == "__main__":
    main()
