"""
Train a real deepfake detector (Real vs Fake) and export to:
  deepfake-detector/backend/model/deepfake_model.h5

This training script is designed to be beginner-friendly:
 - Uses transfer learning (MobileNetV2)
 - Resizes to 224x224
 - Normalizes pixels to [0, 1] (matches backend preprocessing style)
 - Saves model + metrics + class mapping info

Folder structure expected (created by make_subset.py):
  training/data/
    train/
      real/
      fake/
    val/
      real/
      fake/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tensorflow as tf


IMG_SIZE = (224, 224)


def build_datasets(data_dir: Path, batch_size: int, seed: int):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Missing train folder: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Missing val folder: {val_dir}")

    # Important: we force class_names order so label=1 means FAKE.
    # class_names[0] => label 0 => "real"
    # class_names[1] => label 1 => "fake"
    class_names = ["real", "fake"]

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="binary",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    # Normalize to [0, 1] (backend uses /255.0)
    train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    return train_ds, val_ds, {"class_names": class_names}


def build_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # quick beginner training

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    # Output = probability of FAKE
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def confusion_matrix_from_probs(y_true, y_probs, threshold: float = 0.5):
    """
    Returns a 2x2 confusion matrix:
      rows: true [real(0), fake(1)]
      cols: pred [real(0), fake(1)]
    """
    y_pred = (y_probs >= threshold).astype("int32")
    y_true = y_true.astype("int32")

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=2).numpy()
    return cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        default=str(Path(__file__).resolve().parent / "data"),
        help="Folder containing train/ and val/ (default: training/data)",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_to",
        default=str(Path(__file__).resolve().parents[1] / "backend" / "model" / "deepfake_model.h5"),
        help="Where to save the exported model",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    save_to = Path(args.save_to)
    save_to.parent.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_mapping = build_datasets(data_dir, args.batch_size, args.seed)

    model = build_model()
    print("Model built.")
    print("Class mapping:", class_mapping)
    print("Note: model output sigmoid probability = P(fake).")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=1,
    )

    # Evaluate on validation set for reporting
    y_true = []
    y_probs = []
    for x, y in val_ds:
        probs = model.predict(x, verbose=0).reshape(-1)
        y_probs.append(probs)
        y_true.append(y.numpy().reshape(-1))

    import numpy as np

    y_true = np.concatenate(y_true)
    y_probs = np.concatenate(y_probs)
    cm = confusion_matrix_from_probs(y_true, y_probs, threshold=0.5)

    # Save model
    model.save(save_to)
    print(f"Saved model to: {save_to}")

    # Save training metrics + confusion matrix for your report
    metrics_out = {
        "epochs": args.epochs,
        "history": history.history,
        "confusion_matrix_threshold_0.5": cm.tolist(),
        "class_names": class_mapping["class_names"],
        "label_meaning": {
            "0": "real",
            "1": "fake",
            "output": "P(fake) (sigmoid output)",
        },
    }
    metrics_path = save_to.parent / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"Saved training metrics to: {metrics_path}")


if __name__ == "__main__":
    main()

