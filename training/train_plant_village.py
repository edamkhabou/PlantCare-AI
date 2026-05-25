from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import tensorflow_datasets as tfds
import argparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 4
FINE_TUNE_EPOCHS = 2
SEED = 42
TFDS_DATA_DIR = Path("D:/pv")
TFDS_DOWNLOAD_DIR = Path("D:/pv_dl")


def load_from_local_directory(local_dir: str):
    # local_dir may point to the extracted archive root or the inner
    # Plant_leave_diseases_dataset_without_augmentation folder. Detect it.
    root = Path(local_dir)
    candidate = root / "Plant_leave_diseases_dataset_without_augmentation"
    if candidate.exists() and candidate.is_dir():
        data_root = str(candidate)
    else:
        data_root = str(root)

    # Create train / val+test split (80/20) then split val+test into two halves
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_root,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=1,
        shuffle=True,
        seed=SEED,
        validation_split=0.2,
        subset="training",
    )

    val_and_test_ds = tf.keras.utils.image_dataset_from_directory(
        data_root,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=1,
        shuffle=True,
        seed=SEED,
        validation_split=0.2,
        subset="validation",
    )

    # Convert to datasets with proper batching for downstream processing
    n = int(tf.data.experimental.cardinality(val_and_test_ds).numpy())
    half = n // 2 if n > 1 else 1
    val_ds = val_and_test_ds.take(half).unbatch().batch(BATCH_SIZE)
    test_ds = val_and_test_ds.skip(half).unbatch().batch(BATCH_SIZE)

    # image_dataset_from_directory sets a class_names attribute on the dataset
    class_names = getattr(train_ds, "class_names", None)
    # Normalize train_ds batches to expected format (unbatch->batch with BATCH_SIZE)
    train_ds = train_ds.unbatch().batch(BATCH_SIZE)
    return train_ds, val_ds, test_ds, class_names


def get_split_names() -> list[str]:
    builder = tfds.builder("plant_village", data_dir=str(TFDS_DATA_DIR))
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(download_dir=str(TFDS_DOWNLOAD_DIR)))
    return list(builder.info.splits.keys())


def choose_splits(split_names: list[str]) -> tuple[str, str, str]:
    if "train" in split_names and "test" in split_names:
        return "train[:85%]", "train[85%:]", "test"
    if "train" in split_names:
        return "train[:80%]", "train[80%:90%]", "train[90%:]"
    if len(split_names) >= 3:
        return split_names[0], split_names[1], split_names[2]
    if len(split_names) == 2:
        return split_names[0], split_names[0], split_names[1]
    if len(split_names) == 1:
        split = split_names[0]
        return f"{split}[:80%]", f"{split}[80%:90%]", f"{split}[90%:]"
    raise RuntimeError("PlantVillage dataset did not expose any splits after download.")


def preprocess(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def augment(image: tf.Tensor) -> tf.Tensor:
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    return image


def prepare_dataset(dataset: tf.data.Dataset, training: bool = False) -> tf.data.Dataset:
    dataset = dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(lambda image, label: (augment(image), label), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    base_model = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs)
    base_model.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="plantcare_efficientnetb0")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, base_model


def fine_tune(model: tf.keras.Model, base_model: tf.keras.Model, fine_tune_at: int = 200) -> None:
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def plot_history(history: tf.keras.callbacks.History, output_dir: Path, name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history.history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    history_df[["accuracy", "val_accuracy"]].plot(ax=axes[0], title=f"{name} Accuracy")
    history_df[["loss", "val_loss"]].plot(ax=axes[1], title=f"{name} Loss")
    for axis in axes:
        axis.grid(True, alpha=0.2)
    fig.tight_layout()
    path = output_dir / f"{name.lower()}_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], output_dir: Path) -> Path:
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(matrix, cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=False)
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.title("PlantVillage Confusion Matrix")
    plt.tight_layout()
    path = output_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return path


def main() -> None:
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument("--local-data", help="Local extracted PlantVillage folder to use instead of TFDS", default=os.environ.get("LOCAL_PV_DIR"))
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Initial training epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS, help="Fine-tuning epochs (set 0 to skip)")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Optional cap for steps per epoch")
    parser.add_argument("--validation-steps", type=int, default=None, help="Optional cap for validation steps")
    args = parser.parse_args()

    if args.local_data:
        print("Using local dataset from", args.local_data)
        train_ds, val_ds, test_ds, class_names = load_from_local_directory(args.local_data)
        # Apply preprocessing/augmentation wrappers
        train_ds = train_ds.map(lambda x, y: (tf.image.resize(x, IMAGE_SIZE), y), num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.map(lambda image, label: (tf.cast(image, tf.float32) / 255.0, label), num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.map(lambda image, label: (augment(image), label), num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

        val_ds = val_ds.map(lambda x, y: (tf.image.resize(x, IMAGE_SIZE), y), num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(lambda image, label: (tf.cast(image, tf.float32) / 255.0, label), num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

        test_ds = test_ds.map(lambda x, y: (tf.image.resize(x, IMAGE_SIZE), y), num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(lambda image, label: (tf.cast(image, tf.float32) / 255.0, label), num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    else:
        split_names = get_split_names()
        train_split, val_split, test_split = choose_splits(split_names)

        builder = tfds.builder("plant_village", data_dir=str(TFDS_DATA_DIR))
        class_names = builder.info.features["label"].names

        train_ds = prepare_dataset(builder.as_dataset(split=train_split, as_supervised=True), training=True)
        val_ds = prepare_dataset(builder.as_dataset(split=val_split, as_supervised=True))
        test_ds = prepare_dataset(builder.as_dataset(split=test_split, as_supervised=True))

    model, base_model = build_model(len(class_names))

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifacts_dir / "plantcare_efficientnet.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=0.4),
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.validation_steps,
    )
    if args.epochs > 0:
        plot_history(history, artifacts_dir, "efficientnetb0")

    if args.fine_tune_epochs > 0:
        fine_tune(model, base_model)
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            steps_per_epoch=args.steps_per_epoch,
            validation_steps=args.validation_steps,
        )
        plot_history(ft_history, artifacts_dir, "efficientnetb0_finetuned")

    model = tf.keras.models.load_model(str(checkpoint_path))
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds.unbatch().batch(1024)])
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True),
        "confusion_matrix_path": str(plot_confusion_matrix(y_true, y_pred, class_names, artifacts_dir)),
    }

    with (artifacts_dir / "class_names.json").open("w", encoding="utf-8") as handle:
        json.dump({name: index for index, name in enumerate(class_names)}, handle, indent=2)

    with (artifacts_dir / "plantvillage_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps({
        "model_path": str(checkpoint_path),
        "class_index_path": str(artifacts_dir / "class_names.json"),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
    }, indent=2))


if __name__ == "__main__":
    main()