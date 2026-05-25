from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score


@dataclass
class TrainingConfig:
    dataset_dir: Path
    output_dir: Path = Path("artifacts")
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    epochs: int = 15
    fine_tune_epochs: int = 10
    seed: int = 42


def build_datasets(config: TrainingConfig):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.dataset_dir / "train",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.dataset_dir / "val",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.dataset_dir / "test",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
        shuffle=False,
    )
    return train_ds, val_ds, test_ds


def build_augmentation_layer() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def create_model(base_name: str, num_classes: int, image_size: tuple[int, int]):
    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = build_augmentation_layer()(x)

    if base_name == "efficientnetb0":
        base_model = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
    elif base_name == "resnet50":
        base_model = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", input_tensor=x)
    else:
        raise ValueError(f"Unsupported base model: {base_name}")

    base_model.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=base_name)
    return model, base_model


def compile_model(model: tf.keras.Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def fine_tune_model(model: tf.keras.Model, base_model: tf.keras.Model, fine_tune_at: int = 100) -> None:
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    compile_model(model)
    model.optimizer.learning_rate.assign(1e-5)


def plot_history(history: tf.keras.callbacks.History, output_dir: Path, title: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pd.DataFrame(history.history)[["accuracy", "val_accuracy"]].plot(ax=axes[0], title=f"{title} Accuracy")
    pd.DataFrame(history.history)[["loss", "val_loss"]].plot(ax=axes[1], title=f"{title} Loss")
    for axis in axes:
        axis.grid(True, alpha=0.2)
    fig.tight_layout()
    path = output_dir / f"{title.lower()}_training_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def evaluate_model(model: tf.keras.Model, test_ds, class_names: list[str]) -> dict:
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True),
    }

    matrix = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(14, 10))
    sns.heatmap(matrix, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    output = Path("artifacts") / "confusion_matrix.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    metrics["confusion_matrix_path"] = str(output)
    return metrics


def save_class_index(class_names: list[str], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = {name: index for index, name in enumerate(class_names)}
    path = output_dir / "class_names.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(mapping, handle, indent=2)
    return path


def main() -> None:
    dataset_dir = Path("datasets/PlantVillage")
    config = TrainingConfig(dataset_dir=dataset_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, test_ds = build_datasets(config)
    class_names = train_ds.class_names
    save_class_index(class_names, config.output_dir)

    comparisons = []
    for base_name in ["efficientnetb0", "resnet50"]:
        model, base_model = create_model(base_name, len(class_names), config.image_size)
        compile_model(model)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3),
            tf.keras.callbacks.ModelCheckpoint(config.output_dir / f"{base_name}.keras", monitor="val_accuracy", save_best_only=True),
        ]
        history = model.fit(train_ds, validation_data=val_ds, epochs=config.epochs, callbacks=callbacks)
        plot_history(history, config.output_dir, base_name)
        metrics = evaluate_model(model, test_ds, class_names)
        comparisons.append({"model": base_name, **metrics})

        fine_tune_model(model, base_model)
        ft_history = model.fit(train_ds, validation_data=val_ds, epochs=config.fine_tune_epochs, callbacks=callbacks)
        plot_history(ft_history, config.output_dir, f"{base_name}_fine_tuned")

    pd.DataFrame(comparisons).to_csv(config.output_dir / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
