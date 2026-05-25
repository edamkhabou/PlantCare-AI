from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter


IMAGE_SIZE = (224, 224)
NUM_CLASSES = 5
SAMPLES_PER_CLASS = 240
EPOCHS = 6
BATCH_SIZE = 32
SEED = 42

CLASS_NAMES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Pepper,_bell___Bacterial_spot",
    "Potato___Late_blight",
]


def _base_canvas(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", IMAGE_SIZE, color)


def _draw_leaf_texture(image: Image.Image, color_shift: tuple[int, int, int], spot_count: int, spot_palette: list[tuple[int, int, int]]) -> Image.Image:
    canvas = image.copy().filter(ImageFilter.GaussianBlur(radius=0.6))
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size

    for _ in range(16):
        start_x = np.random.randint(-20, width)
        start_y = np.random.randint(0, height)
        end_x = start_x + np.random.randint(40, 160)
        end_y = start_y + np.random.randint(-30, 30)
        draw.line((start_x, start_y, end_x, end_y), fill=color_shift, width=np.random.randint(1, 3))

    for _ in range(spot_count):
        x = np.random.randint(0, width)
        y = np.random.randint(0, height)
        radius = np.random.randint(5, 22)
        fill = spot_palette[np.random.randint(0, len(spot_palette))]
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)

    return canvas.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0.0, 0.9)))


def make_synthetic_sample(class_index: int) -> np.ndarray:
    if class_index == 0:
        image = _base_canvas((54, 130, 54))
        image = _draw_leaf_texture(image, (38, 96, 38), 6, [(70, 150, 70), (44, 108, 44)])
    elif class_index == 1:
        image = _base_canvas((104, 118, 48))
        image = _draw_leaf_texture(image, (82, 88, 28), 28, [(124, 76, 24), (88, 54, 20), (155, 102, 38)])
    elif class_index == 2:
        image = _base_canvas((92, 74, 34))
        image = _draw_leaf_texture(image, (76, 52, 24), 35, [(158, 104, 48), (96, 58, 28), (60, 34, 18)])
    elif class_index == 3:
        image = _base_canvas((118, 110, 44))
        image = _draw_leaf_texture(image, (90, 82, 30), 42, [(132, 102, 38), (72, 52, 20), (170, 126, 56)])
    elif class_index == 4:
        image = _base_canvas((86, 70, 28))
        image = _draw_leaf_texture(image, (72, 54, 18), 38, [(116, 86, 30), (70, 42, 16), (150, 98, 42)])
    else:
        raise ValueError(f"Unsupported class index: {class_index}")

    array = np.asarray(image, dtype=np.uint8)
    noise = np.random.normal(0, np.random.uniform(4, 14), size=array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    return array


def build_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    images = []
    labels = []
    for class_index in range(NUM_CLASSES):
        for _ in range(SAMPLES_PER_CLASS):
            images.append(make_synthetic_sample(class_index))
            labels.append(class_index)

    images = np.asarray(images, dtype=np.float32) / 255.0
    labels = np.asarray(labels, dtype=np.int32)

    indices = np.arange(len(images))
    np.random.shuffle(indices)
    images = images[indices]
    labels = labels[indices]

    train_end = int(len(images) * 0.7)
    val_end = int(len(images) * 0.85)
    return (
        images[:train_end],
        labels[:train_end],
        images[train_end:val_end],
        labels[train_end:val_end],
        images[val_end:],
        labels[val_end:],
    )


def build_model(num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="plantcare_bootstrap_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    train_x, train_y, val_x, val_y, test_x, test_y = build_dataset()
    model = build_model(NUM_CLASSES)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=0.5),
    ]

    model.fit(train_x, train_y, validation_data=(val_x, val_y), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)

    test_loss, test_accuracy = model.evaluate(test_x, test_y, verbose=0)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "plantcare_efficientnet.keras"
    class_index_path = artifacts_dir / "class_names.json"

    model.save(model_path)
    with class_index_path.open("w", encoding="utf-8") as handle:
        json.dump({name: index for index, name in enumerate(CLASS_NAMES)}, handle, indent=2)

    print(json.dumps({"model_path": str(model_path), "class_index_path": str(class_index_path), "test_accuracy": float(test_accuracy), "test_loss": float(test_loss)}, indent=2))


if __name__ == "__main__":
    main()