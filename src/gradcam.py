from __future__ import annotations

import numpy as np
from PIL import Image


def get_last_conv_layer_name(model) -> str:
    import tensorflow as tf

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sublayer in reversed(layer.layers):
                if hasattr(sublayer, "output_shape") and len(getattr(sublayer, "output_shape", ())) == 4:
                    return sublayer.name
        if hasattr(layer, "output_shape") and len(getattr(layer, "output_shape", ())) == 4:
            return layer.name
    raise ValueError("No convolutional layer found for Grad-CAM")


def compute_gradcam(model, image_array: np.ndarray, class_index: int | None = None, layer_name: str | None = None) -> np.ndarray:
    import tensorflow as tf

    if model is None:
        raise ValueError("Grad-CAM requires a trained model")

    if layer_name is None:
        layer_name = get_last_conv_layer_name(model)

    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap + tf.keras.backend.epsilon())
    return heatmap.numpy()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> Image.Image:
    import tensorflow as tf

    image = image.resize((heatmap.shape[1], heatmap.shape[0])).convert("RGB")
    image_array = np.array(image).astype(np.float32)

    heatmap = np.uint8(255 * heatmap)
    # Ensure the heatmap is 3-channel RGB before alpha blending.
    colormap = tf.keras.utils.array_to_img(np.expand_dims(heatmap, axis=-1)).resize(image.size).convert("RGB")
    colormap = np.asarray(colormap).astype(np.float32)

    overlay = np.clip((1 - alpha) * image_array + alpha * colormap, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)
