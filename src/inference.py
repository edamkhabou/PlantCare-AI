from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, ImageStat

from .config import AppConfig
from .diseases import DEFAULT_ADVICE, DISEASE_RECOMMENDATIONS
from .model_loader import get_bundle
from .recommendation import build_recommendation


@dataclass
class PredictionResult:
    disease: str
    confidence: float
    probabilities: list[tuple[str, float]]
    recommendation: dict[str, str]
    model_name: str


class PlantDiseasePredictor:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.model, self.class_names = get_bundle(self.config)
        self.model_name = getattr(self.model, "name", "Demo Model") if self.model is not None else "Demo Model"

    @property
    def is_ready(self) -> bool:
        return self.model is not None and bool(self.class_names)

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        resized = ImageOps.fit(image.convert("RGB"), self.config.image_size, method=Image.Resampling.LANCZOS)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.expand_dims(array, axis=0)

    def _demo_class_names(self) -> list[str]:
        return [
            "Tomato___healthy",
            "Tomato___Early_blight",
            "Tomato___Late_blight",
            "Pepper,_bell___Bacterial_spot",
            "Potato___Late_blight",
        ]

    def _softmax(self, values: list[float]) -> list[float]:
        array = np.asarray(values, dtype=np.float32)
        array = array - np.max(array)
        exp_values = np.exp(array)
        return (exp_values / np.sum(exp_values)).tolist()

    def _demo_predict(self, image: Image.Image) -> tuple[str, float, list[tuple[str, float]]]:
        rgb_image = image.convert("RGB")
        resized = ImageOps.fit(rgb_image, self.config.image_size, method=Image.Resampling.LANCZOS)
        stats = ImageStat.Stat(resized)
        mean_red, mean_green, mean_blue = [value / 255.0 for value in stats.mean]
        std_red, std_green, std_blue = [value / 255.0 for value in stats.stddev]

        brightness = (mean_red + mean_green + mean_blue) / 3.0
        greenness = mean_green - max(mean_red, mean_blue)
        redness = mean_red - max(mean_green, mean_blue)
        yellowness = (mean_red + mean_green) / 2.0 - mean_blue
        texture = (std_red + std_green + std_blue) / 3.0

        disease_scores = {
            "Tomato___healthy": 1.5 * greenness + 1.2 * (1.0 - texture) + 0.4 * brightness,
            "Tomato___Early_blight": 1.8 * redness + 1.1 * texture + 0.5 * (1.0 - brightness),
            "Tomato___Late_blight": 1.5 * (1.0 - brightness) + 1.6 * texture + 0.5 * abs(redness),
            "Pepper,_bell___Bacterial_spot": 1.2 * redness + 1.4 * texture + 0.4 * yellowness,
            "Potato___Late_blight": 1.3 * (1.0 - brightness) + 1.0 * yellowness + 1.2 * texture,
        }

        class_names = self.class_names or self._demo_class_names()
        ranked = sorted(class_names, key=lambda label: disease_scores.get(label, 0.0), reverse=True)
        top_labels = ranked[: min(self.config.top_k, len(ranked))]
        top_scores = [disease_scores.get(label, 0.0) for label in top_labels]
        probabilities = self._softmax(top_scores)
        top_pairs = [(label, probability * 100.0) for label, probability in zip(top_labels, probabilities)]

        disease, confidence = top_pairs[0]
        return disease, confidence, top_pairs

    def predict(self, image: Image.Image, language: str = "en") -> PredictionResult:
        if self.is_ready:
            batch = self.preprocess_image(image)
            predictions = self.model.predict(batch, verbose=0)[0]
            top_indices = np.argsort(predictions)[::-1][: self.config.top_k]
            probabilities = [(self.class_names[index], float(predictions[index] * 100.0)) for index in top_indices]
            top_confidence = probabilities[0][1]
            second_confidence = probabilities[1][1] if len(probabilities) > 1 else 0.0
            margin = top_confidence - second_confidence

            if top_confidence < self.config.min_confidence_threshold or margin < self.config.min_margin_threshold:
                disease = "Uncertain"
            else:
                disease = probabilities[0][0]
            confidence = top_confidence
        else:
            disease, confidence, probabilities = self._demo_predict(image)

        recommendation = build_recommendation(disease, confidence, language=language)
        return PredictionResult(
            disease=disease,
            confidence=confidence,
            probabilities=probabilities,
            recommendation=recommendation,
            model_name=self.model_name,
        )


def image_from_upload(uploaded_file: Any) -> Image.Image:
    if uploaded_file is None:
        raise ValueError("No image provided")
    return Image.open(uploaded_file).convert("RGB")


def load_image_bytes(uploaded_file: Any) -> bytes:
    if uploaded_file is None:
        raise ValueError("No image provided")
    return uploaded_file.getvalue()
