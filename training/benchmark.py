from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import AppConfig
from src.inference import PlantDiseasePredictor


def benchmark_inference(image_path: str) -> dict[str, float]:
    config = AppConfig()
    predictor = PlantDiseasePredictor(config)
    image = Image.open(Path(image_path)).convert("RGB")

    start = time.perf_counter()
    result = predictor.predict(image)
    elapsed = (time.perf_counter() - start) * 1000

    return {
        "predicted_class": result.disease,
        "confidence": result.confidence,
        "latency_ms": elapsed,
    }


if __name__ == "__main__":
    print(benchmark_inference("sample_leaf.jpg"))
