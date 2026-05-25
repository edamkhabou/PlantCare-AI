from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import AppConfig


@lru_cache(maxsize=2)
def load_model_bundle(model_path: str, class_index_path: str) -> tuple[Any | None, list[str]]:
    model_file = Path(model_path)
    classes_file = Path(class_index_path)

    model = None
    if model_file.exists():
        import tensorflow as tf

        model = tf.keras.models.load_model(model_file)

    class_names: list[str] = []
    if classes_file.exists():
        with classes_file.open("r", encoding="utf-8") as handle:
            raw_classes = json.load(handle)
        if isinstance(raw_classes, dict):
            class_names = [name for name, _ in sorted(raw_classes.items(), key=lambda item: item[1])]
        else:
            class_names = list(raw_classes)

    return model, class_names


def get_bundle(config: AppConfig) -> tuple[tf.keras.Model | None, list[str]]:
    return load_model_bundle(str(config.model_path), str(config.class_index_path))
