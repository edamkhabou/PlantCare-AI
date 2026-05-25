from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .diseases import DEFAULT_ADVICE, DISEASE_RECOMMENDATIONS
from .config import DEFAULT_RECOMMENDATION_PATH


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_recommendation_table(path: str | None = None) -> dict:
    recommendation_path = Path(path) if path else DEFAULT_RECOMMENDATION_PATH
    return _load_json(recommendation_path)


def build_recommendation(disease_name: str, confidence: float, language: str = "en") -> dict[str, str]:
    table = load_recommendation_table()
    row = table.get(disease_name, table.get("default", {}))
    disease_info = DISEASE_RECOMMENDATIONS.get(disease_name, {})
    summary = disease_info.get("summary") or row.get("title") or disease_name.replace("___", " ").replace("_", " ")
    advice = disease_info.get("advice") or row.get("short_advice") or DEFAULT_ADVICE

    if language == "es":
        advice = (
            "Retire el tejido infectado, mantenga el área ventilada y evite mojar las hojas por la noche. "
            f"{advice}"
        )

    advice = f"{advice} Confidence level: {confidence:.1f}%." if language == "en" else f"{advice} Nivel de confianza: {confidence:.1f}%."

    return {
        "title": summary,
        "advice": advice,
        "raw_advice": disease_info.get("advice") or row.get("short_advice") or DEFAULT_ADVICE,
    }
