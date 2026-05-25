from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "plantcare_efficientnet.keras"
DEFAULT_CLASS_INDEX_PATH = ARTIFACTS_DIR / "class_names.json"
DEFAULT_HISTORY_PATH = ARTIFACTS_DIR / "prediction_history.json"
DEFAULT_RECOMMENDATION_PATH = DATA_DIR / "recommendations.json"
DEFAULT_TRANSLATIONS_PATH = DATA_DIR / "translations.json"
DEFAULT_PDF_REPORT_PATH = ARTIFACTS_DIR / "plantcare_report.pdf"


@dataclass(frozen=True)
class AppConfig:
    app_title: str = os.getenv("PLANTCARE_APP_TITLE", "PlantCare AI")
    model_path: Path = Path(os.getenv("PLANTCARE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    class_index_path: Path = Path(os.getenv("PLANTCARE_CLASS_INDEX", str(DEFAULT_CLASS_INDEX_PATH)))
    history_path: Path = Path(os.getenv("PLANTCARE_HISTORY_PATH", str(DEFAULT_HISTORY_PATH)))
    recommendation_path: Path = Path(os.getenv("DEFAULT_RECOMMENDATION_PATH", str(DEFAULT_RECOMMENDATION_PATH)))
    translations_path: Path = Path(os.getenv("DEFAULT_TRANSLATIONS_PATH", str(DEFAULT_TRANSLATIONS_PATH)))
    pdf_report_path: Path = Path(os.getenv("DEFAULT_PDF_REPORT_PATH", str(DEFAULT_PDF_REPORT_PATH)))
    default_language: str = os.getenv("PLANTCARE_LANGUAGE", "en")
    image_size: tuple[int, int] = (224, 224)
    top_k: int = 5
    min_confidence_threshold: float = float(os.getenv("PLANTCARE_MIN_CONFIDENCE", "35.0"))
    min_margin_threshold: float = float(os.getenv("PLANTCARE_MIN_MARGIN", "5.0"))
