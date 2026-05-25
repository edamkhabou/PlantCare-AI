from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class PredictionRecord:
    timestamp: str
    disease: str
    confidence: float
    advice: str
    model_name: str


class PredictionHistory:
    def __init__(self, history_path: Path) -> None:
        self.history_path = history_path
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        with self.history_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def add(self, disease: str, confidence: float, advice: str, model_name: str) -> PredictionRecord:
        record = PredictionRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            disease=disease,
            confidence=float(confidence),
            advice=advice,
            model_name=model_name,
        )
        history = self.load()
        history.insert(0, asdict(record))
        with self.history_path.open("w", encoding="utf-8") as handle:
            json.dump(history[:50], handle, indent=2)
        return record

    def clear(self) -> None:
        if self.history_path.exists():
            self.history_path.unlink()
