from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .config import DEFAULT_TRANSLATIONS_PATH


@lru_cache(maxsize=1)
def load_translations(path: str | None = None) -> dict:
    translation_path = Path(path) if path else DEFAULT_TRANSLATIONS_PATH
    if not translation_path.exists():
        return {}
    with translation_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def t(key: str, language: str = "en", path: str | None = None) -> str:
    translations = load_translations(path)
    language_block = translations.get(language) or translations.get("en", {})
    return language_block.get(key) or translations.get("en", {}).get(key) or key
