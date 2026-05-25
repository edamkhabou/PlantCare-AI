from __future__ import annotations

from fastapi import FastAPI, File, UploadFile
from PIL import Image

from .config import AppConfig
from .inference import PlantDiseasePredictor

app = FastAPI(title="PlantCare AI API", version="1.0.0")
predictor = PlantDiseasePredictor(AppConfig())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_ready": str(predictor.is_ready)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), language: str = "en") -> dict:
    image = Image.open(file.file).convert("RGB")
    result = predictor.predict(image, language=language)
    return {
        "disease": result.disease,
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "advice": result.recommendation["advice"],
        "summary": result.recommendation["title"],
        "model_name": result.model_name,
    }
