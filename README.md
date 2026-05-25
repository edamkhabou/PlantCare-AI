# PlantCare AI - Plant Disease Detection & Treatment Advisor

PlantCare AI is a modern, portfolio-ready computer vision application that detects plant diseases from leaf images and returns a diagnosis, confidence score, and treatment guidance. It is built with TensorFlow/Keras, Streamlit, Grad-CAM explainability, prediction history, PDF export, and a polished AI dashboard UI.

## Project Overview

The application analyzes a plant leaf image and produces:

- Predicted disease class
- Confidence score
- Short treatment and care recommendation
- Grad-CAM heatmap for interpretability
- Downloadable PDF report

The app is designed to be usable for a final-year AI presentation, GitHub portfolio, LinkedIn showcase, or demo day submission.

## Features

- Transfer learning with EfficientNetB0 and ResNet50
- PlantVillage-ready training pipeline
- Template-based treatment recommendation module
- Streamlit UI with custom CSS and responsive cards
- Camera capture support
- Confidence bar chart
- Prediction history with persistence
- PDF report export
- Grad-CAM explainability visualization
- Bilingual UI support in English and Spanish
- Docker deployment support
- FastAPI inference layer for separation of concerns

## Tech Stack

- Python 3.11
- TensorFlow / Keras
- Streamlit
- Plotly
- Pandas, NumPy, scikit-learn
- Matplotlib, Seaborn
- ReportLab for PDF generation
- FastAPI for optional API access
- Docker for containerized deployment

## Dataset

The training pipeline is designed for the PlantVillage dataset, organized into `train`, `val`, and `test` folders. Each class label is represented by its own directory. The notebook and training script support transfer learning, augmentation, fine-tuning, and evaluation reporting.

## Model Architecture

- Input size: 224 x 224 RGB images
- Backbone: EfficientNetB0 or ResNet50 with ImageNet weights
- Head: GlobalAveragePooling2D, Dropout, Dense softmax classifier
- Loss: sparse categorical crossentropy
- Metrics: accuracy, precision, recall

## Installation

```bash
pip install -r requirements.txt
```

## Running the App

1. Place your trained model at the path configured by `PLANTCARE_MODEL_PATH` or keep the demo fallback enabled.
2. Start the Streamlit app:

```bash
streamlit run app.py
```

If you previously used `streamlit run src/plant_advice/app.py`, switch to `streamlit run app.py` because the app entrypoint is at the repository root.

3. Optional API mode:

```bash
uvicorn src.api:app --reload
```

## Training

Open `notebooks/plantcare_training.ipynb` for an end-to-end training walkthrough or run:

```bash
python training/train_model.py
```

To train directly from a locally extracted PlantVillage folder on Windows:

```bash
python training/train_plant_village.py --local-data D:/pv_extracted/Plant_leave_diseases_dataset_without_augmentation
```

For a faster CPU smoke run (useful to validate the full pipeline and artifact export):

```bash
python training/train_plant_village.py --local-data D:/pv_extracted/Plant_leave_diseases_dataset_without_augmentation --epochs 1 --fine-tune-epochs 0 --steps-per-epoch 120 --validation-steps 40
```

Expected dataset layout:

```text
datasets/PlantVillage/
  train/
  val/
  test/
```

## Screenshots

Add exported screenshots from the Streamlit app here after running a trained model:

- Home dashboard with prediction panel
- Grad-CAM explainability view
- History and report export panel

## Architecture Diagram

See [docs/architecture.md](docs/architecture.md).

## Demo

The app includes a demo-safe fallback so the UI works even before a trained model is available. Once the model is exported to `artifacts/plantcare_efficientnet.keras`, the app automatically loads real predictions.

## Future Improvements

- Add T5-small or FLAN-T5 based recommendation generation
- Add authentication and user accounts
- Deploy to Hugging Face Spaces, Render, or a cloud VM
- Add multilingual disease-specific guidance
- Add real-time video webcam inference
- Expand the recommendation knowledge base with agronomist-reviewed advice

## Real-World Impact

PlantCare AI can help farmers and home gardeners detect plant diseases earlier, reduce unnecessary pesticide use, and improve crop health through faster intervention and better visual diagnostics.

## Repository cleanup & GitHub publishing

This repository includes training scripts, example notebooks, and optional local data that are not required to run the Streamlit demo or the inference API. To keep the Git history small and GitHub-friendly we recommend the following workflow:

- Use the provided `.gitignore` (already in this repo) to exclude virtual environments, large datasets, and exported model binaries.
- If you want to keep model artifacts under version control, enable Git LFS for `*.keras`/`*.h5` files (`git lfs install; git lfs track "*.keras" "*.h5"`).
- To prepare this repository for GitHub (local-only steps performed by this agent):

```bash
git init
git add .
git commit -m "chore: initial project commit (cleanup + README)"
```

- To publish to GitHub (one of the following):
  - Create a remote repository on GitHub, then:

```bash
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

  - Or, if you use the GitHub CLI:

```bash
gh repo create <repo-name> --public --source=. --remote=origin --push
```

If you would like me to push the repository for you, provide the desired GitHub repository name and confirm whether you want it public or private. I will not attempt to push without your explicit approval.

## License

This project is provided for research and demo purposes. Add a LICENSE file to make licensing explicit (MIT recommended for demos). Example: `LICENSE` (MIT).
