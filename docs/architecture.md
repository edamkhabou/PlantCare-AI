# PlantCare AI Architecture

```mermaid
flowchart LR
    A[Leaf Image Upload / Camera] --> B[Streamlit UI]
    B --> C[Inference Layer]
    C --> D[TensorFlow/Keras Model]
    D --> E[Top Class + Confidence]
    E --> F[Treatment Generator JSON]
    E --> G[Grad-CAM Explainability]
    F --> H[Advice Card]
    G --> I[Heatmap Visualization]
    C --> J[Prediction History]
    C --> K[PDF Report Export]
```

## Components

- Streamlit UI handles upload, camera capture, localization, charts, and report download.
- The inference module isolates preprocessing, model loading, and prediction logic.
- The recommendation module maps diseases to treatment guidance using template-based JSON data.
- The training pipeline compares EfficientNetB0 and ResNet50, supports fine-tuning, and saves evaluation artifacts.
- Grad-CAM provides model explainability for portfolio and presentation use.
