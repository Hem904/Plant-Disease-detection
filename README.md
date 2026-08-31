# Plant Disease Identification Tool

A classical computer-vision + machine-learning pipeline for identifying plant leaf
diseases from images — **no deep learning**. Built to demonstrate image
preprocessing, unsupervised segmentation, hand-engineered texture features, and
rigorous classical ML evaluation, end to end.

## Overview

Given a photo of a plant leaf, the tool:

1. Preprocesses the image (resize, denoise, illumination-normalize) with OpenCV.
2. Segments the leaf from the background with K-Means color clustering.
3. Extracts GLCM (Gray-Level Co-occurrence Matrix) texture features from the
   segmented region with scikit-image.
4. Classifies the feature vector with a tuned scikit-learn model (Logistic
   Regression, Random Forest, or SVM — whichever generalizes best on a held-out
   validation set).
5. Returns a predicted class, a confidence score, and top-k alternatives.

It ships as a library (`src/plant_disease/`), a set of CLI scripts, a pytest
suite that runs without any real dataset, and a FastAPI inference service.

**This is a prototype for portfolio/demonstration purposes, not a medical or
professional plant-pathology diagnostic tool.**

## Architecture

```
Image
  ↓
Preprocessing        (resize → Gaussian denoise → CLAHE illumination normalization)
  ↓
K-Means Segmentation (cluster in LAB space → select leaf cluster by greenness → morphological cleanup)
  ↓
GLCM Feature Extraction (contrast, dissimilarity, homogeneity, ASM, energy, correlation)
  ↓
Feature Scaling      (StandardScaler, fit on training data only)
  ↓
ML Classifier        (Logistic Regression / Random Forest / SVM, selected on validation macro F1)
  ↓
Prediction           (class + confidence + top-k)
```

## Features

- Directory-per-class dataset discovery with corrupted-image detection and
  automatic dropping of under-populated classes.
- Deterministic, stratified train/val/test splitting (seeded).
- Reusable OpenCV preprocessing pipeline (no duplicated logic across scripts).
- K-Means leaf segmentation that selects the foreground cluster by a documented,
  measurable greenness heuristic rather than a hard-coded cluster index.
- Configurable, fixed-length GLCM texture feature vectors.
- Three classical classifiers tuned via `GridSearchCV` with stratified CV,
  compared on accuracy, precision, recall, F1 (macro & weighted), and confusion
  matrix.
- Model selection based on **validation** performance, never training accuracy;
  the **test set is touched exactly once**, in `scripts/evaluate.py`.
- FastAPI service with `/predict` and `/health`, input validation, and no
  leaked stack traces.
- 46 pytest tests covering preprocessing, segmentation, features, model
  training, and the API — all running against synthetic data, no real dataset
  required.
- All tunable parameters centralized in `configs/config.yaml`.

## Dataset

Expected structure — one sub-directory per class under `data/raw/`:

```
data/raw/
├── Healthy/
│   ├── image1.jpg
│   └── ...
├── Disease_A/
│   └── ...
└── Disease_B/
    └── ...
```

- Class names are discovered at runtime; nothing is hard-coded.
- Supported formats: `.jpg`, `.jpeg`, `.png`.
- No dataset is bundled with this repository (see `.gitignore`) — you supply
  your own. A public dataset that fits this structure is the **PlantVillage**
  dataset (color subset), available on Kaggle. See `data/README.md` for more
  detail.
- **This repository does not claim to ship or have trained on any specific
  real-world dataset size.** Any accuracy figures reported below come from an
  actual run of the pipeline, and the run performed for this README (see
  "Results") used a small **synthetically generated** demo dataset — not real
  leaf photographs — because no real dataset was available in this
  environment. `scripts/generate_synthetic_demo_dataset.py` produces that
  demo data so the *software* can be validated end-to-end; it is not a
  substitute for real training data, and the resulting numbers should not be
  read as a claim about real-world diagnostic accuracy.

To get results that reflect real-world performance, replace the contents of
`data/raw/` with an actual leaf-image dataset and re-run the three commands
under "Training" / "Evaluation" below.

## Installation

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## (Optional) Download the real PlantVillage dataset

```bash
pip install kagglehub
python scripts/download_dataset.py
```

Requires a configured Kaggle API credential (see `data/README.md`). This downloads the
PlantVillage dataset via `kagglehub`, locates its `color/` subset, and copies each
disease-category folder into `data/raw/` in the directory-per-class structure this
project expects. Existing class folders are skipped unless you pass `--overwrite`.

## (Optional) Generate a synthetic demo dataset

If you don't have a real dataset handy and just want to exercise the full
pipeline:

```bash
python scripts/generate_synthetic_demo_dataset.py --overwrite
```

This writes ~240 synthetic (non-photographic) leaf-like images across 4
classes into `data/raw/`.

## Training

```bash
python scripts/prepare_data.py
python scripts/train.py
```

`prepare_data.py` discovers the dataset, splits it, extracts GLCM features for
every split, and caches them to `data/processed/`. `train.py` tunes Logistic
Regression, Random Forest, and SVM via `GridSearchCV`, selects the best model
by validation macro F1, refits it on train+val, and saves the fitted
`(StandardScaler + classifier)` pipeline to `models/best_pipeline.joblib`.

## Evaluation

```bash
python scripts/evaluate.py
```

Runs the saved pipeline on the untouched test set exactly once, printing and
saving accuracy/precision/recall/F1 (macro & weighted), a full per-class
report, and a confusion matrix figure.

## Prediction

```bash
python scripts/predict.py --image path/to/image.jpg
python scripts/predict.py --image path/to/image.jpg --top-k 5 --save-visualization
```

Outputs JSON with the predicted class, confidence, top-k predictions, the
extracted feature vector, and a disclaimer that this is not a diagnostic tool.
`--save-visualization` additionally saves a 4-panel segmentation figure
(original / clustered / mask / extracted region) to `outputs/figures/`.

## API

Start the server:

```bash
uvicorn plant_disease.api.main:app --host 0.0.0.0 --port 8000 --app-dir src
```

Swagger UI is at `http://localhost:8000/docs`.

Example request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/image.jpg"
```

Example response:

```json
{
  "predicted_class": "Healthy",
  "confidence": 0.97,
  "top_predictions": [
    {"class": "Healthy", "probability": 0.97},
    {"class": "Early_Blight", "probability": 0.02},
    {"class": "Late_Blight", "probability": 0.01}
  ],
  "disclaimer": "This is an automated agricultural image-classification prototype, not a professional plant pathology diagnosis. Confidence scores are model probabilities, not medical or diagnostic certainty."
}
```

`GET /health` reports `{"status": "ok", "model_loaded": true, "classes": [...]}`,
or `"status": "degraded", "model_loaded": false` if no trained model is present
yet.