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
Feature Extraction   (GLCM texture: contrast, dissimilarity, homogeneity, ASM, energy, correlation
                       + HSV/LAB color statistics over the segmented foreground)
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
- Configurable, fixed-length GLCM texture feature vectors, complemented by HSV/LAB
  color statistics computed over the segmented foreground (GLCM alone discards all
  color information, which matters a lot for color-based disease symptoms like
  chlorosis or necrosis).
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

## Results

These are the **actual, measured results** from running
`generate_synthetic_demo_dataset.py` → `prepare_data.py` → `train.py` →
`evaluate.py` in this repository (240 synthetic images, 4 classes, seed=42,
173 train / 31 validation / 36 test images). No numbers here are invented.

**Validation set — model comparison** (used for model selection):

| Model               | 5-fold CV Macro F1 | Validation Accuracy | Validation Macro F1 |
| ------------------- | ------------------: | -------------------: | --------------------: |
| Logistic Regression |               1.000 |                 1.000 |                  1.000 |
| Random Forest       |               1.000 |                 1.000 |                  1.000 |
| SVM                 |               1.000 |                 1.000 |                  1.000 |

**Selected model:** Logistic Regression (`C=0.1`), the first model to reach the
top validation score.

**Held-out test set — final evaluation** (36 images, touched only once):

| Metric              | Score |
| ------------------- | ----: |
| Accuracy            | 1.000 |
| Macro Precision     | 1.000 |
| Macro Recall        | 1.000 |
| Macro F1            | 1.000 |
| Weighted F1         | 1.000 |

All three models reached perfect separation on this dataset. This is expected
and **not evidence of real-world accuracy**: the synthetic classes have
distinct, non-overlapping color/texture parameters by construction, which
makes them much easier to separate than real disease symptoms (which often
share color and texture cues). The purpose of this run is to prove the
pipeline works correctly end-to-end — extraction, tuning, selection,
persistence, and inference all functioning — not to claim any particular
diagnostic accuracy. **Re-run this pipeline on a real, labeled leaf-image
dataset to obtain a meaningful accuracy figure.**

### Real-dataset baseline (PlantVillage, 42 classes, pre-color-features)

For transparency, here is an earlier real run on the actual PlantVillage
dataset (39,408 train / 6,955 validation images, 42 classes), using an
earlier version of this pipeline that extracted **GLCM texture features
only** (no HSV/LAB color statistics):

| Model               | 5-fold CV Macro F1 | Validation Accuracy | Validation Macro F1 |
| ------------------- | ------------------: | -------------------: | --------------------: |
| Logistic Regression |               0.291 |                 0.380 |                  0.294 |
| Random Forest       |               0.311 |                 0.374 |                  0.310 |
| SVM (rbf, C=10)     |               0.339 |                 0.448 |                  0.345 |

This is meaningfully better than chance (1/42 ≈ 0.024) but far below what a
CNN typically achieves on this same dataset (often 95%+). The gap is
expected: GLCM texture alone discards color entirely, and a large share of
PlantVillage disease symptoms (chlorosis, necrosis, leaf-spot pigmentation)
are primarily distinguished by *color*, not texture. This is exactly why
this pipeline now also extracts HSV/LAB color statistics over the segmented
foreground (see `src/plant_disease/features/color.py`) — that change had not
yet been re-run on the real dataset at the time of writing. If you re-run
`prepare_data.py` + `train.py` on real data with the current version of this
pipeline, expect the color features to close some of this gap, though
GLCM+color statistics are still a much weaker representation than a learned
CNN embedding.

## Limitations

- **Lighting sensitivity**: CLAHE mitigates but does not eliminate the effect
  of harsh shadows/highlights on segmentation and texture stats.
- **Background variation**: the K-Means segmentation heuristic assumes the
  leaf is the most "green" region; green backgrounds (grass, other plants)
  can confuse it.
- **Segmentation failures**: late-stage diseased leaves (brown/yellow/
  necrotic) may score low on greenness and be partially excluded from the
  foreground mask.
- **Dataset bias**: any model trained here only generalizes to conditions
  similar to its training images (lighting, camera, crop species, disease
  stages present).
- **Visually similar diseases**: two diseases with similar color/texture
  signatures may not be separable by GLCM features alone.
- **Limited generalization**: classical hand-engineered features capture far
  less visual nuance than a learned CNN representation.
- **Classical feature limits**: GLCM captures second-order texture statistics
  only; it has no notion of lesion shape, spatial layout, or higher-order
  patterns.

## Future Improvements

- Compare against a CNN / transfer-learning baseline (e.g. a small
  MobileNet) to quantify the gap between classical and deep features.
- Learned/semantic segmentation instead of color-based K-Means.
- A larger, more diverse, real-world labeled dataset.
- Data augmentation (rotation, lighting jitter) to test robustness.
- Model explainability (e.g. SHAP on the GLCM feature space).
- Deployment optimization (batching, caching, async inference).

## Project Structure

```
plant-disease-identifier/
├── configs/config.yaml          # all tunable parameters
├── data/                        # raw/ (not committed), processed/ (cached features)
├── models/                      # trained pipeline + label encoder + metadata
├── src/plant_disease/
│   ├── config.py                # typed YAML config loader
│   ├── data/                    # dataset discovery + splitting
│   ├── preprocessing/           # OpenCV preprocessing pipeline
│   ├── segmentation/            # K-Means leaf segmentation
│   ├── features/                # GLCM extraction + full feature pipeline
│   ├── models/                  # training, evaluation, prediction
│   ├── visualization/           # all matplotlib/seaborn figures
│   └── api/                     # FastAPI app
├── scripts/                     # prepare_data.py, train.py, evaluate.py, predict.py
├── tests/                       # pytest suite, synthetic fixtures only
└── outputs/                     # generated figures/ and metrics/
```

## Interview Questions to Be Prepared For

- Why LAB color space for K-Means instead of RGB? What does it separate that
  RGB doesn't?
- Why quantize gray levels before computing the GLCM, and what's the
  trade-off in choosing 32 vs. 256 levels?
- How does the leaf-cluster selection heuristic work, and what are two
  concrete scenarios where it fails?
- Why is feature scaling fit only on training data, and what would go wrong
  (concretely, in terms of the math) if it were fit on the full dataset?
- Why is model selection based on the validation set rather than training
  accuracy or test accuracy? What's the difference between validation and
  test set roles here?
- Why refit the selected model on train+val before final testing instead of
  just using the model fit during grid search?
- What do macro F1 and weighted F1 each emphasize, and when would you prefer
  one over the other (e.g. under class imbalance)?
- Why does `/predict` in the API load the whole pipeline (scaler + classifier)
  rather than just the classifier?
- What's a concrete failure mode of GLCM-based texture features for disease
  classification that a CNN could handle better?
- Why does `select_leaf_cluster` never assume a fixed cluster index, and how
  else could you have made that assignment more robust (e.g. multiple
  measurable cues instead of one)?
- Why did adding color statistics (HSV/LAB mean/std) alongside GLCM texture
  matter for this dataset specifically? What class of disease symptom does
  grayscale texture alone systematically miss?
- Why compute color statistics as per-channel mean/std instead of full color
  histograms, and what's the tradeoff?
- Why is the color mask applied to the *preprocessed* image rather than the
  already background-zeroed `segmented_region`, and what would go wrong if
  you used the zeroed image instead?
