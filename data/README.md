# Dataset

This project expects a **directory-per-class** image dataset placed at `data/raw/`:

```
data/raw/
├── Healthy/
│   ├── image1.jpg
│   └── ...
├── Disease_A/
│   ├── image1.jpg
│   └── ...
└── Disease_B/
    ├── image1.jpg
    └── ...
```

Rules:

- Each sub-directory of `data/raw/` is treated as one class. Class names are **discovered
  at runtime** — nothing is hard-coded.
- Supported formats: `.jpg`, `.jpeg`, `.png` (case-insensitive).
- Classes with fewer than `dataset.min_images_per_class` images (see `configs/config.yaml`)
  are dropped with a warning, since they cannot be reliably split into train/val/test.
- Corrupted or unreadable images are detected and skipped with a logged warning; they do
  not crash the pipeline.

No dataset is bundled with this repository (see `.gitignore`). A public option that fits
this structure is the **PlantVillage** dataset (color subset), available on Kaggle. Any
dataset organized as class-named subfolders of RGB leaf images will work.

### Downloading PlantVillage automatically

```bash
pip install kagglehub
python scripts/download_dataset.py
```

This requires a configured Kaggle API credential (`~/.kaggle/kaggle.json`, or however
`kagglehub` is authenticated in your environment). It downloads the dataset via
`kagglehub`, locates the `color/` subset, and copies each disease-category folder into
`data/raw/`. Already-copied class folders are skipped by default; pass `--overwrite` to
replace them.

To run the full pipeline end-to-end, download or assemble such a dataset and place it
under `data/raw/` following the structure above, then run:

```bash
python scripts/prepare_data.py
python scripts/train.py
python scripts/evaluate.py
```

If no real dataset is available, `tests/` ships with small synthetic images generated
on the fly so the software itself (preprocessing, segmentation, feature extraction,
training loop, API) can still be exercised and validated without any external data.
