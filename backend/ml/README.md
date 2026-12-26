# ResearchPilot Supervised ML Dataset Preparation (Phase 1)

Isolated dataset preparation pipeline for supervised paper quality prediction using real human peer-review scores from `UKPLab/ProReviewer-Dataset`.

## Isolation & Safety

- Uses a dedicated Python 3.11 virtual environment (`.venv-ml`) independent of the production FastAPI app.
- Does **not** modify `backend/app/`, `frontend/`, or `backend/data/app.db`.
- Keeps the official `test` split strictly untouched for final evaluation.

## Pipeline Reproduction

From the project root using `.venv-ml`:

```bat
.\.venv-ml\Scripts\python.exe backend\ml\scripts\download_dataset.py
.\.venv-ml\Scripts\python.exe backend\ml\scripts\inspect_dataset.py
.\.venv-ml\Scripts\python.exe backend\ml\scripts\preprocess_dataset.py
.\.venv-ml\Scripts\python.exe backend\ml\scripts\extract_features.py --pilot 100
.\.venv-ml\Scripts\python.exe backend\ml\scripts\extract_features.py
.\.venv-ml\Scripts\python.exe backend\ml\scripts\validate_dataset.py
```

## Outputs

- `data/raw/`: `train.parquet`, `test.parquet`, `dataset_manifest.json`
- `data/processed/`: `train_processed.parquet`, `validation_processed.parquet`, `test_manifest.json`
- `data/features/`: `train_features.parquet`, `validation_features.parquet`, `train_targets.parquet`, `validation_targets.parquet`, `feature_schema.json`
- `reports/`: `dataset_inspection.json`, `dataset_statistics.json`, `dataset_quality_report.md`, `preprocessing_report.md`
- `graphs/`: 8 diagnostic PNG charts
