# Architecture Overview

## Package Layout (`src/bundle_propensity/`)

- `config.py`: Centralized `Settings` dataclass loading `.env` and resolving `data/` and `artifacts/` paths relative to the repository root.
- `pipeline/`: End-to-end ML workflow (`data/` loaders & cleansing, `features/` customer & pairwise feature engineering, `eda.py`, `transform_features.py`, `association_rules.py`, `train_propensity.py`, `train_recommender.py`, and `run_all.py`).
- `db/`: MongoDB persistence repository (`mongo_store.py`) for logging and querying propensity predictions.
- `api/`: FastAPI application (`main.py`, `dependencies.py`, `schemas/`, `services/`, `routers/`).
- `dashboard/`: Multipage Streamlit frontend (`streamlit_app.py`, `api_client.py`, `app_pages/`).
- `assistant/`: Reserved for the Phase 3 read-only AI assistant.

## Data & Artifacts

- `data/raw/`: Immutable source Excel workbook (`online_retail_II.xlsx`).
- `data/interim/`: Cleansed transactions (`cleaned_online_retail.csv`).
- `data/processed/`: Feature datasets and complete product catalogue.
- `artifacts/models/`: Serialized `.pkl` models and scalers.
- `artifacts/reports/`: JSON/CSV evaluation reports, PCA projections, and association rules.
- `docs/legacy_testing_report.json`: Archived report from an earlier test run.
