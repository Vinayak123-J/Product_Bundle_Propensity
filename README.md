# AI Product Bundle Propensity Modeler

ML pipeline, FastAPI prediction/analytics service, MongoDB prediction history store, and multipage Streamlit dashboard based on the Online Retail II dataset.

## Project Structure

```text
product-bundle-propensity/
├── .streamlit/                         # Streamlit theme and UI configuration
├── .vscode/                            # VS Code launch tasks
├── artifacts/
│   ├── models/                         # Trained .pkl models and feature scalers
│   └── reports/                        # EDA, PCA, association rules, metrics, test predictions
├── data/
│   ├── raw/                            # Source Online Retail II workbook
│   ├── interim/                        # Cleansed transaction CSV
│   └── processed/                      # Engineered customer datasets and product catalogue
├── docs/                               # Architecture notes and archived reports
├── scripts/
│   └── run_pipeline.py                 # Convenience CLI runner for the ML pipeline
├── src/
│   └── bundle_propensity/
│       ├── config.py                   # Centralized paths and .env settings
│       ├── api/                        # FastAPI app, dependencies, routers, schemas, services
│       ├── assistant/                  # AI assistant package (Phase 3)
│       ├── dashboard/                  # Multipage Streamlit app (streamlit_app.py + app_pages/)
│       ├── db/                         # MongoDB prediction history repository
│       └── pipeline/                   # Data loading, cleansing, features, training, run_all.py
├── tests/                              # Unit, API, and Streamlit AppTest suite
├── .env.example                        # Environment variable template
├── .gitignore                          # Git ignore rules aligned with data/ and artifacts/
├── pyproject.toml                      # Package metadata (src/ layout)
└── requirements.txt                    # Runtime dependencies
```

## Run the ML Pipeline

Run the full workflow in dependency order with one command from the project root:

```powershell
.venv\Scripts\python.exe -m bundle_propensity.pipeline.run_all
# or via the wrapper script:
.venv\Scripts\python.exe scripts/run_pipeline.py
```

Run specific steps:

```powershell
.venv\Scripts\python.exe -m bundle_propensity.pipeline.run_all --steps eda cleanse customer_features transform_features association_rules train_propensity catalogue train_recommender
```

## Start the API and Dashboard

Copy `.env.example` to `.env` and adjust settings if needed.

In terminal 1, start the FastAPI service:

```powershell
.venv\Scripts\python.exe -m uvicorn bundle_propensity.api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2, start the multipage Streamlit dashboard:

```powershell
$env:BUNDLE_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run src/bundle_propensity/dashboard/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open the dashboard at `http://localhost:8501` and interactive API docs at `http://localhost:8000/docs`.

## Run Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
