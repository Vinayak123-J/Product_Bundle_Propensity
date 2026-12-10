# AI Product Bundle Propensity Modeler

End-to-end ML pipeline, Bundle Decision Engine (with zero-leakage backtest), FastAPI Bundle Store & authentication API, grounded AI Assistant, MongoDB persistence, and multipage Streamlit dashboard based on the Online Retail II dataset.

## Project Structure

```text
product-bundle-propensity/
├── .streamlit/                         # Streamlit theme and UI configuration
├── .vscode/                            # VS Code launch tasks
├── artifacts/
│   ├── models/                         # Trained .pkl models and feature scalers
│   └── reports/                        # EDA, PCA, association rules, metrics, Decision Engine backtest
├── data/
│   ├── raw/                            # Source Online Retail II workbook
│   ├── interim/                        # Cleansed transaction CSV
│   └── processed/                      # Engineered customer datasets and product catalogue
├── docs/                               # Architecture notes and archived reports
├── scripts/
│   ├── create_user.py                  # CLI tool to create admin/viewer accounts in MongoDB
│   └── run_pipeline.py                 # Convenience CLI runner for the ML pipeline
├── src/
│   └── bundle_propensity/
│       ├── config.py                   # Centralized paths and .env settings
│       ├── api/                        # FastAPI app, auth/RBAC, Bundle Store, Decision Engine, Assistant routes
│       ├── assistant/                  # Swappable LLM providers, read-only tools, grounded AssistantService
│       ├── dashboard/                  # Multipage Streamlit app (Login, Bundles, Decision Engine, Assistant, Analytics)
│       ├── db/                         # MongoDB connection, indexes, validation, password hashing, repositories
│       └── pipeline/                   # Data loading, cleansing, features, training, Decision Engine & backtest
├── tests/                              # Unit, DB, API, RBAC, anti-leakage, Assistant, and AppTest suite
├── .env.example                        # Environment variable template
├── .gitignore                          # Git ignore rules aligned with data/ and artifacts/
├── pyproject.toml                      # Package metadata with pinned runtime dependencies
└── requirements.txt                    # Pinned Python dependencies
```

## Setup & Configuration

1. Copy `.env.example` to `.env` and fill in your local values (never commit `.env`):
   - **API binding**: `API_HOST=127.0.0.1`, `API_PORT=8000`, `BUNDLE_API_URL=http://127.0.0.1:8000`
   - **MongoDB**: `MONGODB_URI=mongodb://127.0.0.1:27017`, `MONGODB_DATABASE=bundle_propensity`
   - **Auth & API Key**: set `AUTH_SECRET` (strong random string) and optional `API_KEY` for `X-API-Key` access.
   - **Users**: set `BOOTSTRAP_ADMIN_USER` / `BOOTSTRAP_ADMIN_PASSWORD` (and optional viewer credentials) in `.env`, or create accounts via:
     ```powershell
     .venv\Scripts\python.exe scripts/create_user.py --username admin --role admin
     ```
   - **AI Assistant (optional)**: set `LLM_PROVIDER` (`openai`, `openai_compatible`, `gemini`, `ollama`, or `none`), `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_BASE_URL`. When `LLM_PROVIDER=none` or no key is set, the assistant uses deterministic grounded formatting and the rest of the app continues working normally.

## Run the ML Pipeline

Run the full workflow (including the zero-leakage Decision Engine backtest) in dependency order:

```powershell
.venv\Scripts\python.exe -m bundle_propensity.pipeline.run_all
# or via the wrapper script:
.venv\Scripts\python.exe scripts/run_pipeline.py
```

Run specific steps:

```powershell
.venv\Scripts\python.exe -m bundle_propensity.pipeline.run_all --steps eda cleanse customer_features transform_features association_rules train_propensity catalogue train_recommender backtest_decision_engine
```

## Start the API and Dashboard

In terminal 1, start the FastAPI service (binds to `127.0.0.1:8000` by default):

```powershell
.venv\Scripts\python.exe -m uvicorn bundle_propensity.api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2, start the multipage Streamlit dashboard:

```powershell
$env:BUNDLE_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run src/bundle_propensity/dashboard/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://localhost:8501` to sign in and access **Bundle Store**, **Create Bundle**, **Decision Engine**, **Assistant**, **Manage Bundles** (admin), and **Analytics**. Interactive API docs are at `http://127.0.0.1:8000/docs`.

## Run Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
