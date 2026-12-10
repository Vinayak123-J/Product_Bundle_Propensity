# AI Product Bundle Propensity Modeler

Production-structured ML pipeline, FastAPI prediction/analytics service, MongoDB prediction history store, and multipage Streamlit dashboard based on the Online Retail II dataset.

## Project Structure

```text
product-bundle-propensity/
├── .streamlit/                 # Streamlit theme and UI configuration
├── .vscode/                    # VS Code background launch tasks
├── artifacts/
│   ├── models/                 # Trained .pkl model and scaler binaries
│   └── reports/                # EDA, PCA, association rules, evaluation metrics, test predictions
├── backend/                    # Layered FastAPI service
│   ├── main.py                 # App factory and lifespan
│   ├── dependencies.py         # Service and repository providers
│   ├── repositories/           # MongoDB prediction log repository
│   ├── routers/                # Health, predictions, products, customers, analytics
│   ├── schemas/                # Pydantic request/response contracts
│   └── services/               # Propensity inference, recommendations, analytics
├── data/
│   ├── raw/                    # Source Online Retail II workbook
│   ├── interim/                # Cleansed transaction CSV
│   └── processed/              # Engineered customer datasets and product catalogue
├── frontend/                   # Decoupled multipage Streamlit dashboard
│   ├── streamlit_app.py        # Navigation entrypoint (st.navigation)
│   ├── api_client.py           # Cached HTTP client for the FastAPI backend
│   └── app_pages/              # Individual dashboard page modules
├── src/
│   └── bundle_propensity/      # Core ML package
│       ├── config.py           # Centralized paths and .env settings
│       ├── data/               # Shared loaders, cleansing, and catalogue builders
│       ├── features/           # Customer and pairwise customer-product features
│       └── pipelines/          # Modular pipeline steps and run_all CLI
├── tests/                      # Unit, backend API, and Streamlit AppTest suite
├── .env.example                # Environment variable template
├── pyproject.toml              # Package metadata
└── requirements.txt            # Runtime dependencies
```

## Run the ML Pipeline

Run the full workflow or individual steps from the project root using `.venv`:

```powershell
# Run every step end-to-end
.venv\Scripts\python.exe -m bundle_propensity.pipelines.run_all

# Or run specific steps
.venv\Scripts\python.exe -m bundle_propensity.pipelines.run_all --steps eda cleanse customer_features transform_features association_rules train_propensity catalogue train_recommender
```

## Start the API and Dashboard

Copy `.env.example` to `.env` and adjust settings if needed.

In terminal 1, start the FastAPI backend:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

In terminal 2, start the multipage Streamlit frontend:

```powershell
$env:BUNDLE_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

Open the dashboard at `http://localhost:8501` and interactive API docs at `http://localhost:8000/docs`.

## Run Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
