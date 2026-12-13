# Before and after

The local branch started at 8a522ce. All 22,046 files, including Git internals and the virtual environment, were read and verified by SHA-256 against a separate backup. The inventory below covers project files individually. Generated interpreter caches, installed packages and Git objects are excluded from the table. Python roles come from module descriptions and definitions. CSV fields and JSON keys identify generated outputs. Secrets were excluded.

## Findings

- The original customer classifier used a broad future multi-item label. The recommender scored individual items. Neither answered the specific same-invoice pair question. Both remain available to the optional dashboard.
- The workbook reader already concatenated all sheets. The pair pipeline reuses it. Earlier cleaning dropped anonymous invoices globally and did not enforce the new product-code rule.
- The optional APIs and dashboard depend on the package under src/bundle_propensity. Its CSVs, models and reports now resolve under data/processed, models and reports. Existing scaling variants serve different transformations. No duplicate user data was removed.
- The old README claimed packaged imports without setting the source path. Optional setup now documents it. Local Mongo variable names differed from the requested ones. The new entry point uses MONGO_URI and MONGO_DB directly.
- The old dashboard testing JSON was unreferenced and superseded by current checks. It is recoverable in history and the backup. The old virtual environment is machine specific and ignored.
- Missing elements included an evaluation runner for named pairs, batch imports, feedback, no-key campaign queries, upload scoring, notebooks and current screenshots.
- The independent GitHub main at fec9563 contained app.py, eda.py, train_model.py, a title-only README, requirements, four pickle artifacts and four plots. The new app, scripts, model and figures supersede these. Both histories are parents of the integration commit.

## Local inventory

|Original path|Responsibility or output|
|---|---|
|.env|Private runtime overrides, retained locally|
|.env.example|Example connection and optional authentication settings|
|.gitignore|Exclusions for private files and generated data|
|pyproject.toml|Package metadata and dependencies|
|README.md|Original platform guide, adapted in docs/platform.md|
|requirements.txt|Pinned Python dependencies|
|.streamlit/config.toml|Dashboard theme|
|.vscode/tasks.json|API and dashboard launchers|
|docs/architecture.md|Original architecture notes, rewritten|
|docs/legacy_testing_report.json|legacy testing report • ['status', 'dashboard_pages', 'dashboard_url', 'api_url', 'customer_dataset']|
|scripts/create_user.py|CLI helper to create or inspect user accounts in MongoDB.|
|scripts/run_pipeline.py|Convenience CLI entrypoint to execute the end-to-end ML pipeline.|
|tests/test_api_step2.py|_free_port, TestStep2ApiAuthBundlesAndDecisionEngine|
|tests/test_assistant.py|_free_port, _FakeSpyProvider, TestLLMProviderFactory, TestAssistantApiAndGuardrails|
|tests/test_backend_api.py|TestBackendServices|
|tests/test_db.py|TestPasswordSecurity, TestMongoDatabaseLayer|
|tests/test_decision_engine.py|_synthetic_transactions, TestDecisionEngineAndLeakage|
|tests/test_features.py|TestConfigAndPaths, TestDataCleansingAndFeatures|
|tests/test_frontend_app.py|TestStreamlitApp|
|tests/__init__.py|Unit and integration test suite for Product Bundle Propensity.|
|src/bundle_propensity/config.py|Centralized project paths and runtime settings.|
|src/bundle_propensity/__init__.py|Core package for product bundle propensity modeling and recommendations.|
|src/bundle_propensity/api/auth.py|Authentication, HMAC bearer tokens, X-API-Key verification, and role guards.|
|src/bundle_propensity/api/dependencies.py|FastAPI dependency providers for shared services and repositories.|
|src/bundle_propensity/api/main.py|FastAPI application entrypoint for the Product Bundle Propensity service.|
|src/bundle_propensity/api/__init__.py|package marker|
|src/bundle_propensity/assistant/llm_provider.py|Swappable LLM provider adapters with safe fallback when no key is configured.|
|src/bundle_propensity/assistant/service.py|Grounded AI Assistant service orchestrating tool calls, LLM phrasing, and chat history.|
|src/bundle_propensity/assistant/tools.py|Read-only backend tools (plus confirmed draft save) used by the AI Assistant.|
|src/bundle_propensity/assistant/__init__.py|AI Assistant package: swappable LLM providers, read-only tools, and chat orchestrator.|
|src/bundle_propensity/dashboard/api_client.py|HTTP client for communicating with the Product Bundle Propensity FastAPI backend.|
|src/bundle_propensity/dashboard/streamlit_app.py|Multipage Streamlit dashboard entrypoint for Product Bundle Propensity AI.|
|src/bundle_propensity/dashboard/__init__.py|package marker|
|src/bundle_propensity/db/mongo_store.py|MongoDB connection manager, collection accessors, and index setup.|
|src/bundle_propensity/db/repositories.py|Validated MongoDB repositories for users, bundles, audit events, and chat history.|
|src/bundle_propensity/db/security.py|Password hashing and verification helpers using PBKDF2-HMAC-SHA256.|
|src/bundle_propensity/db/__init__.py|Database access layer: MongoDB connection, password security, and repositories.|
|src/bundle_propensity/pipeline/association_rules.py|Market basket association rules via Apriori and FP-Growth.|
|src/bundle_propensity/pipeline/backtest_decision_engine.py|Leakage-free temporal backtest for the Bundle Decision Engine.|
|src/bundle_propensity/pipeline/build_datasets.py|Dataset generation steps using shared cleansing and feature builders.|
|src/bundle_propensity/pipeline/decision_engine.py|Bundle Decision Engine: decide best bundle (or No offer), explain with real evidence, and simulate profit.|
|src/bundle_propensity/pipeline/eda.py|Exploratory data analysis report generation.|
|src/bundle_propensity/pipeline/run_all.py|Unified CLI orchestrator for the end-to-end ML pipeline.|
|src/bundle_propensity/pipeline/train_propensity.py|Train and evaluate customer bundle propensity classification models.|
|src/bundle_propensity/pipeline/train_recommender.py|Train chronological 30-day customer-product recommendation model.|
|src/bundle_propensity/pipeline/transform_features.py|Feature scaling, mutual-information selection, and PCA projections.|
|src/bundle_propensity/pipeline/__init__.py|Executable ML workflow steps and end-to-end pipeline orchestrator.|
|src/bundle_propensity/pipeline/data/catalogue.py|Product catalogue generation from source StockCodes and cleansed sales.|
|src/bundle_propensity/pipeline/data/cleanse.py|Transaction data cleansing pipeline.|
|src/bundle_propensity/pipeline/data/loader.py|Shared dataset loading utilities.|
|src/bundle_propensity/pipeline/data/__init__.py|Data ingestion, cleansing, and catalogue builders.|
|src/bundle_propensity/pipeline/features/customer_features.py|Customer-level bundle propensity feature engineering with temporal splitting.|
|src/bundle_propensity/pipeline/features/product_features.py|Pairwise customer-product feature builder shared across training and serving.|
|src/bundle_propensity/pipeline/features/__init__.py|Feature engineering modules for propensity and recommendation models.|
|src/bundle_propensity/dashboard/app_pages/assistant.py|Streamlit page for assistant|
|src/bundle_propensity/dashboard/app_pages/association_rules.py|Streamlit page for association rules|
|src/bundle_propensity/dashboard/app_pages/bundle_store.py|Streamlit page for bundle store|
|src/bundle_propensity/dashboard/app_pages/create_bundle.py|Streamlit page for create bundle|
|src/bundle_propensity/dashboard/app_pages/customer_intelligence.py|Streamlit page for customer intelligence|
|src/bundle_propensity/dashboard/app_pages/data_cleansing.py|Streamlit page for data cleansing|
|src/bundle_propensity/dashboard/app_pages/decision_engine.py|Streamlit page for decision engine|
|src/bundle_propensity/dashboard/app_pages/eda.py|Streamlit page for eda|
|src/bundle_propensity/dashboard/app_pages/evaluation_metrics.py|Streamlit page for evaluation metrics|
|src/bundle_propensity/dashboard/app_pages/feature_engineering.py|Streamlit page for feature engineering|
|src/bundle_propensity/dashboard/app_pages/feature_selection.py|Streamlit page for feature selection|
|src/bundle_propensity/dashboard/app_pages/history_downloads.py|Streamlit page for history downloads|
|src/bundle_propensity/dashboard/app_pages/login.py|Streamlit page for login|
|src/bundle_propensity/dashboard/app_pages/manage_bundles.py|Streamlit page for manage bundles|
|src/bundle_propensity/dashboard/app_pages/missing_values.py|Streamlit page for missing values|
|src/bundle_propensity/dashboard/app_pages/model_comparison.py|Streamlit page for model comparison|
|src/bundle_propensity/dashboard/app_pages/overview.py|Streamlit page for overview|
|src/bundle_propensity/dashboard/app_pages/product_catalogue.py|Streamlit page for product catalogue|
|src/bundle_propensity/dashboard/app_pages/propensity_prediction.py|Streamlit page for propensity prediction|
|src/bundle_propensity/dashboard/app_pages/scaling_pca.py|Streamlit page for scaling pca|
|src/bundle_propensity/api/routers/analytics.py|Analytics, model reports, and dataset export endpoints.|
|src/bundle_propensity/api/routers/assistant.py|AI Assistant chat and history endpoints.|
|src/bundle_propensity/api/routers/auth.py|Authentication and user account endpoints.|
|src/bundle_propensity/api/routers/bundles.py|Bundle Store generation, persistence, workflow, and CSV export endpoints.|
|src/bundle_propensity/api/routers/customers.py|Customer analytics, purchase history, and personalized recommendation endpoints.|
|src/bundle_propensity/api/routers/decision_engine.py|Bundle Decision Engine endpoints: Decide, Explain, Prove (Backtest), Simulate.|
|src/bundle_propensity/api/routers/health.py|Health and service metadata endpoints.|
|src/bundle_propensity/api/routers/predictions.py|Bundle propensity prediction and history endpoints.|
|src/bundle_propensity/api/routers/products.py|Product catalogue endpoints.|
|src/bundle_propensity/api/routers/__init__.py|API router exports.|
|src/bundle_propensity/api/schemas/assistant.py|Schemas for the grounded AI Assistant chat API.|
|src/bundle_propensity/api/schemas/auth.py|Authentication and user management schemas.|
|src/bundle_propensity/api/schemas/bundle.py|Bundle Store request and response schemas.|
|src/bundle_propensity/api/schemas/decision_engine.py|Schemas for Bundle Decision Engine simulation.|
|src/bundle_propensity/api/schemas/prediction.py|Schemas for bundle propensity scoring, health, and prediction logs.|
|src/bundle_propensity/api/schemas/__init__.py|Pydantic request and response schemas for the API.|
|src/bundle_propensity/api/services/analytics_service.py|Analytics and reporting service serving processed datasets and evaluation artifacts.|
|src/bundle_propensity/api/services/bundle_service.py|Service for generating real rule/model bundles and managing persisted Bundle Store items.|
|src/bundle_propensity/api/services/decision_engine_service.py|Service wrapper for the Bundle Decision Engine and zero-leakage backtest report.|
|src/bundle_propensity/api/services/propensity_service.py|Propensity inference service backed by the serialized sklearn pipeline.|
|src/bundle_propensity/api/services/recommendation_service.py|Product catalogue, customer analytics, and personalized 30-day recommendations.|
|src/bundle_propensity/api/services/__init__.py|Domain and inference services.|
|data/interim/cleaned_online_retail.csv|cleaned online retail • InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country,Revenue|
|data/processed/customer_data.csv|customer data • CustomerID,total_orders,total_spend,total_quantity,unique_products,avg_order_value,avg_items_per_order,days_si|
|data/processed/minmax_scaled_customer_data.csv|minmax scaled customer data • total_orders,total_spend,total_quantity,unique_products,avg_order_value,avg_items_per_order,days_since_last_or|
|data/processed/product_catalogue.csv|product catalogue • StockCode,Description,UnitPrice,TotalQuantitySold,NumberOfInvoices,NumberOfUniqueCustomers,TotalRevenue|
|data/processed/transformed_customer_data.csv|transformed customer data • total_orders,total_spend,total_quantity,unique_products,avg_order_value,avg_items_per_order,days_since_last_or|
|data/raw/online_retail_II.xlsx|Both original Online Retail II sheets, retained locally|
|artifacts/models/feature_scalers.pkl|Saved feature scalers|
|artifacts/models/product_recommender_model.pkl|Saved product recommender model|
|artifacts/models/propensity_model.pkl|Saved propensity model|
|artifacts/reports/association_rules.csv|association rules • antecedents,consequents,antecedent support,consequent support,support,confidence,lift,representativity,leverag|
|artifacts/reports/confusion_matrix.json|confusion matrix • ['labels', 'matrix']|
|artifacts/reports/decision_engine_backtest.json|decision engine backtest • ['backtest_window', 'leakage_guarantee', 'strategies']|
|artifacts/reports/eda_report.json|eda report • ['shape', 'dtypes', 'missing_values', 'duplicate_records', 'unique_customers']|
|artifacts/reports/feature_importance.csv|feature importance • feature,importance|
|artifacts/reports/feature_selection.json|feature selection • ['method', 'selected_features']|
|artifacts/reports/model_comparison.json|model comparison • ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']|
|artifacts/reports/model_metrics.json|model metrics • ['best_model', 'training_rows', 'testing_rows', 'temporal_cutoff', 'features']|
|artifacts/reports/pca_components.csv|pca components • PC1,PC2|
|artifacts/reports/pca_report.json|pca report • ['n_components', 'explained_variance_ratio', 'cumulative_explained_variance']|
|artifacts/reports/product_recommender_metrics.json|product recommender metrics • ['model', 'forecast_horizon_days', 'min_customer_history_days', 'temporal_test_start', 'training_snapshots']|
|artifacts/reports/product_recommender_test_predictions.csv|product recommender test predictions • CustomerID,StockCode,snapshot,target,probability,sample_weight|
|artifacts/reports/roc_curve.csv|roc curve • false_positive_rate,true_positive_rate|
|artifacts/reports/test_predictions.csv|test predictions • actual,probability|
