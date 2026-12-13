# Product Bundle Propensity

Which returning customers are likely to buy **both products on one invoice in the next 60 days**? The dashboard turns two years of Online Retail II transactions into ranked campaign lists. A retail planner can compare pairs, inspect prior purchases, estimate gross revenue, download an audience and record a decision.

![Campaign overview with sales and the leading product pair](reports/figures/overview.png)

## Results

The holdout covers 10 October through 8 December 2011. Among 109,660 eligible customer–pair combinations, 1,124 were positive. These are out-of-time rankings. They do not measure incremental sales from an offer.

|Model|ROC AUC|PR AUC (AP)|Precision @500|Lift @500|
|---|---:|---:|---:|---:|
|Training conversion per pair|0.58605|0.01277|0.006|0.5854×|
|Logistic regression|0.88319|0.22336|0.414|40.3908×|
|Boosted trees|0.91372|0.23834|0.412|40.1957×|

Boosting achieved the highest average precision. Logistic captured 207 purchases in the top 500, one more than boosting. The dashboard uses the boosted model. [Evaluation details](reports/project_report.md) · [Machine-readable results](reports/metrics.json)

## Architecture

```mermaid
flowchart LR
  Workbook --> Clean --> Baskets[FP-Growth pairs]
  Clean --> RFM[Customer history]
  Baskets --> Snapshots
  RFM --> Snapshots
  Snapshots --> Training --> Scores
  Scores --> MongoDB
  Clean --> MongoDB
  MongoDB --> Streamlit
  Streamlit --> Assistant --> Queries[Fixed read-only queries]
  Queries --> MongoDB
  Queries --> Reports[Saved metrics and metadata]
  Assistant --> Summaries[Optional aggregate phrasing]
  Streamlit --> Feedback[(MongoDB feedback)]
  CSV --> Streamlit
  Training --> Model --> Streamlit
```

## Run locally

Use Python 3.14 as tested, MongoDB Community Server and optionally Compass. Run PowerShell from the repository root. On a new clone, create the raw folder and place the original [Online Retail II workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii) at `data/raw/online_retail_II.xlsx`. Do not export the sheets separately.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force data/raw
```

With the workbook in place, this single command reproduces pair discovery, training, evaluation, figures and scoring.

```powershell
.\.venv\Scripts\python.exe scripts/train.py
```

Start the MongoDB service from Windows Services. The default settings are `MONGO_URI=mongodb://localhost:27017` and `MONGO_DB=bundle_propensity`. Set these in .env to override. The campaign app needs no API key or FastAPI process.

```powershell
.\.venv\Scripts\python.exe scripts/load_to_mongo.py
.\.venv\Scripts\python.exe -m streamlit run app/main.py --server.address=127.0.0.1
```

Open [the dashboard](http://localhost:8501). In Compass select **Add new connection**, paste the same URI, connect and refresh **bundle_propensity**. Inspect transactions (1,003,214), customers (5,852), bundles (20), predictions (117,040) and feedback (initially empty). The runs collection stores the dashboard summary. Filter bundles with `{"source":"retail"}` if using the optional store too. A second identical import preserves decisions and counts.

![Bundle simulator with discount, response change and audience controls](reports/figures/explore.png)

## Demonstration

1. Compare monthly sales and customer profiles in Data Insights. December 2011 is partial.
2. Select a pair in Bundle Explorer. Review support, confidence and lift, adjust the audience and download the ranking. Accept or reject records a campaign decision.
3. Inspect a customer’s past purchases. For new customers upload a CSV with complete history and the following headings.

```csv
Invoice,StockCode,Quantity,InvoiceDate,Price,Customer ID
1,21212,2,2012-01-01,0.55,12345
```

4. Compare holdout metrics, then ask the local assistant “Which bundle has highest lift?” or “What was the peak sales month?” It recognizes a limited set of intents.

## Tests

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_campaign.py -v
```

For the original API, dashboard and full integration suite, first generate their separate local artifacts on a new clone. The existing Desktop checkout already contains them. Use a development MongoDB instance for integration tests.

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe scripts/run_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## AI Assistant

![Assistant showing ranked pairs and the MongoDB records behind the answer](reports/figures/assistant.png)

Select **AI Assistant** in the dashboard. Choose a product and a pair or include the stock codes in a question. The newest reply appears first. Open **Source data** to inspect its evidence. The session keeps the last 20 questions until you clear chat or close the session.

|Try asking|How the answer is calculated|
|---|---|
|Which bundles have the highest lift?|Rank the mined catalogue by association lift.|
|What should I bundle with this product?|Filter on either side of the selected product and compare lift. Try “What should I bundle with 21212?”|
|Which customers should I target for this bundle?|Read the five highest stored probabilities for the selected pair. Customer data stays local.|
|Why was this bundle recommended?|Show support, directional confidence and lift for that pair. This explains discovery, not individual model attribution.|
|How accurate is the model?|Compare saved metadata and metrics with the published MongoDB run. Report ROC AUC, average precision and precision at 500. No threshold accuracy was measured.|

### How it works

Streamlit sends the question to `src/assistant/answers.py`. A fixed set of intents selects read-only functions in `src/assistant/queries.py`. A customer ID must be a positive integer. Pair IDs come from the catalogue. User text never becomes executable code, a MongoDB expression or a provider prompt. Unsupported questions receive a clarification or a missing-data response.

By default `LLM_PROVIDER=none` uses local rules. MongoDB must be running. For optional phrasing, configure `LLM_PROVIDER`, `LLM_MODEL` and `LLM_API_KEY` in the local .env and restart Streamlit. Use openai, openai_compatible, gemini or ollama. Set `LLM_BASE_URL` only for a trusted compatible endpoint or local Ollama. Ollama needs a locally available model and no key.

Only a prepared aggregate summary can go to a provider. Customer questions bypass it. The campaign page keeps the verified answer and labels optional provider text separately. Missing credentials, errors, empty responses or changed numbers revert to local text. Matching numbers cannot guarantee correct interpretation. Verify the evidence before making a decision. The separate authenticated platform restricts provider requests to aggregate model quality.

Catalogue and report caches expire after 60 seconds. The upload estimator is cached by file modification time. Chat history is session-local. Close the session or clear it before sharing the screen.

## Development checks

Run these commands in the activated project environment after installing requirements. The sample suite uses small test fixtures and a mocked database. It requires neither the workbook nor a provider key. GitHub Actions runs the same checks on pushes and pull requests.

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q tests/test_campaign.py tests/test_grounding.py
```

For the full integration suite, make sure MongoDB and both sets of local pipeline artifacts are available as described above. Run `python -m pytest -q`.

## Scope and limitations

The catalogue is frozen before training. It excludes new products and infrequent combinations. The historic UK retail data may transfer poorly to current campaigns. Rankings are evaluated globally and probabilities are uncalibrated. The simulator assumes one pair per conversion. Discount response is hypothetical. Customer IDs and exports should stay private. Keep this unauthenticated dashboard on localhost.

[Architecture](docs/architecture.md) · [Field definitions](docs/data_dictionary.md) · [Viva](docs/viva.md) · [File audit](docs/audit.md) · [Optional authenticated platform](docs/platform.md)
