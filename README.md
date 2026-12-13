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

## Scope and limitations

The catalogue is frozen before training. It excludes new products and infrequent combinations. The historic UK retail data may transfer poorly to current campaigns. Rankings are evaluated globally and probabilities are uncalibrated. The simulator assumes one pair per conversion. Discount response is hypothetical. Customer IDs and exports should stay private. Keep this unauthenticated dashboard on localhost.

[Architecture](docs/architecture.md) · [Field definitions](docs/data_dictionary.md) · [Viva](docs/viva.md) · [File audit](docs/audit.md) · [Optional authenticated platform](docs/platform.md)
