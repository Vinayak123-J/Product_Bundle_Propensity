# Campaign architecture

```mermaid
flowchart LR
  A[Both workbook sheets] --> B[Clean invoice lines]
  B --> C[Pre-cutoff FP-Growth]
  B --> D[Historical snapshots]
  C --> D
  D --> E[Train and evaluate]
  E --> F[Saved boosted model]
  F --> G[Current customer scores]
  G --> H[Batch upserts]
  B --> H
  H --> I[(MongoDB)]
  I --> J[Streamlit]
  J -->|Feedback| I
  K[Uploaded CSV] --> L[Session features]
  F --> L
  L --> J
```

The shared workbook loader lives in the existing bundle_propensity package. The campaign modules under src use an independent pair target. All commands run from the repository root. MongoDB stores cleaned lines, customer summaries, mined bundles, scores, feedback and a small runs document containing monthly sales and evaluation results. The dashboard reads the published snapshot. Uploads use the local model and MongoDB catalogue in memory.

Transaction keys hash the cleaned row. Customer keys use the ID. Predictions use pair plus customer. ReplaceOne upserts run in unordered batches of 2,000. Repeating an identical load updates the same documents. A changed dataset does not prune obsolete keys. Use a fresh database for a different cohort. Publication is not atomic across collections. Avoid serving during reloads.

The optional authenticated API uses separate collections except for bundles, where source=retail marks mined records excluded from manual management. The local campaign dashboard has no login. Bind it to localhost and use trusted model files only.
