# Viva preparation

**What is unique here?** The decision unit is a named customer and a fixed pair. The project joins historical co-purchase evidence, a future same-invoice outcome, a downloadable audience, a sensitivity calculation and stored decisions. These methods are established techniques.

**Why did you change the original target?** Any multi-item order can be positive even if neither proposed item appears. The original platform remains available for that broader question.

**Where could leakage occur?** Mining pairs on all dates, fitting a scaler on held-out customers or using future sales for features would leak information. Discovery ends before the first training snapshot and the scaler is inside the logistic pipeline. Full-history names and prices are for display and simulation only.

**Why do customers repeat across splits?** The decision concerns returning customers. Different dates for the same customer simulate repeat campaigns. Rows are correlated, so their count overstates independent sample size.

**Why do the rankings differ?** ROC AUC considers all positive-negative rankings. Average precision emphasizes successful retrieval of scarce positives. A top-500 budget examines one operating point. Logistic found 207 positives and boosting found 206.

**Can the discount increase sales?** The data do not establish a causal response. The slider changes price and a separate assumption changes demand. Test randomized offers against a holdout before claiming incremental revenue.

**How reliable are the probabilities?** They come directly from the classifier. Ranking is evaluated, calibration is unverified. A later validation period and reliability curves are appropriate before budgeting.

**What happens if MongoDB stops?** The local app reports the connection problem. The workbook pipeline can still run offline.

**Is the assistant generative?** The campaign assistant matches supported questions to read-only queries. It has no external dependency and gives help for unknown requests. The optional authenticated platform has a separate LLM integration.
