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

## Assistant questions

**What makes an answer grounded?** The assistant retrieves a small evidence table before composing a response. It checks saved model metadata and evaluation values against MongoDB. Missing or inconsistent evidence blocks a performance claim.

**Can a prompt alter MongoDB?** The campaign assistant has no mutation tools. It uses fixed filters and validates IDs. The separate campaign simulator records decisions through explicit buttons.

**What leaves the machine?** With default settings, no provider request is made. Optional providers receive only prepared aggregate text. Customer IDs, audience lists, uploaded histories and raw prompts stay local.

**What if a provider fails or changes a number?** The campaign assistant keeps the local answer. It rejects empty or numerically inconsistent rewrites. Semantic mistakes are still possible, so the evidence remains visible.

**What is the difference between high lift and high customer propensity?** Lift measures co-occurrence relative to independent purchase rates. Propensity estimates a future purchase for one customer and one pair. A high-lift pair may have a small audience.

**Can it answer any question?** No. It supports a bounded set of questions and a frozen catalogue. It cannot demonstrate causal discount response, infer profit without costs or report a classification accuracy that was never measured.
