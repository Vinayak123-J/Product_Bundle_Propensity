# Data dictionary

|Field|Definition|
|---|---|
|InvoiceNo, InvoiceDate|Invoice identifier and recorded transaction timestamp, using the workbook's local clock|
|StockCode, Description, Country|Uppercase product code, source label and billing country|
|Quantity, UnitPrice, Revenue|Positive units, GBP per unit and their product before returns|
|CustomerID|Integer customer reference. Missing values are retained only in aggregate sales and baskets|
|days, orders, spend|Whole days since latest purchase, distinct invoices and lifetime gross GBP before the snapshot|
|a, b, bundle|Two distinct item codes in lexical order and their hyphenated key|
|count_a, count_b, together|Historical invoice counts with A, B or both for this customer|
|support, confidence, lift|P(A and B), P(B given A), and P(B given A) / P(B) in discovery invoices|
|price|Sum of full-history median unit prices, used only for simulation|
|target|At least one shared invoice in the 60 days beginning at the snapshot|
|probability|Boosted model estimate between zero and one|
|decision, created|Accept or Reject for a proposed campaign and timestamp in UTC|

The upload accepts Invoice, Price and Customer ID as aliases. Use ISO dates. The stock-code rule accepts five digits and up to two letters. It removes service codes such as POST and can exclude unusual legitimate items. Exact duplicate lines are removed after normalization. Negative sales and cancellations never enter the gross sales total.
