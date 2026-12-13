# Predicting repeat basket purchases

The goal is to prioritize returning customers for a two-product offer. Both sheets contain 1,067,371 records. Filtering removed 64,157 lines. The remaining 1,003,214 lines cover 39,516 invoices. Of these lines, 776,577 have usable IDs. Anonymous sales enter discovery and aggregate summaries.

![Monthly gross sales](figures/sales.png)

November 2011 gross sales reached £1,452,112.69. December 2011 ends on 9 December, so a month-over-month decline there is misleading.

FP-Growth used invoices before 1 October 2010 with minimum support 0.4%, a maximum of two products and lift above one. The 20 most frequent qualifying pairs form a fixed catalogue. The leading pair, 21212 and 84991, had 4.07% support, 42.73% A-to-B confidence and 6.05× association lift.

Six 60-day label windows start every 60 days from 1 October 2010 to 28 July 2011. Each uses only earlier history. The training set contains 536,620 customer–pair observations and 6,202 positives. The independent later window spans 10 October through 8 December 2011. Its 109,660 observations contain 1,124 positives (1.025%). The final partial day is outside this evaluation.

|Model|ROC AUC|PR AUC (average precision)|Precision at 500|Lift at 500|
|---|---:|---:|---:|---:|
|Pair popularity|0.58605|0.01277|0.006|0.5854×|
|Logistic regression|0.88319|0.22336|0.414|40.3908×|
|Boosted trees|0.91372|0.23834|0.412|40.1957×|

The baseline assigns each pair its training conversion rate. Ties use a fixed seeded shuffle. Lift divides global precision by holdout prevalence. The global 500 may include multiple pairs for a single customer. This result does not estimate performance for the top 500 of each bundle.

The dashboard uses the boosted model for ranking across cutoffs. Logistic retrieved one more positive at 500, too small a difference to establish a reliable advantage. No confidence intervals or causal effects were estimated. The current snapshot uses history through 9 December 2011 and has no observed future outcomes. Check drift, coverage and calibration on recent data before operational use.
