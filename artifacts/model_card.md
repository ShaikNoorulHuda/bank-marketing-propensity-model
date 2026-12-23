# Model card: term-deposit propensity v2.0.0

**Purpose.** Rank customers before a phone campaign so the bank calls the people most likely to open a
term deposit. **Not for** credit decisions or pricing.

**Data.** UCI Bank Marketing (Portuguese bank, May 2008 - Nov 2010). Stratified split:
36168 calls for training, 9043 for testing.

**Leakage control.** `duration` (call length) is excluded: it is only known after the call.

| Metric (held-out test set) | Propensity model | Leaky baseline (uses duration) |
|---|---|---|
| ROC-AUC | 0.8029 | 0.856 |
| PR-AUC | 0.46 | 0.5071 |
| Brier score (lower is better) | 0.0802 | 0.0736 |

Base rate: 0.117. Lift in top 10%: 4.42x.

**Decision rule.** With a sale worth 50.0 and a call costing 5.0, call customers
scoring >= 0.09: 2435 calls, 734 sales, expected profit 24525
(calling everyone: 7685).

**Most important features (permutation, PR-AUC drop).**

| Feature | Importance |
|---|---|
| poutcome | 0.133 |
| month | 0.1255 |
| contact | 0.073 |
| day | 0.0495 |
| housing | 0.0171 |
| pdays | 0.0118 |

**Drift check.** Trained on the oldest 80% of calls (subscription rate 0.0673)
and tested on the newest 20% (rate 0.3158): ROC-AUC
0.5981, Brier 0.2722. Customer behaviour shifted sharply in
2010, so in production this model needs drift monitoring and scheduled retraining.

**Limitations.** Data is from one bank 2008-2010 (including the financial crisis); retrain and re-check
calibration before any real use. Protected attributes (age, marital status) are present in the data;
review fairness with the business before deployment.
