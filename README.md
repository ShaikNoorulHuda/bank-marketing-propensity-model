# Bank Marketing Propensity Model

Decides **whom a bank should call** in a term-deposit campaign. A calibrated gradient-boosting
model ranks customers by their chance of subscribing, and a profit-based rule turns those scores into
a call list. It is trained on the real UCI Bank Marketing data (45,211 calls) and served through a
FastAPI scoring endpoint.

This replaces my 2024 decision-tree version, which had a common flaw: it used **call duration**, which
is only known after the call has happened. Here that leak is removed, and the model card shows how
much it had been inflating the results.

## Architecture

```mermaid
flowchart LR
    D[("UCI Bank Marketing<br/>45,211 calls")] --> L["Leakage control<br/>drop call duration"]
    L --> M["HistGradientBoosting<br/>+ isotonic calibration"]
    M --> E["Evaluation<br/>ROC-AUC · PR-AUC · Brier · lift"]
    M --> T["Profit-optimal threshold<br/>value per sale vs cost per call"]
    E --> C["Model card<br/>+ drift check on newest calls"]
    T --> A["FastAPI /score<br/>validated input → call / don't call"]
    style T fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results (real data, held-out 20%)

| | Propensity model (no leakage) | Old approach (uses call duration) |
|---|---|---|
| ROC-AUC | **0.803** | 0.856, inflated by leakage |
| PR-AUC | 0.460 | 0.507 |
| Brier score | 0.080 | 0.074 |
| Lift in top 10% of customers | **4.4×** | n/a |

**Business impact.** With a sale worth 50 and a call costing 5, the model calls customers scoring at
least 0.09. That is 2,435 calls and 734 sales, for **24,525 expected profit, against 7,685 for calling
everyone**: 3.2× the profit from 27% of the calls.

**Drift check.** Trained on the oldest 80% of calls and tested on the newest 20%, ROC-AUC falls to 0.60,
because the subscription rate jumped from 6.7% to 31.6% in 2010. The model card flags this: in
production, the model needs drift monitoring and scheduled retraining.

Strongest signals (permutation importance): outcome of the previous campaign, month, contact channel.

## Tools and technology

| Area | Technology |
|---|---|
| Modelling | scikit-learn `HistGradientBoostingClassifier` (native categorical support), `CalibratedClassifierCV` (isotonic) |
| Evaluation | ROC-AUC, PR-AUC, Brier score, lift, permutation importance, temporal drift check |
| Decision layer | Profit curve over thresholds (value per sale vs cost per call) |
| Serving | FastAPI + Pydantic v2 (strict input validation), joblib model bundle with version and threshold |
| Governance | Auto-generated model card (`artifacts/model_card.md`), leakage guard covered by tests |
| Testing | pytest: leakage guard, split ordering, profit logic, end-to-end training, API contract |

## Run

```bash
pip install -r requirements.txt
python -m bank_propensity.train                 # downloads the UCI data once, writes artifacts/
python -m bank_propensity.train --value 80 --cost 4   # your own campaign economics
uvicorn bank_propensity.api:app                 # POST /score with a list of customers
pytest                                          # 7 tests, offline (synthetic data)
```

Example request:

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '[{"age":35,"job":"student",
 "marital":"single","education":"tertiary","default":"no","balance":1200,"housing":"no","loan":"no",
 "contact":"cellular","day":12,"month":"may","campaign":1,"pdays":-1,"previous":0,"poutcome":"success"}]'
```

## Project structure

```
bank_propensity/
├── data.py    # UCI download + cache, synthetic data for tests, leakage list
├── model.py   # pipeline, splits, metrics, profit curve, lift, importance
├── train.py   # training CLI, drift check, model card
└── api.py     # FastAPI scoring service
tests/         # model and API tests
```

Data: Moro, Cortez & Rita (2014), *A Data-Driven Approach to Predict the Success of Bank
Telemarketing*, UCI Machine Learning Repository (CC BY 4.0).

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
