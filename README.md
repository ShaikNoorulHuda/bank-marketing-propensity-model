# Bank Term-Deposit Prediction with a Decision Tree

Predicts whether a bank customer will subscribe to a term deposit after a marketing
call, using a decision tree classifier on the bank marketing dataset, and explains
which factors drive the decision.

## Pipeline

```mermaid
flowchart LR
    D["BankCustomerData.csv<br/>16 features + term_deposit"] --> E["Encode categoricals<br/>job · marital · education · month …"]
    E --> S["Stratified 70/30 split"]
    S --> T["DecisionTreeClassifier<br/>optional max depth"]
    T --> M["Accuracy · precision · recall<br/>confusion matrix"]
    T --> F["Feature importance<br/>+ tree diagram"]
    style T fill:#0b5d63,color:#fff,stroke:#08454a
```

## Tools and technology

| Area | Technology |
|---|---|
| Language | Python 3 |
| Data prep | pandas (explicit category encodings, schema checks) |
| Model | scikit-learn `DecisionTreeClassifier`, stratified `train_test_split` |
| Evaluation | accuracy, classification report, confusion matrix, feature importances |
| Visualisation | scikit-learn `plot_tree` + matplotlib |

## Run

```bash
pip install -r requirements.txt
python train_decision_tree.py --csv BankCustomerData.csv
python train_decision_tree.py --csv BankCustomerData.csv --max-depth 5 --plot tree.png
```

The dataset is the public bank marketing data (UCI / Kaggle "Bank Customer Data"), with
columns `age, job, marital, education, default, balance, housing, loan, contact, day,
month, duration, campaign, pdays, previous, poutcome, term_deposit`.

## Notes

- `--max-depth` matters: an unlimited tree memorises the training data. A depth of 4–6
  gives a readable tree that generalises better.
- `duration` (call length) is usually the strongest predictor, but it is only known
  after the call, so a production model for choosing whom to call should exclude it.

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
