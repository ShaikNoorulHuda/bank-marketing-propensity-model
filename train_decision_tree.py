"""Predict whether a bank customer subscribes to a term deposit with a decision tree.

Dataset: bank marketing data (BankCustomerData.csv) with a `term_deposit` (yes/no) target.

Usage:
    python train_decision_tree.py --csv BankCustomerData.csv
    python train_decision_tree.py --csv BankCustomerData.csv --max-depth 5 --plot tree.png
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

TARGET = "term_deposit"

# Ordinal / label encodings for the categorical columns (kept from the original analysis).
ENCODINGS = {
    "marital": {"married": 0, "single": 1, "divorced": 2},
    "housing": {"no": 0, "yes": 1},
    "loan": {"no": 0, "yes": 1},
    "default": {"no": 0, "yes": 1},
    "poutcome": {"unknown": 0, "success": 1, "other": 2, "failure": 3},
    "month": {m: i for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])},
    "job": {j: i for i, j in enumerate(
        ["management", "technician", "entrepreneur", "blue-collar", "unknown", "student", "retired",
         "services", "admin.", "unemployed", "self-employed", "housemaid"])},
    "education": {"primary": 0, "secondary": 1, "tertiary": 2, "unknown": 3},
    "contact": {"cellular": 0, "telephone": 1, "unknown": 2},
}

FEATURES = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
            "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome"]


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = df.copy()
    for col, mapping in ENCODINGS.items():
        unknown = set(df[col].dropna().unique()) - set(mapping)
        if unknown:
            raise ValueError(f"Column '{col}' has values with no encoding: {sorted(unknown)}")
        df[col] = df[col].map(mapping)
    return df[FEATURES], df[TARGET].astype(str)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="path to BankCustomerData.csv")
    ap.add_argument("--max-depth", type=int, default=None, help="limit tree depth to reduce overfitting")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", help="save the top of the tree as a PNG")
    args = ap.parse_args()

    X, y = prepare(pd.read_csv(args.csv))
    print(f"{len(X)} customers, target balance:\n{y.value_counts(normalize=True).round(3)}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    clf = DecisionTreeClassifier(max_depth=args.max_depth, random_state=args.seed).fit(X_train, y_train)
    pred = clf.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred))
    print("Confusion matrix (rows = actual):")
    print(confusion_matrix(y_test, pred, labels=clf.classes_), "labels:", list(clf.classes_))

    top = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False).head(5)
    print("\nTop features:\n", top.round(3).to_string())

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.tree import plot_tree

        plt.figure(figsize=(24, 12))
        plot_tree(clf, max_depth=3, feature_names=FEATURES, class_names=list(clf.classes_),
                  filled=True, rounded=True, fontsize=9)
        plt.savefig(args.plot, dpi=110, bbox_inches="tight")
        print(f"\nTree saved to {args.plot}")


if __name__ == "__main__":
    main()
