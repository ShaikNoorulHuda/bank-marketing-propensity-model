"""Pipeline, evaluation, profit-optimal threshold and lift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, LEAKY, NUMERIC, TARGET

FEATURES = CATEGORICAL + NUMERIC


def random_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    """Stratified random split: the standard benchmark view of this dataset."""
    from sklearn.model_selection import train_test_split

    return train_test_split(df, test_size=test_frac, stratify=df[TARGET], random_state=seed)


def temporal_split(df: pd.DataFrame, test_frac: float = 0.2):
    """The file is in call order, so the last rows are the most recent: test on the future."""
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]


def xy(df: pd.DataFrame, features=FEATURES):
    return df[features], (df[TARGET] == "yes").astype(int)


def propensity_pipeline(seed: int = 0) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    gbm = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))), random_state=seed)
    # Isotonic calibration so a score of 0.30 really means ~30% of such customers subscribe.
    return Pipeline([("pre", pre), ("clf", CalibratedClassifierCV(gbm, method="isotonic", cv=3))])


def leaky_baseline(seed: int = 0) -> Pipeline:
    """The original 2024 approach: a decision tree that also sees call duration."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC + LEAKY),
    ])
    return Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(max_depth=6, random_state=seed))])


def scores(y, p) -> dict:
    return {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4), "base_rate": round(float(np.mean(y)), 4)}


def profit_curve(y, p, value_per_sale: float, cost_per_call: float) -> pd.DataFrame:
    """Expected campaign profit if we call everyone scoring at or above each threshold."""
    rows = []
    for t in np.round(np.arange(0.02, 0.81, 0.01), 2):
        call = p >= t
        sales = int((call & (y == 1)).sum())
        calls = int(call.sum())
        rows.append({"threshold": t, "calls": calls, "sales": sales,
                     "profit": sales * value_per_sale - calls * cost_per_call})
    return pd.DataFrame(rows)


def best_threshold(y, p, value_per_sale: float, cost_per_call: float) -> dict:
    curve = profit_curve(np.asarray(y), np.asarray(p), value_per_sale, cost_per_call)
    best = curve.loc[curve.profit.idxmax()]
    everyone = int(np.sum(y)) * value_per_sale - len(y) * cost_per_call
    return {"threshold": float(best.threshold), "calls": int(best.calls), "sales": int(best.sales),
            "profit": float(best.profit), "profit_if_call_everyone": float(everyone)}


def lift_at(y, p, top_frac: float = 0.1) -> float:
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(len(p) * top_frac))
    top = np.argsort(-p)[:k]
    return round(float(y[top].mean() / y.mean()), 2)


def importance(model: Pipeline, X, y, seed: int = 0, n: int = 6) -> dict:
    r = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=seed)
    s = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False).head(n)
    return {k: round(float(v), 4) for k, v in s.items()}
