"""Train, compare against the leaky baseline, pick a profit-optimal threshold, write a model card.

    python -m bank_propensity.train                    # real UCI data (downloads 0.5 MB once)
    python -m bank_propensity.train --synthetic        # quick offline run
    python -m bank_propensity.train --value 80 --cost 4
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import joblib

from . import __version__
from .data import LEAKY, NUMERIC, CATEGORICAL, load_uci, synthetic
from .model import (best_threshold, importance, leaky_baseline, lift_at, propensity_pipeline, random_split,
                    scores, temporal_split, xy)


def drift_check(df, seed: int = 0) -> dict:
    """Train on the older 80% of calls, test on the newest 20%: does the model survive the future?"""
    old, new = temporal_split(df)
    m = propensity_pipeline(seed).fit(*xy(old))
    X_new, y_new = xy(new)
    return {"train_base_rate": round(float(xy(old)[1].mean()), 4), **scores(y_new, m.predict_proba(X_new)[:, 1])}


def run(df, value: float, cost: float, out: Path, seed: int = 0) -> dict:
    train, test = random_split(df, seed=seed)
    X_tr, y_tr = xy(train)
    X_te, y_te = xy(test)

    leaky = leaky_baseline(seed).fit(*xy(train, CATEGORICAL + NUMERIC + LEAKY))
    p_leaky = leaky.predict_proba(xy(test, CATEGORICAL + NUMERIC + LEAKY)[0])[:, 1]

    model = propensity_pipeline(seed).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]

    metrics = {
        "version": __version__,
        "trained_on": str(date.today()),
        "rows": {"train": len(train), "test": len(test)},
        "leaky_baseline_uses_duration": scores(y_te, p_leaky),
        "propensity_model": scores(y_te, p),
        "lift_top_10pct": lift_at(y_te, p, 0.10),
        "decision": {"value_per_sale": value, "cost_per_call": cost, **best_threshold(y_te, p, value, cost)},
        "top_features": importance(model, X_te, y_te, seed),
        "drift_check_future_20pct": drift_check(df, seed),
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": metrics["decision"]["threshold"], "version": __version__},
                out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "model_card.md").write_text(model_card(metrics))
    return metrics


def model_card(m: dict) -> str:
    pm, lb, d = m["propensity_model"], m["leaky_baseline_uses_duration"], m["decision"]
    feats = "\n".join(f"| {k} | {v} |" for k, v in m["top_features"].items())
    return f"""# Model card: term-deposit propensity v{m['version']}

**Purpose.** Rank customers before a phone campaign so the bank calls the people most likely to open a
term deposit. **Not for** credit decisions or pricing.

**Data.** UCI Bank Marketing (Portuguese bank, May 2008 - Nov 2010). Stratified split:
{m['rows']['train']} calls for training, {m['rows']['test']} for testing.

**Leakage control.** `duration` (call length) is excluded: it is only known after the call.

| Metric (held-out test set) | Propensity model | Leaky baseline (uses duration) |
|---|---|---|
| ROC-AUC | {pm['roc_auc']} | {lb['roc_auc']} |
| PR-AUC | {pm['pr_auc']} | {lb['pr_auc']} |
| Brier score (lower is better) | {pm['brier']} | {lb['brier']} |

Base rate: {pm['base_rate']}. Lift in top 10%: {m['lift_top_10pct']}x.

**Decision rule.** With a sale worth {d['value_per_sale']} and a call costing {d['cost_per_call']}, call customers
scoring >= {d['threshold']}: {d['calls']} calls, {d['sales']} sales, expected profit {d['profit']:.0f}
(calling everyone: {d['profit_if_call_everyone']:.0f}).

**Most important features (permutation, PR-AUC drop).**

| Feature | Importance |
|---|---|
{feats}

**Drift check.** Trained on the oldest 80% of calls (subscription rate {m['drift_check_future_20pct']['train_base_rate']})
and tested on the newest 20% (rate {m['drift_check_future_20pct']['base_rate']}): ROC-AUC
{m['drift_check_future_20pct']['roc_auc']}, Brier {m['drift_check_future_20pct']['brier']}. Customer behaviour shifted sharply in
2010, so in production this model needs drift monitoring and scheduled retraining.

**Limitations.** Data is from one bank 2008-2010 (including the financial crisis); retrain and re-check
calibration before any real use. Protected attributes (age, marital status) are present in the data;
review fairness with the business before deployment.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--value", type=float, default=50.0, help="value of one term-deposit sale")
    ap.add_argument("--cost", type=float, default=5.0, help="cost of one call")
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    args = ap.parse_args()
    df = synthetic() if args.synthetic else load_uci()
    print(json.dumps(run(df, args.value, args.cost, args.out), indent=2))


if __name__ == "__main__":
    main()
