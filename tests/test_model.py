import numpy as np

from bank_propensity.data import synthetic
from bank_propensity.model import FEATURES, best_threshold, lift_at, temporal_split
from bank_propensity.train import run


def test_duration_is_never_a_feature():
    assert "duration" not in FEATURES


def test_temporal_split_keeps_order():
    df = synthetic(100)
    train, test = temporal_split(df)
    assert train.index.max() < test.index.min()


def test_profit_threshold_beats_calling_everyone():
    rng = np.random.default_rng(1)
    y = rng.random(2000) < 0.1
    p = np.clip(y * 0.4 + rng.random(2000) * 0.5, 0, 1)
    best = best_threshold(y.astype(int), p, value_per_sale=50, cost_per_call=5)
    assert best["profit"] >= best["profit_if_call_everyone"]


def test_lift_of_perfect_ranking():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert lift_at(y, y.astype(float), 0.1) == 10.0


def test_end_to_end_training(tmp_path):
    m = run(synthetic(3000), value=50, cost=5, out=tmp_path)
    assert (tmp_path / "model.joblib").exists() and (tmp_path / "model_card.md").exists()
    assert m["propensity_model"]["roc_auc"] > 0.6
    assert 0 < m["decision"]["threshold"] < 1
