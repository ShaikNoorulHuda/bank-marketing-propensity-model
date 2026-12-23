import importlib

from fastapi.testclient import TestClient

from bank_propensity.data import synthetic
from bank_propensity.train import run

CUSTOMER = {"age": 35, "job": "student", "marital": "single", "education": "tertiary", "default": "no",
            "balance": 1200, "housing": "no", "loan": "no", "contact": "cellular", "day": 12,
            "month": "may", "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "success"}


def client(tmp_path, monkeypatch):
    run(synthetic(2000), value=50, cost=5, out=tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    import bank_propensity.api as api
    importlib.reload(api)
    return TestClient(api.app)


def test_score(tmp_path, monkeypatch):
    r = client(tmp_path, monkeypatch).post("/score", json=[CUSTOMER])
    assert r.status_code == 200
    body = r.json()[0]
    assert 0 <= body["probability"] <= 1 and isinstance(body["call"], bool)


def test_rejects_invalid_input(tmp_path, monkeypatch):
    bad = {**CUSTOMER, "age": 7, "month": "smarch"}
    assert client(tmp_path, monkeypatch).post("/score", json=[bad]).status_code == 422
