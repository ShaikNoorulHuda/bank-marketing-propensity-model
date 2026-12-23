"""Load the UCI Bank Marketing dataset (or a synthetic stand-in for tests)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET = "y"
# `duration` is the length of the sales call. It is only known AFTER the call, so a model
# that decides WHOM to call must not use it (classic target leakage).
LEAKY = ["duration"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]


def load_uci(cache_dir: str | Path = "data") -> pd.DataFrame:
    """Download bank-full.csv (45,211 calls, May 2008 - Nov 2010) once and cache it."""
    cache = Path(cache_dir) / "bank-full.csv"
    if not cache.exists():
        import requests

        cache.parent.mkdir(parents=True, exist_ok=True)
        outer = zipfile.ZipFile(io.BytesIO(requests.get(UCI_URL, timeout=120).content))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
        cache.write_bytes(inner.read("bank-full.csv"))
    return pd.read_csv(cache, sep=";")


def synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Small dataset with the same schema, used by the tests (no download)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "job": rng.choice(["admin.", "technician", "student", "retired", "blue-collar"], n),
        "marital": rng.choice(["married", "single", "divorced"], n),
        "education": rng.choice(["primary", "secondary", "tertiary", "unknown"], n),
        "default": rng.choice(["no", "yes"], n, p=[0.98, 0.02]),
        "balance": rng.normal(1300, 3000, n).round(),
        "housing": rng.choice(["yes", "no"], n),
        "loan": rng.choice(["no", "yes"], n, p=[0.85, 0.15]),
        "contact": rng.choice(["cellular", "telephone", "unknown"], n),
        "day": rng.integers(1, 32, n),
        "month": rng.choice(["may", "jun", "jul", "aug", "oct", "mar"], n),
        "duration": rng.integers(5, 2000, n),
        "campaign": rng.integers(1, 10, n),
        "pdays": np.where(rng.random(n) < 0.8, -1, rng.integers(1, 400, n)),
        "previous": rng.integers(0, 5, n),
        "poutcome": rng.choice(["unknown", "failure", "success", "other"], n, p=[0.8, 0.1, 0.05, 0.05]),
    })
    logit = (-2.6 + 2.2 * (df.poutcome == "success") + 0.8 * df.job.isin(["student", "retired"])
             - 0.15 * df.campaign + 0.002 * df.duration)
    df[TARGET] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return df
