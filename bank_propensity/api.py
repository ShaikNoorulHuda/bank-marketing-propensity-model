"""Scoring API.  uvicorn bank_propensity.api:app --reload"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import FEATURES

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.joblib")
app = FastAPI(title="Term-deposit propensity API", version="2.0.0")


class Customer(BaseModel):
    age: int = Field(ge=18, le=100)
    job: str
    marital: Literal["married", "single", "divorced", "unknown"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: Literal["yes", "no"]
    balance: float
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    contact: Literal["cellular", "telephone", "unknown"]
    day: int = Field(ge=1, le=31)
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    campaign: int = Field(ge=1, description="contacts during this campaign, including this one")
    pdays: int = Field(ge=-1, description="days since last contact, -1 = never contacted")
    previous: int = Field(ge=0)
    poutcome: Literal["unknown", "failure", "success", "other"]


class Score(BaseModel):
    probability: float
    call: bool
    threshold: float
    model_version: str


@lru_cache
def bundle() -> dict:
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(503, f"model not found at {MODEL_PATH}; run python -m bank_propensity.train")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/score", response_model=list[Score])
def score(customers: list[Customer]) -> list[Score]:
    b = bundle()
    X = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
    probs = b["model"].predict_proba(X)[:, 1]
    return [Score(probability=round(float(p), 4), call=bool(p >= b["threshold"]),
                  threshold=b["threshold"], model_version=b["version"]) for p in probs]
