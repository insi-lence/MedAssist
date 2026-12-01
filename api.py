import json
import time
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

import storage
from inference import explain
from settings import ROOT


@asynccontextmanager
async def lifespan(app):
    app.state.artifact = joblib.load(ROOT / "model" / "forest.joblib")
    storage.initialize()
    yield


app = FastAPI(title="MedAssist", version="1.0", lifespan=lifespan)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(ge=35, le=42, strict=True, allow_inf_nan=False)
    symptoms: list[StrictBool] = Field(min_length=5, max_length=5)


@app.get("/health")
def health():
    return {"service": "MedAssist", "status": "ok"}


@app.get("/evaluation")
def evaluation():
    return json.loads((ROOT / "model" / "evaluation.json").read_text(encoding="utf8"))


@app.post("/predict")
def predict(case: Case):
    start = time.perf_counter()
    ranked = explain(app.state.artifact, [case.temperature, *case.symptoms])
    storage.record((time.perf_counter() - start) * 1000)
    return {"results": ranked}


@app.get("/stats")
def stats():
    return storage.read()


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    summary = storage.read()
    return (f"# TYPE medassist_predictions_total counter\nmedassist_predictions_total {summary['requests']}\n"
            f"# TYPE medassist_inference_seconds_total counter\nmedassist_inference_seconds_total {summary['total_ms']/1000}\n")
