"""One CPU model per service process. Inputs are grayscale intensities in [0,1]."""

import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from lab07.src.models import TeacherCNN

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "lab08/artifacts/baseline.pt"
Row = Annotated[
    list[Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]],
    Field(min_length=28, max_length=28),
]


class Image(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: list[Row] = Field(min_length=28, max_length=28)


class Result(BaseModel):
    probabilities: list[float] = Field(min_length=10, max_length=10)


def preprocess(images):
    return (
        torch.as_tensor(images, dtype=torch.float32).reshape(-1, 1, 28, 28) - 0.286
    ) / 0.353


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    model = TeacherCNN()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    app.state.model = model.eval()
    app.state.log.parent.mkdir(exist_ok=True, parents=True)
    yield


app = FastAPI(title="Fashion-MNIST • Lab 10", version="1.0", lifespan=lifespan)
app.state.log = ROOT / "logs/requests.jsonl"


@app.middleware("http")
async def audit(request: Request, call_next):
    start = time.perf_counter()
    record = {
        "time": datetime.now(UTC).isoformat(),
        "path": request.url.path,
        "method": request.method,
        "input_hash": hashlib.sha256(await request.body()).hexdigest(),
        "prediction": None,
        "confidence": None,
        "status": 500,
    }
    request.state.record = record
    try:
        response = await call_next(request)
        record["status"] = response.status_code
        return response
    finally:
        record["latency_ms"] = round((time.perf_counter() - start) * 1000, 4)
        with request.app.state.log.open("a") as f:
            f.write(json.dumps(record) + "\n")


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    error = exc.errors()[0]
    return JSONResponse(
        status_code=400,
        content={
            "detail": "Expected image with 28 rows of 28 finite numbers in [0,1]",
            "location": list(error["loc"]),
            "reason": error["msg"],
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": "TeacherCNN FP32"}


@app.post("/predict")
@torch.inference_mode()
def predict(payload: Image, request: Request) -> Result:
    image = np.asarray(payload.image, dtype=np.float32)
    probabilities = request.app.state.model(preprocess(image)).softmax(1)[0]
    request.state.record.update(
        prediction=int(probabilities.argmax()),
        confidence=float(probabilities.max()),
        mean_intensity=float(image.mean()),
    )
    return Result(probabilities=probabilities.tolist())
