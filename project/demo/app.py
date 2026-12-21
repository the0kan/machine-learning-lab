"""FastAPI application for the local HearSafe WAV demonstration."""

from __future__ import annotations

import csv
import json
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from project.src.predict import predict_wav

DEMO_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="HearSafe demo",
    description="Local environmental-sound classification demonstration.",
)
app.mount("/static", StaticFiles(directory=DEMO_DIR / "static"), name="static")

SAMPLES = {
    "dog": "1-100032-A-0.wav",
    "rain": "1-17367-A-10.wav",
    "bells": "1-13571-A-46.wav",
    "cough": "1-19111-A-24.wav",
}


@app.get("/api/sample/{name}")
def sample(name: str) -> FileResponse:
    path = DEMO_DIR.parents[1] / "data" / "esc50" / "audio" / SAMPLES.get(name, "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Sample unavailable")
    return FileResponse(path, media_type="audio/wav")


RESULTS = DEMO_DIR.parent / "results"


@lru_cache(maxsize=1)
def library() -> dict[str, Path]:
    files: dict[str, Path] = {}
    root = DEMO_DIR.parents[1] / "data"
    with (RESULTS / "selected_metadata.csv").open() as handle:
        for row in csv.DictReader(handle):
            name = row["category"]
            if name not in files:
                path = (root / row["filename"]).resolve()
                if (
                    path.is_relative_to(root.resolve())
                    and path.suffix == ".wav"
                    and path.is_file()
                ):
                    files[name] = path
    return files


@app.get("/api/catalog")
def catalog() -> dict[str, Any]:
    hybrid = json.loads((RESULTS / "hybrid_summary.json").read_text())
    with (RESULTS / "cnn_per_class_recall.csv").open() as handle:
        return {
            r["category"]: [
                float(r["recall"]),
                hybrid["per_class_recall"][r["category"]],
                r["category"] in library(),
            ]
            for r in csv.DictReader(handle)
        }


@app.get("/api/clip/{name}")
def clip(name: str) -> FileResponse:
    if name not in library():
        raise HTTPException(404, "Sample unavailable")
    return FileResponse(library()[name], media_type="audio/wav")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(DEMO_DIR / "static" / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/api/predict")
async def predict(
    file: Annotated[UploadFile, File()], hybrid: bool = True
) -> dict[str, Any]:
    filename = file.filename or "recording.wav"
    if Path(filename).suffix.lower() != ".wav":
        raise HTTPException(status_code=415, detail="Choose a WAV audio file.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The WAV file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The WAV file exceeds 20 MB.")
    try:
        with tempfile.TemporaryDirectory(prefix="hearsafe_demo_") as directory:
            path = Path(directory) / "recording.wav"
            path.write_bytes(content)
            return predict_wav(path) if hybrid else predict_wav(path, hybrid=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="The file could not be decoded as supported WAV audio.",
        ) from error
