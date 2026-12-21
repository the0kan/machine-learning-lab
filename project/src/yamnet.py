"""Optional AudioSet-pretrained YAMNet support for robust demo inference."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from scipy.signal import resample_poly  # type: ignore[import-untyped]

YAMNET_CLASS_NAMES: dict[str, tuple[str, ...]] = {
    "airplane": ("Aircraft", "Fixed-wing aircraft, airplane"),
    "breathing": ("Breathing",),
    "brushing_teeth": ("Toothbrush", "Electric toothbrush"),
    "car_horn": ("Vehicle horn, car horn, honking",),
    "cat": ("Cat", "Meow"),
    "chainsaw": ("Chainsaw",),
    "chirping_birds": ("Bird vocalization, bird call, bird song", "Chirp, tweet"),
    "church_bells": ("Church bell",),
    "clapping": ("Clapping",),
    "clock_alarm": ("Alarm clock",),
    "clock_tick": ("Tick", "Tick-tock"),
    "coughing": ("Cough", "Throat clearing"),
    "cow": ("Cattle, bovinae", "Moo"),
    "crackling_fire": ("Crackle", "Fire"),
    "crickets": ("Cricket",),
    "crow": ("Caw",),
    "crying_baby": ("Baby cry, infant cry",),
    "dog": ("Dog", "Bark"),
    "door_wood_creaks": ("Creak",),
    "door_wood_knock": ("Knock",),
    "drinking_sipping": ("Slurp",),
    "engine": ("Engine",),
    "fireworks": ("Fireworks", "Firecracker"),
    "footsteps": ("Walk, footsteps",),
    "frog": ("Frog",),
    "glass_breaking": ("Glass", "Shatter"),
    "hand_saw": ("Sawing",),
    "helicopter": ("Helicopter",),
    "hen": ("Chicken, rooster", "Cluck"),
    "keyboard_typing": ("Typing",),
    "laughing": ("Laughter", "Belly laugh", "Baby laughter"),
    "mouse_click": ("Mouse click",),
    "pig": ("Pig", "Oink"),
    "pouring_water": ("Pour",),
    "rain": ("Rain", "Rain on surface"),
    "rooster": ("Crowing, cock-a-doodle-doo",),
    "sea_waves": ("Waves, surf",),
    "sheep": ("Sheep", "Bleat"),
    "siren": ("Siren", "Police car (siren)", "Ambulance (siren)"),
    "sneezing": ("Sneeze",),
    "snoring": ("Snoring",),
    "speech": ("Speech", "Conversation", "Narration, monologue"),
    "thunderstorm": ("Thunderstorm", "Thunder"),
    "toilet_flush": ("Toilet flush",),
    "train": ("Train", "Railroad car, train wagon"),
    "vacuum_cleaner": ("Vacuum cleaner",),
    "water_drops": ("Drip", "Raindrop"),
    "wind": ("Wind", "Wind noise (microphone)"),
}

TRANSIENT_BOOST = {
    "coughing": 0.15,
    "sneezing": 0.15,
    "laughing": 0.08,
    "glass_breaking": 0.08,
}


@dataclass(frozen=True)
class YamnetRuntime:
    session: Any
    indices: dict[str, tuple[int, ...]]


@lru_cache(maxsize=1)
def load_yamnet_runtime(
    model_path: Path = Path("project/artifacts/yamnet/yamnet.onnx"),
    labels_path: Path = Path("project/artifacts/yamnet/yamnet_class_map.csv"),
) -> YamnetRuntime | None:
    """Load the optional local model; return None when assets are absent."""
    if not model_path.is_file() or not labels_path.is_file():
        return None
    with labels_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_name = {row["display_name"]: int(row["index"]) for row in rows}
    indices = {
        category: tuple(by_name[name] for name in names if name in by_name)
        for category, names in YAMNET_CLASS_NAMES.items()
    }
    return YamnetRuntime(
        session=ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        ),
        indices={category: values for category, values in indices.items() if values},
    )


def yamnet_scores(
    waveform: torch.Tensor,
    source_sample_rate: int,
    runtime: YamnetRuntime | None = None,
    overlaps: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Return maximum frame-level AudioSet evidence for mapped project classes."""
    runtime = runtime if runtime is not None else load_yamnet_runtime()
    if runtime is None:
        return {}
    audio = waveform.detach().cpu().numpy().astype(np.float32)
    if source_sample_rate != 16_000:
        audio = resample_poly(audio, 16_000, source_sample_rate).astype(np.float32)
    if audio.size < 16_000:
        audio = np.pad(audio, (0, 16_000 - audio.size))
    frame_scores = np.asarray(
        runtime.session.run(None, {"waveform": audio})[0], dtype=np.float32
    )
    if overlaps is not None:
        for i, frame in enumerate(frame_scores):
            labels = [
                key
                for key, ids in runtime.indices.items()
                if max(frame[j] for j in ids) >= 0.4
            ]
            if len(labels) >= 2:
                overlaps.append({"start": round(i * 0.48, 2), "labels": labels})
    maximum = frame_scores.max(axis=0)
    output: dict[str, float] = {}
    for category, indices in runtime.indices.items():
        score = max(float(maximum[index]) for index in indices)
        score = min(1.0, score + TRANSIENT_BOOST.get(category, 0.0))
        output[category] = score
    return output


def merge_scores(
    compact_probabilities: torch.Tensor,
    classes: tuple[str, ...],
    auxiliary_scores: dict[str, float],
) -> tuple[torch.Tensor, str]:
    """Take the strongest evidence per class while preserving a clear model source."""
    merged = compact_probabilities.clone()
    changed = False
    for index, category in enumerate(classes):
        auxiliary = auxiliary_scores.get(category)
        if auxiliary is not None and auxiliary > float(merged[index]):
            merged[index] = auxiliary
            changed = True
    return merged, "compact_cnn+yamnet" if changed else "compact_cnn"
