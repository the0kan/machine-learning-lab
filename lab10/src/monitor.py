"""Evaluate the latest successful predictions against training brightness."""

import json
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]


def check(log, output, n=1000):
    with log.open() as f:
        recent = deque(
            (
                r["mean_intensity"]
                for r in map(json.loads, f)
                if r["status"] == 200 and "mean_intensity" in r
            ),
            maxlen=n,
        )
    if len(recent) < n:
        raise ValueError(f"Need {n} successful predictions")
    stat, p = ks_2samp(np.load(ROOT / "fixtures/reference.npy"), list(recent))
    result = {
        "time": datetime.now(UTC).isoformat(),
        "event": "DRIFT_ALERT" if p < 0.01 else "OK",
        "n": n,
        "ks": float(stat),
        "p": float(p),
    }
    with output.open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result


if __name__ == "__main__":
    print(check(ROOT / "logs/requests.jsonl", ROOT / "logs/drift.jsonl"))
