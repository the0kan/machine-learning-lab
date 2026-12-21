"""Run after the load test with an otherwise idle API."""

import numpy as np
import requests

from lab10.src.monitor import ROOT, check

images = np.load(ROOT / "fixtures/test.npz")["images"] / 255
for offset in (0, 0.25):
    with requests.Session() as session:
        for image in images:
            session.post(
                "http://127.0.0.1:8810/predict",
                json={"image": np.clip(image + offset, 0, 1).tolist()},
                timeout=10,
            ).raise_for_status()
    result = check(ROOT / "logs/requests.jsonl", ROOT / "logs/drift.jsonl")
    print(offset, result)
    assert result["event"] == ("DRIFT_ALERT" if offset else "OK")
