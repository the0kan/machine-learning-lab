"""One outstanding HTTP request per simulated user, no think time."""

import json
from itertools import cycle
from pathlib import Path

import numpy as np
from locust import HttpUser, task

images = np.load(Path(__file__).parent / "fixtures/test.npz")["images"]
payloads = cycle([json.dumps({"image": (im / 255).tolist()}) for im in images])


class Shopper(HttpUser):
    @task
    def classify(self):
        with self.client.post(
            "/predict",
            data=next(payloads),
            headers={"Content-Type": "application/json"},
            catch_response=True,
        ) as response:
            if (
                response.status_code == 200
                and len(response.json()["probabilities"]) != 10
            ):
                response.failure("Expected ten probabilities")
