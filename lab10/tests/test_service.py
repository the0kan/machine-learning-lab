import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from lab10.src.app import ROOT, app, preprocess
from lab10.src.monitor import check


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app.state, "log", tmp_path / "requests.jsonl")
    with TestClient(app) as c:
        yield c


def test_preprocess():
    x = preprocess(np.stack([np.zeros((28, 28)), np.ones((28, 28))]))
    assert x.shape == (2, 1, 28, 28) and x.dtype == torch.float32
    assert x[:, 0, 0, 0].tolist() == pytest.approx([-0.286 / 0.353, 0.714 / 0.353])


def test_service(client, tmp_path):
    model = app.state.model
    assert client.get("/health").json()["status"] == "ok"
    probs = client.post("/predict", json={"image": np.ones((28, 28)).tolist()}).json()[
        "probabilities"
    ]
    assert app.state.model is model and not model.training
    assert len(probs) == 10 and min(probs) >= 0 and sum(probs) == pytest.approx(1)
    logs = list(map(json.loads, app.state.log.read_text().splitlines()))
    assert len(logs) == 2 and logs[1]["prediction"] == int(np.argmax(probs))
    assert logs[1]["confidence"] == max(probs) and len(logs[1]["input_hash"]) == 64
    with pytest.raises(ValueError):
        check(app.state.log, tmp_path / "alerts")


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[0] * 27] * 28,
        [[0] * 28] * 29,
        *([[v] * 28] * 28 for v in [-0.1, 1.1, True, "1", None]),
    ],
)
def test_bad_input(client, bad):
    r = client.post("/predict", json={"image": bad})
    assert r.status_code == 400 and "28" in r.json()["detail"]
    assert json.loads(app.state.log.read_text())["status"] == 400


def test_bad_json(client):
    assert (
        client.post(
            "/predict", content=b"{", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )


def test_drift(tmp_path):
    path = tmp_path / "requests"
    for xs, event in [
        (np.load(ROOT / "fixtures/reference.npy"), "OK"),
        (np.ones(1000), "DRIFT_ALERT"),
    ]:
        path.write_text(
            "".join(json.dumps({"status": 200, "mean_intensity": x}) + "\n" for x in xs)
        )
        assert check(path, tmp_path / "alerts")["event"] == event


@torch.inference_mode()
def test_accuracy(client):
    data = np.load(ROOT / "fixtures/test.npz")
    images = preprocess(data["images"] / 255)
    with torch.inference_mode():
        pred = torch.cat(
            [app.state.model(batch).argmax(1) for batch in images.split(32)]
        )
    assert len(pred) == 1000
    score = float((pred.numpy() == data["labels"]).mean())
    print(f"Accuracy {score:.2%} on {len(pred)} fixed test images")
    assert score >= 0.9229 - 0.02

def test_deliberate_regression(client):
    """Deliberately incompatible contract for Lab 10 failure evidence."""
    assert client.get("/health").status_code == 503
