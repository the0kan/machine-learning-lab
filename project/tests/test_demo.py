from pathlib import Path

from fastapi.testclient import TestClient

from project.demo.app import app

client = TestClient(app)


def test_demo_page_and_health_endpoint() -> None:
    page = client.get("/")
    health = client.get("/api/health")

    assert page.status_code == 200
    assert "HearSafe" in page.text
    assert "Record with microphone" in page.text
    assert "Analyze this sound" in page.text
    assert health.json() == {"status": "ready"}


def test_demo_rejects_non_wav_upload() -> None:
    response = client.post(
        "/api/predict", files={"file": ("notes.txt", b"not audio", "text/plain")}
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Choose a WAV audio file."


def test_demo_predicts_valid_wav(monkeypatch: object) -> None:
    def fake_predict(path: Path) -> dict[str, object]:
        assert path.suffix == ".wav"
        return {"label": "dog", "confidence": 0.9}

    monkeypatch.setattr("project.demo.app.predict_wav", fake_predict)  # type: ignore[attr-defined]
    response = client.post(
        "/api/predict", files={"file": ("sample.wav", b"RIFFdata", "audio/wav")}
    )

    assert response.status_code == 200
    assert response.json()["label"] == "dog"
