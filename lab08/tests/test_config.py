from pathlib import Path

from lab08.src.config import load_config


def test_config_matches_manual_and_apple_backend() -> None:
    config = load_config(Path("lab08/config.yaml"))

    assert config.seed == 42
    assert config.backend == "qnnpack"
    assert config.calibration_images == 500
    assert config.manual_bits == (8, 4, 2)
    assert config.onnx_tolerance == 1e-4
    assert config.warmup_runs == 20
    assert config.timed_runs == 200
