from pathlib import Path

import pytest

from project.src.config import load_config


def test_project_config_preserves_fixed_scope() -> None:
    config = load_config(Path("project/config.yaml"))

    assert len(config.classes) == 50
    assert "coughing" in config.classes
    assert "speech" in config.classes
    assert config.training.folds == (1, 2, 3, 4, 5)
    assert config.audio.sample_rate == 22050
    assert config.audio.f_max == pytest.approx(config.audio.sample_rate / 2)
    assert config.model.channels == (16, 32, 64)
