from __future__ import annotations

import numpy as np
import pytest
import torch

from project.src.yamnet import YamnetRuntime, merge_scores, yamnet_scores


class _FakeSession:
    def run(self, _outputs, inputs):
        assert inputs["waveform"].shape == (16000,)
        return [np.asarray([[0.10, 0.60, 0.05]], dtype=np.float32)]


def test_yamnet_uses_max_frame_score_and_transient_boost() -> None:
    runtime = YamnetRuntime(
        session=_FakeSession(), indices={"speech": (0,), "coughing": (1,)}
    )
    scores = yamnet_scores(torch.zeros(8000), 16_000, runtime)
    assert scores["speech"] == pytest.approx(0.10)
    assert scores["coughing"] == pytest.approx(0.75)


def test_auxiliary_audio_evidence_can_correct_compact_prediction() -> None:
    compact = torch.tensor([0.24, 0.21, 0.18])
    merged, source = merge_scores(
        compact, ("sheep", "coughing", "crow"), {"coughing": 0.72}
    )
    assert int(merged.argmax()) == 1
    assert source == "compact_cnn+yamnet"
