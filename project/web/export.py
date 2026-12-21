"""Export a waveform-to-logits browser graph using real DFT filters."""

import json
from pathlib import Path

import torch

from project.demo.app import catalog
from project.src.config import load_config
from project.src.features import LogMelExtractor
from project.src.models import CompactSoundCNN
from project.src.yamnet import TRANSIENT_BOOST, load_yamnet_runtime

out = Path("project/web")
cfg = load_config(Path("project/config.yaml"))
model = CompactSoundCNN(classes=len(cfg.classes))
model.load_state_dict(
    torch.load(
        "project/artifacts/hearsafe_final_fp32_state.pt",
        map_location="cpu",
        weights_only=True,
    )
)
model.eval()
extractor = LogMelExtractor(cfg.audio)


class WebModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = model
        n = cfg.audio.n_fft
        fft = torch.fft.rfft(torch.eye(n)).T
        self.register_buffer(
            "kernel", torch.cat([fft.real, fft.imag])[:, None, :] * extractor.window
        )
        self.register_buffer("filters", extractor.filters)

    def forward(self, x):
        padded = torch.nn.functional.pad(x, (512, 512), mode="reflect")
        real, imag = torch.nn.functional.conv1d(padded, self.kernel, stride=512).chunk(
            2, dim=1
        )
        m = torch.log((self.filters @ (real.square() + imag.square())).clamp_min(1e-6))
        centered = m - m.mean()
        features = centered / torch.sqrt(
            centered.square().sum() / (64 * 216 - 1)
        ).clamp_min(1e-6)
        z = self.cnn.features[:-1](features.unsqueeze(1))
        pooled = torch.cat(
            [
                torch.nn.functional.avg_pool2d(z[:, :, :, start : start + 14], (4, 14))
                for start in [0, 13, 27, 40]
            ],
            dim=3,
        )
        return self.cnn.classifier(pooled).softmax(1), features


net = WebModel().eval()
example = torch.randn(1, 1, 110250)
with torch.no_grad():
    ref = extractor(example[0])
    x, y = net(example)
    torch.testing.assert_close(y, ref[0], atol=0.0002, rtol=0.001)
    torch.testing.assert_close(x, model(ref).softmax(1), atol=0.0001, rtol=0.001)
    torch.onnx.export(
        net,
        example,
        out / "compact.onnx",
        opset_version=17,
        input_names=["audio"],
        output_names=["scores", "features"],
    )
info = {
    "classes": cfg.classes,
    "threshold": json.loads(Path("project/results/ood_summary.json").read_text())[
        "threshold"
    ],
    "boost": TRANSIENT_BOOST,
    "indices": load_yamnet_runtime().indices,
    "catalog": catalog(),
}
(out / "config.json").write_text(json.dumps(info, indent=2) + "\n")
