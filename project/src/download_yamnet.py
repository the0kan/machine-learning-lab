"""Download the optional local YAMNet ONNX assets with checksum verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import requests  # type: ignore[import-untyped]

ASSETS = {
    "yamnet.onnx": (
        "https://huggingface.co/rostrumstudios/yamnet/resolve/main/yamnet.onnx",
        "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
    ),
    "yamnet_class_map.csv": (
        "https://huggingface.co/rostrumstudios/yamnet/resolve/main/yamnet_class_map.csv",
        "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
    ),
}


def run(output_dir: Path = Path("project/artifacts/yamnet")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, (url, expected_hash) in ASSETS.items():
        target = output_dir / filename
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash
        ):
            print(f"[yamnet] verified {target}")
            continue
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        content = response.content
        actual_hash = hashlib.sha256(content).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f"checksum mismatch for {filename}")
        target.write_bytes(content)
        print(f"[yamnet] downloaded {target}")


if __name__ == "__main__":
    run()
