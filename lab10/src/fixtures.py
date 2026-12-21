"""Rebuild fixed Fashion-MNIST fixtures from the original IDX files."""

from pathlib import Path

import numpy as np

raw = Path("data/FashionMNIST/raw")
out = Path("lab10/fixtures")


def images(split):
    return np.fromfile(
        raw / f"{split}-images-idx3-ubyte", np.uint8, offset=16, count=784000
    ).reshape(1000, 28, 28)


np.savez_compressed(
    out / "test.npz",
    images=images("t10k"),
    labels=np.fromfile(raw / "t10k-labels-idx1-ubyte", np.uint8, offset=8, count=1000),
)
np.save(out / "reference.npy", images("train").mean((1, 2)) / 255)
