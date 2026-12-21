"""Plot final Locust histograms alongside the offline reference."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"
offline = json.loads((root.parent / "lab09/results/latency_summary.json").read_text())
rows = [
    line.split()
    for line in (results / "locust_final.txt").read_text().splitlines()[1::2]
]
fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
for label, index, color in [
    ("p50", 1, "#10675c"),
    ("p95", 6, "#3857cc"),
    ("p99", 8, "#b54021"),
]:
    y = [offline[label + "_ms"]] + [float(row[index]) for row in rows]
    ax.plot(
        ["Offline", "1", "10", "50", "100"], y, "o-", lw=2.2, label=label, color=color
    )
    ax.annotate(
        f"{y[-1]:.0f} ms",
        (4, y[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        color=color,
        va="center",
    )
ax.set_yscale("log")
ax.set_xlim(-0.15, 4.6)
ax.set_xlabel("Lab 9 reference and Lab 10 concurrent users")
ax.set_ylabel("Latency (ms, log scale)")
ax.set_title(
    "Fashion-MNIST  /  Latency under load",
    loc="left",
    pad=16,
    weight="bold",
    fontsize=16,
)
ax.grid(axis="y", alpha=0.22)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper left")
fig.savefig(results / "latency.png", dpi=180)
