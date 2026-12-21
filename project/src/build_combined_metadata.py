"""Build balanced metadata for 49 ESC-50 classes plus general speech."""

from __future__ import annotations

import csv
import zlib
from pathlib import Path

from project.src.config import load_config

ESC50_METADATA = Path("data/esc50/meta/esc50.csv")
SPEECH_ROOT = Path("data/mini_speech_commands/mini_speech_commands")
SPEECH_WORDS = ("down", "go", "left", "no", "right", "stop", "up", "yes")


def run() -> Path:
    """Write deterministic metadata with speaker-disjoint speech folds."""
    config = load_config()
    esc_classes = set(config.classes) - {"speech"}
    rows: list[dict[str, str | int]] = []

    with ESC50_METADATA.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["category"] in esc_classes:
                rows.append(
                    {
                        "filename": f"esc50/audio/{row['filename']}",
                        "fold": int(row["fold"]),
                        "category": row["category"],
                    }
                )

    for word in SPEECH_WORDS:
        candidates = sorted((SPEECH_ROOT / word).glob("*.wav"))
        by_fold: dict[int, list[Path]] = {fold: [] for fold in range(1, 6)}
        for path in candidates:
            speaker = path.stem.split("_nohash_")[0]
            fold = zlib.crc32(speaker.encode("utf-8")) % 5 + 1
            by_fold[fold].append(path)
        for fold, paths in by_fold.items():
            if len(paths) < 10:
                raise ValueError(
                    f"not enough speaker-grouped {word} files in fold {fold}"
                )
            for path in paths[:10]:
                rows.append(
                    {
                        "filename": path.relative_to(Path("data")).as_posix(),
                        "fold": fold,
                        "category": "speech",
                    }
                )

    output = config.paths.metadata_csv
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(
        key=lambda row: (int(row["fold"]), str(row["category"]), str(row["filename"]))
    )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "fold", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[metadata] wrote {len(rows)} balanced records to {output}")
    return output


if __name__ == "__main__":
    run()
