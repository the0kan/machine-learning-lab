"""Validate the local ESC-50 checkout and persist subset evidence."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records


def prepare(config_path: Path = Path("project/config.yaml")) -> None:
    config = load_config(config_path)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit = audit_subset(records, config.classes)
    missing = [
        record.filename
        for record in records
        if not (config.paths.audio_dir / record.filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} selected WAV files")

    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    audit_path = config.paths.results_dir / "dataset_audit.json"
    audit_path.write_text(
        json.dumps(asdict(audit), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metadata_path = config.paths.results_dir / "selected_metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["filename", "fold", "category", "target"]
        )
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
    print(
        f"[data] verified {audit.total_clips} clips across "
        f"{len(config.classes)} classes and five folds"
    )


if __name__ == "__main__":
    prepare()
