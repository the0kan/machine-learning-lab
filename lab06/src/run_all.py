"""One-command, resumable Lab 6 evidence workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lab06.src.config import load_config
from lab06.src.data import DatasetSources, create_dataloaders
from lab06.src.plots import generate_all_plots
from lab06.src.profiling import profile_one_epoch
from lab06.src.studies import (
    run_accumulation_study,
    run_batch_size_study,
    run_optimizer_scheduler_study,
    run_resume_study,
    run_worker_study,
)
from lab06.src.training import run_training

STAGES = (
    "baseline",
    "profiler",
    "worker_study",
    "batch_study",
    "optimizer_scheduler_study",
    "accumulation_study",
    "resume_study",
    "plots",
)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def run_all(
    config_path: Path,
    *,
    datasets: DatasetSources | None = None,
) -> dict[str, object]:
    """Run or resume all required Lab 6 experiments and plots."""
    config = load_config(config_path)
    results = config.paths.results_dir
    results.mkdir(parents=True, exist_ok=True)
    state_path = results / "workflow_state.json"
    state: dict[str, Any] = (
        _load_json(state_path)
        if state_path.is_file()
        else {"status": "running", "stages": {}}
    )
    state["status"] = "running"
    state.pop("error", None)
    _save_json(state_path, state)

    def completed(stage: str, required: tuple[Path, ...]) -> bool:
        return state["stages"].get(stage) == "complete" and all(
            path.is_file() for path in required
        )

    def mark(stage: str) -> None:
        state["stages"][stage] = "complete"
        _save_json(state_path, state)

    try:
        baseline_summary = config.paths.checkpoint_dir / "baseline" / "summary.json"
        if not completed("baseline", (baseline_summary,)):
            run_training(
                config,
                loaders=create_dataloaders(config, datasets=datasets),
                run_name="baseline",
            )
            mark("baseline")

        profiler_json = results / "profiler_breakdown.json"
        if not completed("profiler", (profiler_json,)):
            profile_one_epoch(
                config,
                results,
                loaders=create_dataloaders(config, datasets=datasets),
            )
            mark("profiler")

        worker_json = results / "worker_study.json"
        if not completed("worker_study", (worker_json,)):
            run_worker_study(config, results, datasets=datasets)
            mark("worker_study")

        batch_json = results / "batch_size_study.json"
        if not completed("batch_study", (batch_json,)):
            run_batch_size_study(config, results, datasets=datasets)
            mark("batch_study")

        optimizer_json = results / "optimizer_scheduler_study.json"
        if not completed("optimizer_scheduler_study", (optimizer_json,)):
            run_optimizer_scheduler_study(config, results, datasets=datasets)
            mark("optimizer_scheduler_study")

        accumulation_json = results / "accumulation_summary.json"
        if not completed("accumulation_study", (accumulation_json,)):
            run_accumulation_study(config, results, datasets=datasets)
            mark("accumulation_study")

        resume_json = results / "resume_summary.json"
        if not completed("resume_study", (resume_json,)):
            run_resume_study(config, results, datasets=datasets)
            mark("resume_study")

        plot_paths = tuple(
            results / name
            for name in (
                "profiler_breakdown.png",
                "worker_throughput.png",
                "batch_tradeoffs.png",
                "optimizer_scheduler.png",
                "accumulation_comparison.png",
                "resume_comparison.png",
            )
        )
        if not completed("plots", plot_paths):
            generate_all_plots(results)
            mark("plots")

        baseline = _load_json(baseline_summary)
        worker = _load_json(worker_json)
        batch = _load_json(batch_json)
        optimizer = _load_json(optimizer_json)
        accumulation = _load_json(accumulation_json)
        resume = _load_json(resume_json)
        profiler = _load_json(profiler_json)
        summary: dict[str, object] = {
            "status": "complete",
            "stages": list(STAGES),
            "baseline_test_accuracy": baseline["test_accuracy"],
            "profiler_shares_percent": profiler["shares_percent"],
            "worker_bottleneck": worker["bottleneck_num_workers"],
            "batch_configurations": len(batch["rows"]),
            "optimizer_scheduler_rows": len(optimizer["rows"]),
            "effective_accumulation_batch_size": accumulation["effective_batch_size"],
            "resume_start_epoch": resume["resume_start_epoch"],
            "resume_final_epoch": resume["final_epoch"],
        }
        _save_json(results / "run_summary.json", summary)
        state["status"] = "complete"
        _save_json(state_path, state)
        return summary
    except Exception as error:
        state["status"] = "partial"
        state["error"] = f"{type(error).__name__}: {error}"
        _save_json(state_path, state)
        raise


def main() -> None:
    """Run the full graded workflow from the repository root."""
    config_path = REPOSITORY_ROOT / "lab06" / "config.yaml"
    print(json.dumps(run_all(config_path), indent=2))


if __name__ == "__main__":
    main()
