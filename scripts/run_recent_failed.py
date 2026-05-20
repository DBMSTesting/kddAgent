from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_agent_baseline.config import AppConfig, load_app_config
from data_agent_baseline.run.runner import create_run_output_dir, run_single_task
from data_agent_baseline.scoring import DEFAULT_REDUNDANCY_PENALTY, score_run, write_score_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "react_baseline.example.yaml"
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "artifacts" / "runs"
DEFAULT_GOLD_ROOT = PROJECT_ROOT / "data" / "public" / "output"
SNAPSHOT_SOURCE_RUNS = ["31", "30", "29", "28", "27"]
SNAPSHOT_FAILED_TASK_IDS = [
    "task_11",
    "task_19",
    "task_24",
    "task_25",
    "task_38",
    "task_67",
    "task_74",
    "task_80",
    "task_86",
    "task_89",
    "task_163",
    "task_169",
    "task_173",
    "task_180",
    "task_196",
    "task_199",
    "task_200",
    "task_218",
    "task_243",
    "task_249",
    "task_257",
    "task_259",
    "task_283",
    "task_287",
    "task_292",
    "task_303",
    "task_330",
    "task_344",
    "task_349",
    "task_352",
    "task_355",
    "task_379",
    "task_396",
    "task_408",
    "task_418",
]


def _task_number(task_id: str) -> int:
    if not task_id.startswith("task_"):
        raise ValueError(f"Invalid task id: {task_id}")
    return int(task_id.removeprefix("task_"))


def _recent_scored_run_dirs(runs_root: Path, *, count: int) -> list[Path]:
    run_dirs = [
        path
        for path in runs_root.iterdir()
        if path.is_dir() and (path / "score.json").is_file()
    ]
    run_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return run_dirs[:count]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_failed_task_ids(
    runs_root: Path,
    *,
    recent_count: int,
    full_score: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    selected_runs = _recent_scored_run_dirs(runs_root, count=recent_count)
    failed_task_ids: set[str] = set()
    source_runs: list[dict[str, Any]] = []

    for run_dir in selected_runs:
        score_payload = _load_json(run_dir / "score.json")
        failed_in_run: list[str] = []
        for task in score_payload.get("tasks", []):
            task_id = task.get("task_id")
            score = task.get("score")
            if not isinstance(task_id, str):
                continue
            try:
                numeric_score = float(score)
            except (TypeError, ValueError):
                numeric_score = 0.0
            if numeric_score < full_score:
                failed_task_ids.add(task_id)
                failed_in_run.append(task_id)
        source_runs.append(
            {
                "run_id": run_dir.name,
                "score_path": str(run_dir / "score.json"),
                "failed_task_count": len(failed_in_run),
                "failed_task_ids": sorted(failed_in_run, key=_task_number),
            }
        )

    return sorted(failed_task_ids, key=_task_number), source_runs


def _default_retry_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"recent_failed_{timestamp}"


def _with_run_id(config: AppConfig, run_id: str) -> AppConfig:
    return replace(config, run=replace(config.run, run_id=run_id))


def _write_selected_tasks(
    run_output_dir: Path,
    *,
    task_ids: list[str],
    source_runs: list[dict[str, Any]],
    recent_count: int,
    full_score: float,
) -> None:
    payload = {
        "recent_count": recent_count,
        "full_score": full_score,
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "source_runs": source_runs,
    }
    (run_output_dir / "selected_tasks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_selected_tasks(
    *,
    config: AppConfig,
    task_ids: list[str],
    run_output_dir: Path,
) -> None:
    max_workers = max(1, config.run.max_workers)
    completed_count = 0
    succeeded_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                run_single_task,
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
            )
            for task_id in task_ids
        ]
        for future in as_completed(futures):
            artifact = future.result()
            completed_count += 1
            if artifact.succeeded:
                succeeded_count += 1
            status = "ok" if artifact.succeeded else "fail"
            print(
                f"[{completed_count}/{len(task_ids)}] {artifact.task_id}: {status} "
                f"(succeeded={succeeded_count})",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run only tasks that did not get a full score in recent scored runs."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Config YAML path. Default: {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help=f"Runs root. Default: {DEFAULT_RUNS_ROOT}",
    )
    parser.add_argument(
        "--gold-root",
        type=Path,
        default=DEFAULT_GOLD_ROOT,
        help=f"Gold output root for scoring. Default: {DEFAULT_GOLD_ROOT}",
    )
    parser.add_argument(
        "--recent-count",
        type=int,
        default=5,
        help="How many recent scored runs to scan. Default: 5.",
    )
    parser.add_argument(
        "--full-score",
        type=float,
        default=1.0,
        help="Tasks with score below this value are selected. Default: 1.0.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Output run id. Default: recent_failed_<UTC timestamp>.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print selected tasks without running them.",
    )
    parser.add_argument(
        "--refresh-from-recent",
        action="store_true",
        help="Recompute selected tasks from recent score.json files instead of using the saved snapshot.",
    )
    args = parser.parse_args()

    if args.recent_count < 1:
        raise SystemExit("--recent-count must be at least 1.")

    config = load_app_config(args.config.resolve())
    if args.refresh_from_recent:
        task_ids, source_runs = collect_failed_task_ids(
            args.runs_root.resolve(),
            recent_count=args.recent_count,
            full_score=args.full_score,
        )
    else:
        task_ids = list(SNAPSHOT_FAILED_TASK_IDS)
        source_runs = [
            {
                "run_id": run_id,
                "score_path": str(args.runs_root.resolve() / run_id / "score.json"),
                "failed_task_count": None,
                "failed_task_ids": None,
            }
            for run_id in SNAPSHOT_SOURCE_RUNS
        ]

    print(f"source_runs: {', '.join(run['run_id'] for run in source_runs)}")
    print(f"selected_tasks: {len(task_ids)}")
    print(" ".join(task_ids))

    if args.dry_run:
        return
    if not task_ids:
        print("No failed tasks selected.")
        return

    run_id = args.run_id or _default_retry_run_id()
    effective_config = _with_run_id(config, run_id)
    effective_run_id, run_output_dir = create_run_output_dir(
        effective_config.run.output_dir,
        run_id=effective_config.run.run_id,
    )
    _write_selected_tasks(
        run_output_dir,
        task_ids=task_ids,
        source_runs=source_runs,
        recent_count=args.recent_count,
        full_score=args.full_score,
    )

    print(f"run_id: {effective_run_id}")
    print(f"run_output: {run_output_dir}")
    run_selected_tasks(
        config=effective_config,
        task_ids=task_ids,
        run_output_dir=run_output_dir,
    )

    score_summary = score_run(
        run_output_dir,
        args.gold_root.resolve(),
        redundancy_penalty=DEFAULT_REDUNDANCY_PENALTY,
    )
    score_path = run_output_dir / "score.json"
    write_score_summary(score_path, score_summary)
    print(f"score_json: {score_path}")
    print(f"tasks: {score_summary.task_count}")
    print(f"fully_matched_tasks: {score_summary.fully_matched_task_count}")
    print(f"average_score: {score_summary.average_score:.4f}")


if __name__ == "__main__":
    main()
