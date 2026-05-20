from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from data_agent_baseline.config import AppConfig, load_app_config
from data_agent_baseline.run.runner import create_run_output_dir, run_single_task
from data_agent_baseline.scoring import (
    DEFAULT_REDUNDANCY_PENALTY,
    score_run,
    score_task,
    write_score_summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "react_baseline.example.yaml"
DEFAULT_GOLD_ROOT = PROJECT_ROOT / "data" / "public" / "output"

ZERO_SCORE_23_TASK_IDS = [
    "task_25",
    "task_38",
    "task_67",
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
    "task_249",
    "task_259",
    "task_283",
    "task_303",
    "task_344",
    "task_352",
    "task_379",
    "task_396",
    "task_408",
    "task_418",
]


def _default_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"zero_score_23_{timestamp}"


def _task_number(task_id: str) -> int:
    return int(task_id.removeprefix("task_"))


def _with_run_settings(config: AppConfig, *, run_id: str, max_workers: int | None) -> AppConfig:
    run_config = replace(config.run, run_id=run_id)
    if max_workers is not None:
        run_config = replace(run_config, max_workers=max_workers)
    return replace(config, run=run_config)


def _write_selected_tasks(run_output_dir: Path, task_ids: list[str]) -> None:
    payload = {
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "source": (
            "Union of tasks with score == 0 from runs "
            "recent_failed_20260509T030606Z, recent_failed_20260509T035428Z, "
            "recent_failed_20260509T074420Z, recent_failed_20260509T080528Z."
        ),
    }
    (run_output_dir / "selected_tasks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _score_completed_task(*, task_id: str, run_output_dir: Path, gold_root: Path) -> str:
    task_score = score_task(
        task_id=task_id,
        prediction_path=run_output_dir / task_id / "prediction.csv",
        gold_path=gold_root / task_id / "gold.csv",
        redundancy_penalty=DEFAULT_REDUNDANCY_PENALTY,
    )
    status = "PASS" if task_score.matched else "FAIL"
    return (
        f"{task_id}: {status} "
        f"score={task_score.score:.4f} "
        f"recall={task_score.recall:.4f} "
        f"extra={task_score.extra_columns} "
        f"reason={task_score.reason}"
    )


def run_tasks(*, config: AppConfig, task_ids: list[str], run_output_dir: Path, gold_root: Path) -> None:
    max_workers = max(1, config.run.max_workers)
    completed_count = 0
    succeeded_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single_task,
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
            ): task_id
            for task_id in task_ids
        }
        for future in as_completed(futures):
            task_id = futures[future]
            completed_count += 1
            try:
                artifact = future.result()
            except Exception as exc:
                print(f"[{completed_count}/{len(task_ids)}] {task_id}: RUN_ERROR {exc}", flush=True)
                continue

            if artifact.succeeded:
                succeeded_count += 1

            run_status = "ok" if artifact.succeeded else "fail"
            print(
                f"[{completed_count}/{len(task_ids)}] {task_id}: run={run_status} "
                f"succeeded={succeeded_count}",
                flush=True,
            )
            try:
                print(
                    "  " + _score_completed_task(
                        task_id=task_id,
                        run_output_dir=run_output_dir,
                        gold_root=gold_root,
                    ),
                    flush=True,
                )
            except Exception as exc:
                print(f"  {task_id}: SCORE_ERROR {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and score the 23 zero-score retry tasks."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Config YAML path. Default: {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--gold-root",
        type=Path,
        default=DEFAULT_GOLD_ROOT,
        help=f"Gold output root. Default: {DEFAULT_GOLD_ROOT}",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Output run id. Default: zero_score_23_<UTC timestamp>.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Override config run.max_workers for this run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected task ids without running.",
    )
    args = parser.parse_args()

    task_ids = sorted(ZERO_SCORE_23_TASK_IDS, key=_task_number)
    print(f"selected_tasks: {len(task_ids)}")
    print(" ".join(task_ids))

    if args.dry_run:
        return

    config = load_app_config(args.config.resolve())
    run_id = args.run_id or _default_run_id()
    config = _with_run_settings(config, run_id=run_id, max_workers=args.max_workers)
    gold_root = args.gold_root.resolve()

    effective_run_id, run_output_dir = create_run_output_dir(
        config.run.output_dir,
        run_id=config.run.run_id,
    )
    _write_selected_tasks(run_output_dir, task_ids)

    print(f"run_id: {effective_run_id}")
    print(f"run_output: {run_output_dir}")
    print(f"max_workers: {config.run.max_workers}")
    run_tasks(config=config, task_ids=task_ids, run_output_dir=run_output_dir, gold_root=gold_root)

    score_summary = score_run(
        run_output_dir,
        gold_root,
        redundancy_penalty=DEFAULT_REDUNDANCY_PENALTY,
    )
    score_path = run_output_dir / "score.json"
    write_score_summary(score_path, score_summary)

    print("")
    print(f"score_json: {score_path}")
    print(f"tasks: {score_summary.task_count}")
    print(f"fully_matched_tasks: {score_summary.fully_matched_task_count}")
    print(f"average_score: {score_summary.average_score:.4f}")
    print("")
    for task_score in score_summary.tasks:
        status = "PASS" if task_score.matched else "FAIL"
        print(
            f"{task_score.task_id}: {status} "
            f"score={task_score.score:.4f} "
            f"recall={task_score.recall:.4f} "
            f"extra={task_score.extra_columns} "
            f"reason={task_score.reason}"
        )


if __name__ == "__main__":
    main()
