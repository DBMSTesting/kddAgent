from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from data_agent_baseline.config import AppConfig, load_app_config
from data_agent_baseline.run.runner import create_run_output_dir, run_single_task
from data_agent_baseline.scoring import DEFAULT_REDUNDANCY_PENALTY, score_task


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "react_baseline.example.yaml"
DEFAULT_GOLD_ROOT = PROJECT_ROOT / "data" / "public" / "output"


def _default_run_id(task_id: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"repeat_{task_id}_{timestamp}"


def _with_run_id(config: AppConfig, run_id: str) -> AppConfig:
    return replace(config, run=replace(config.run, run_id=run_id, max_workers=1))


def _score_one(*, task_id: str, run_output_dir: Path, gold_root: Path):
    return score_task(
        task_id=task_id,
        prediction_path=run_output_dir / task_id / "prediction.csv",
        gold_path=gold_root / task_id / "gold.csv",
        redundancy_penalty=DEFAULT_REDUNDANCY_PENALTY,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one task repeatedly and score each attempt.")
    parser.add_argument("task_id", help="Task id to run, for example task_67.")
    parser.add_argument("--times", type=int, default=10, help="Number of attempts. Default: 10.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"Config YAML. Default: {DEFAULT_CONFIG}")
    parser.add_argument("--gold-root", type=Path, default=DEFAULT_GOLD_ROOT, help=f"Gold root. Default: {DEFAULT_GOLD_ROOT}")
    parser.add_argument("--run-id", default=None, help="Base run id. Default: repeat_<task_id>_<UTC timestamp>.")
    args = parser.parse_args()

    if args.times < 1:
        raise SystemExit("--times must be >= 1")

    task_id = args.task_id
    base_config = load_app_config(args.config.resolve())
    run_id = args.run_id or _default_run_id(task_id)
    config = _with_run_id(base_config, run_id)
    gold_root = args.gold_root.resolve()
    effective_run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    summary: list[dict[str, object]] = []
    print(f"task_id: {task_id}")
    print(f"times: {args.times}")
    print(f"run_id: {effective_run_id}")
    print(f"run_output: {run_output_dir}")

    for attempt in range(1, args.times + 1):
        attempt_dir = run_output_dir / f"attempt_{attempt:02d}"
        try:
            artifact = run_single_task(task_id=task_id, config=config, run_output_dir=attempt_dir)
            run_status = "ok" if artifact.succeeded else "fail"
        except Exception as exc:
            item = {
                "attempt": attempt,
                "run_status": "error",
                "score": 0.0,
                "matched": False,
                "reason": f"RUN_ERROR {exc}",
                "output_dir": str(attempt_dir / task_id),
            }
            summary.append(item)
            print(f"[{attempt}/{args.times}] run=error score=0.0000 reason={item['reason']}", flush=True)
            continue

        try:
            task_score = _score_one(task_id=task_id, run_output_dir=attempt_dir, gold_root=gold_root)
            item = {
                "attempt": attempt,
                "run_status": run_status,
                "succeeded": artifact.succeeded,
                "matched": task_score.matched,
                "score": task_score.score,
                "recall": task_score.recall,
                "extra_columns": task_score.extra_columns,
                "reason": task_score.reason,
                "output_dir": str(artifact.task_output_dir),
            }
            print(
                f"[{attempt}/{args.times}] run={run_status} "
                f"score={task_score.score:.4f} "
                f"matched={task_score.matched} "
                f"reason={task_score.reason}",
                flush=True,
            )
        except Exception as exc:
            item = {
                "attempt": attempt,
                "run_status": run_status,
                "succeeded": artifact.succeeded,
                "matched": False,
                "score": 0.0,
                "reason": f"SCORE_ERROR {exc}",
                "output_dir": str(artifact.task_output_dir),
            }
            print(f"[{attempt}/{args.times}] run={run_status} score_error={exc}", flush=True)
        summary.append(item)

    matched_count = sum(1 for item in summary if item.get("matched"))
    average_score = sum(float(item.get("score", 0.0)) for item in summary) / len(summary)
    payload = {
        "task_id": task_id,
        "times": args.times,
        "matched_count": matched_count,
        "average_score": average_score,
        "attempts": summary,
    }
    summary_path = run_output_dir / "repeat_score.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("")
    print(f"matched_count: {matched_count}/{len(summary)}")
    print(f"average_score: {average_score:.4f}")
    print(f"summary_json: {summary_path}")
    for item in summary:
        print(
            f"attempt_{int(item['attempt']):02d}: "
            f"run={item.get('run_status')} "
            f"matched={item.get('matched')} "
            f"score={float(item.get('score', 0.0)):.4f} "
            f"reason={item.get('reason')}"
        )


if __name__ == "__main__":
    main()
