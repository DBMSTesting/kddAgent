"""Run only hard / extreme difficulty tasks against a Tier 1 config.

Usage:
    DASHSCOPE_API_KEY=... PYTHONPATH=src python scripts/run_hard_only.py \
        --config configs/tier5_hard.local.yaml
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data_agent_baseline.config import load_app_config
from data_agent_baseline.run.runner import create_run_output_dir, run_single_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT_DEFAULT = Path("/mnt/data1/home/tiancl/比赛/kddcup2026-data-agents-starter-kit-master/data/public/input")


def collect_hard_tasks(input_root: Path) -> list[str]:
    selected: list[str] = []
    for task_dir in sorted(input_root.iterdir()):
        task_json = task_dir / "task.json"
        if not task_json.exists():
            continue
        try:
            payload = json.loads(task_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("difficulty") in ("hard", "extreme"):
            selected.append(task_dir.name)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT_DEFAULT)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    config = load_app_config(args.config.resolve())
    _, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    task_ids = collect_hard_tasks(args.input_root)
    print(f"Running {len(task_ids)} hard/extreme tasks: {task_ids}")
    print(f"Output dir: {run_output_dir}")

    if args.max_workers <= 1:
        for tid in task_ids:
            print(f"  [start] {tid}", flush=True)
            artifact = run_single_task(task_id=tid, config=config, run_output_dir=run_output_dir)
            mark = "ok " if artifact.succeeded else "fail"
            print(f"  [{mark}] {tid}  {artifact.failure_reason or ''}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(run_single_task, task_id=tid, config=config, run_output_dir=run_output_dir): tid
                for tid in task_ids
            }
            for fut in as_completed(futures):
                tid = futures[fut]
                try:
                    artifact = fut.result()
                    mark = "ok " if artifact.succeeded else "fail"
                    print(f"  [{mark}] {tid}  {artifact.failure_reason or ''}", flush=True)
                except Exception as exc:
                    print(f"  [ERR] {tid}  {exc}", flush=True)

    print(f"\nDone. Output: {run_output_dir}")


if __name__ == "__main__":
    main()
