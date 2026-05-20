from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

from data_agent_baseline.scoring import DEFAULT_REDUNDANCY_PENALTY, score_run, write_score_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "artifacts" / "runs"
DEFAULT_GOLD_ROOT = PROJECT_ROOT / "data" / "public" / "output"


def _resolve_run_dir(run_arg: str) -> Path:
    candidate = Path(run_arg)
    if candidate.is_absolute():
        return candidate
    direct = (PROJECT_ROOT / candidate).resolve()
    if direct.exists():
        return direct
    nested = (DEFAULT_RUNS_ROOT / run_arg).resolve()
    return nested


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score a run directory against gold answers using column-signature matching. Column "
            "names are ignored, row order is ignored by sorting each column, duplicate columns "
            "are counted, and extra prediction columns receive a light penalty."
        )
    )
    parser.add_argument(
        "run",
        help="Run directory path or run_id under artifacts/runs, for example 20260424T030533Z.",
    )
    parser.add_argument(
        "--gold-root",
        type=Path,
        default=DEFAULT_GOLD_ROOT,
        help=f"Gold output root. Default: {DEFAULT_GOLD_ROOT}",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save a detailed JSON score report.",
    )
    parser.add_argument(
        "--penalty",
        type=Decimal,
        default=DEFAULT_REDUNDANCY_PENALTY,
        help=f"Redundancy penalty lambda. Default: {DEFAULT_REDUNDANCY_PENALTY}",
    )
    args = parser.parse_args()

    run_dir = _resolve_run_dir(args.run)
    gold_root = args.gold_root.resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run directory not found: {run_dir}")
    if not gold_root.exists():
        raise SystemExit(f"Gold root not found: {gold_root}")

    summary = score_run(run_dir, gold_root, redundancy_penalty=args.penalty)

    print(f"run_dir: {run_dir}")
    print(f"gold_root: {gold_root}")
    print(f"tasks: {summary.task_count}")
    print(f"fully_matched_tasks: {summary.fully_matched_task_count}")
    print(f"average_score: {summary.average_score:.4f}")
    print("")
    for task in summary.tasks:
        status = "PASS" if task.matched else "FAIL"
        print(
            f"{task.task_id}: {status} "
            f"(score={task.score:.4f}, recall={task.recall:.4f}, extra={task.extra_columns}, {task.reason})"
        )

    if args.save_json is not None:
        output_path = args.save_json.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_score_summary(output_path, summary)
        print("")
        print(f"saved_json: {output_path}")


if __name__ == "__main__":
    main()
