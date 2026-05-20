from __future__ import annotations

import os
import shutil
from pathlib import Path

from data_agent_baseline.config import AgentConfig, AppConfig, DatasetConfig, RunConfig
from data_agent_baseline.run.runner import run_single_task


def _int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    return int(raw_value)


def _float_env(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    return float(raw_value)


def main() -> None:
    input_root = Path(os.environ.get("INPUT_ROOT", "/input"))
    output_root = Path(os.environ.get("OUTPUT_ROOT", "/output"))
    logs_root = Path(os.environ.get("LOGS_ROOT", "/logs"))
    artifact_root = Path(os.environ.get("ARTIFACT_ROOT", "/tmp/data_agent_task_artifacts"))

    output_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)

    config = AppConfig(
        dataset=DatasetConfig(root_path=input_root),
        agent=AgentConfig(
            model=os.environ.get("MODEL_NAME", "qwen3.5-35b-a3b"),
            api_base=os.environ.get("MODEL_API_URL", ""),
            api_key=os.environ.get("MODEL_API_KEY", ""),
            max_steps=_int_env("AGENT_MAX_STEPS", 64),
            enable_context_learning=os.environ.get("ENABLE_CONTEXT_LEARNING", "1").lower()
            not in {"0", "false", "no", "off"},
            context_learning_max_steps=_int_env("CONTEXT_LEARNING_MAX_STEPS", 64),
            temperature=_float_env("MODEL_TEMPERATURE", 0.0),
            request_max_retries=_int_env("REQUEST_MAX_RETRIES", 4),
            request_retry_base_seconds=_float_env("REQUEST_RETRY_BASE_SECONDS", 3.0),
            request_retry_max_seconds=_float_env("REQUEST_RETRY_MAX_SECONDS", 20.0),
        ),
        run=RunConfig(
            output_dir=artifact_root,
            run_id=None,
            max_workers=1,
            task_timeout_seconds=_int_env("TASK_TIMEOUT_SECONDS", 600),
        ),
    )

    task_dirs = [
        path
        for path in sorted(input_root.iterdir())
        if path.is_dir() and path.name.startswith("task_") and (path / "task.json").exists()
    ]
    print(f"Discovered {len(task_dirs)} task directories under {input_root}", flush=True)

    for task_dir in task_dirs:
        task_id = task_dir.name
        print(f"Running {task_id}", flush=True)
        artifact = run_single_task(task_id=task_id, config=config, run_output_dir=artifact_root)

        output_task_dir = output_root / task_id
        output_task_dir.mkdir(parents=True, exist_ok=True)
        if artifact.prediction_csv_path is not None and artifact.prediction_csv_path.exists():
            shutil.copyfile(artifact.prediction_csv_path, output_task_dir / "prediction.csv")
            print(f"Wrote {output_task_dir / 'prediction.csv'}", flush=True)
        else:
            print(f"No prediction.csv generated for {task_id}: {artifact.failure_reason}", flush=True)


if __name__ == "__main__":
    main()
