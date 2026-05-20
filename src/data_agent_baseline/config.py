from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_dataset_root() -> Path:
    return PROJECT_ROOT / "data" / "public" / "input"


def _default_run_output_dir() -> Path:
    return PROJECT_ROOT / "artifacts" / "runs"


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    root_path: Path = field(default_factory=_default_dataset_root)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str = "gpt-4.1-mini"
    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    max_steps: int = 16
    enable_context_learning: bool = True
    context_learning_max_steps: int = 16
    # Tier-2 dual-prompt scaling: kept for ablation but off by default — observed -3 task
    # regression vs Tier-1 single-shot on the 50-task local set (arbitration unreliable).
    enable_scaling: bool = False
    temperature: float = 0.0
    request_max_retries: int = 4
    request_retry_base_seconds: float = 3.0
    request_retry_max_seconds: float = 20.0


@dataclass(frozen=True, slots=True)
class RunConfig:
    output_dir: Path = field(default_factory=_default_run_output_dir)
    run_id: str | None = None
    max_workers: int = 4
    task_timeout_seconds: int = 600


@dataclass(frozen=True, slots=True)
class AppConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    run: RunConfig = field(default_factory=RunConfig)


def _path_value(raw_value: str | None, default_value: Path) -> Path:
    if not raw_value:
        return default_value
    candidate = Path(raw_value)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def _secret_value(raw_value: object, default_value: str) -> str:
    if raw_value is None:
        return default_value
    text = str(raw_value).strip()
    if text.startswith("${") and text.endswith("}"):
        return os.environ.get(text[2:-1], "").strip().strip("\"'")
    return text


def _bool_value(raw_value: object, default_value: bool) -> bool:
    if raw_value is None:
        return default_value
    if isinstance(raw_value, bool):
        return raw_value
    text = str(raw_value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw_value!r}")


def load_app_config(config_path: Path) -> AppConfig:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    dataset_defaults = DatasetConfig()
    agent_defaults = AgentConfig()
    run_defaults = RunConfig()

    dataset_payload = payload.get("dataset", {})
    agent_payload = payload.get("agent", {})
    run_payload = payload.get("run", {})

    dataset_config = DatasetConfig(
        root_path=_path_value(dataset_payload.get("root_path"), dataset_defaults.root_path),
    )
    agent_config = AgentConfig(
        model=str(agent_payload.get("model", agent_defaults.model)),
        api_base=str(agent_payload.get("api_base", agent_defaults.api_base)),
        api_key=_secret_value(agent_payload.get("api_key"), agent_defaults.api_key),
        max_steps=int(agent_payload.get("max_steps", agent_defaults.max_steps)),
        enable_context_learning=_bool_value(
            agent_payload.get("enable_context_learning"),
            agent_defaults.enable_context_learning,
        ),
        enable_scaling=_bool_value(
            agent_payload.get("enable_scaling"),
            agent_defaults.enable_scaling,
        ),
        context_learning_max_steps=int(
            agent_payload.get(
                "context_learning_max_steps",
                agent_defaults.context_learning_max_steps,
            )
        ),
        temperature=float(agent_payload.get("temperature", agent_defaults.temperature)),
        request_max_retries=int(
            agent_payload.get("request_max_retries", agent_defaults.request_max_retries)
        ),
        request_retry_base_seconds=float(
            agent_payload.get(
                "request_retry_base_seconds",
                agent_defaults.request_retry_base_seconds,
            )
        ),
        request_retry_max_seconds=float(
            agent_payload.get(
                "request_retry_max_seconds",
                agent_defaults.request_retry_max_seconds,
            )
        ),
    )
    raw_run_id = run_payload.get("run_id")
    run_id = run_defaults.run_id
    if raw_run_id is not None:
        normalized_run_id = str(raw_run_id).strip()
        run_id = normalized_run_id or None

    run_config = RunConfig(
        output_dir=_path_value(run_payload.get("output_dir"), run_defaults.output_dir),
        run_id=run_id,
        max_workers=int(run_payload.get("max_workers", run_defaults.max_workers)),
        task_timeout_seconds=int(run_payload.get("task_timeout_seconds", run_defaults.task_timeout_seconds)),
    )
    return AppConfig(dataset=dataset_config, agent=agent_config, run=run_config)
