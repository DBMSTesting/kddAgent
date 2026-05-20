from __future__ import annotations

import csv
import json
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty
from time import perf_counter
from typing import Any

from data_agent_baseline.agents.context_structure import (
    ContextLearningAgent,
    ContextLearningAgentConfig,
    build_context_profile,
)
from data_agent_baseline.agents.model import OpenAIModelAdapter
from data_agent_baseline.agents.react import ReActAgent, ReActAgentConfig
from data_agent_baseline.agents.scaling import run_scaled_react
from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AppConfig
from data_agent_baseline.tools.registry import ToolRegistry, create_default_tool_registry


@dataclass(frozen=True, slots=True)
class TaskRunArtifacts:
    """单个任务运行后产生的关键文件路径和状态。"""

    task_id: str
    task_output_dir: Path
    prediction_csv_path: Path | None
    trace_path: Path
    event_log_path: Path
    prompt_log_path: Path
    succeeded: bool
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_output_dir": str(self.task_output_dir),
            "prediction_csv_path": str(self.prediction_csv_path) if self.prediction_csv_path else None,
            "trace_path": str(self.trace_path),
            "event_log_path": str(self.event_log_path),
            "prompt_log_path": str(self.prompt_log_path),
            "succeeded": self.succeeded,
            "failure_reason": self.failure_reason,
        }


def create_run_id() -> str:
    """生成默认 run_id，使用 UTC 时间戳避免目录名冲突。"""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_run_id(run_id: str | None = None) -> str:
    """规范化 run_id，禁止传入路径，保证输出目录只在 runs 下创建。"""

    if run_id is None:
        return create_run_id()

    normalized = run_id.strip()
    if not normalized:
        raise ValueError("run_id must not be empty.")
    if normalized in {".", ".."} or "/" in normalized or "\\" in normalized:
        raise ValueError("run_id must be a single directory name, not a path.")
    return normalized


def create_run_output_dir(output_root: Path, *, run_id: str | None = None) -> tuple[str, Path]:
    """创建一次 benchmark 的输出目录。"""

    effective_run_id = resolve_run_id(run_id)
    run_output_dir = output_root / effective_run_id
    run_output_dir.mkdir(parents=True, exist_ok=False)
    return effective_run_id, run_output_dir


def build_model_adapter(config: AppConfig):
    """根据配置创建模型适配器。"""

    return OpenAIModelAdapter(
        model=config.agent.model,
        api_base=config.agent.api_base,
        api_key=config.agent.api_key,
        temperature=config.agent.temperature,
        request_max_retries=config.agent.request_max_retries,
        request_retry_base_seconds=config.agent.request_retry_base_seconds,
        request_retry_max_seconds=config.agent.request_retry_max_seconds,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """以 UTF-8 写入格式化 JSON。"""

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    """写入最终 prediction.csv。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)  


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """向 events.jsonl 追加一条运行事件。

    这里每次打开文件追加并立即关闭，牺牲一点性能换取任务中途崩溃时的可见性。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    enriched_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(enriched_payload, ensure_ascii=False) + "\n")


def _append_raw_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _build_event_sink(
    *,
    event_log_path: Path | None,
    prompt_log_path: Path | None,
) -> Callable[[dict[str, Any]], None] | None:
    if event_log_path is None and prompt_log_path is None:
        return None

    def sink(event: dict[str, Any]) -> None:
        if event.get("type") == "model_prompt" and prompt_log_path is not None:
            _append_raw_jsonl(prompt_log_path, event)
            return
        if event_log_path is not None:
            _append_jsonl(event_log_path, event)

    return sink


def _failure_run_result_payload(task_id: str, failure_reason: str) -> dict[str, Any]:
    """构造任务失败时的统一 run_result。"""

    return {
        "task_id": task_id,
        "answer": None,
        "steps": [],
        "failure_reason": failure_reason,
        "succeeded": False,
    }


def _run_context_learning(
    *,
    task,
    config: AppConfig,
    context_profile: object,
    model,
    tools: ToolRegistry,
    event_log_path: Path | None,
    prompt_log_path: Path | None,
) -> dict[str, Any] | None:
    if not config.agent.enable_context_learning:
        return None

    agent = ContextLearningAgent(
        model=model,
        tools=tools,
        config=ContextLearningAgentConfig(max_steps=config.agent.context_learning_max_steps),
        event_sink=_build_event_sink(
            event_log_path=event_log_path,
            prompt_log_path=prompt_log_path,
        ),
    )
    result = agent.run(task, context_profile=context_profile)
    return result.to_dict()


def _run_single_task_core(
    *,
    task_id: str,
    config: AppConfig,
    event_log_path: Path | None = None,
    prompt_log_path: Path | None = None,
    model=None,
    tools: ToolRegistry | None = None,
) -> dict[str, Any]:
    """在当前进程内执行单个任务。"""

    public_dataset = DABenchPublicDataset(config.dataset.root_path)
    task = public_dataset.get_task(task_id)
    effective_model = model or build_model_adapter(config)
    effective_tools = tools or create_default_tool_registry()
    context_profile = build_context_profile(task.context_dir)

    if event_log_path is not None:
        _append_jsonl(
            event_log_path,
            {
                "type": "context_profile",
                "task_id": task.task_id,
                "context_profile": context_profile,
            },
        )

    context_learning = _run_context_learning(
        task=task,
        config=config,
        context_profile=context_profile,
        model=effective_model,
        tools=effective_tools,
        event_log_path=event_log_path,
        prompt_log_path=prompt_log_path,
    )
    context_learning_report = None
    if isinstance(context_learning, dict):
        report = context_learning.get("report")
        if isinstance(report, dict):
            context_learning_report = report

    agent_config = ReActAgentConfig(max_steps=config.agent.max_steps)
    event_sink = _build_event_sink(
        event_log_path=event_log_path,
        prompt_log_path=prompt_log_path,
    )
    scaled_run = None
    if config.agent.enable_scaling:
        scaled_run = run_scaled_react(
            task=task,
            model=effective_model,
            tools=effective_tools,
            agent_config=agent_config,
            context_profile=context_profile,
            context_learning_report=context_learning_report,
            event_sink=event_sink,
        )
        run_result = scaled_run.chosen
    else:
        agent = ReActAgent(
            model=effective_model,
            tools=effective_tools,
            config=agent_config,
            event_sink=event_sink,
        )
        run_result = agent.run(task, context_learning_report=context_learning_report, context_profile=context_profile)

    payload = run_result.to_dict()
    payload["context_profile"] = context_profile
    if context_learning is not None:
        payload["context_learning"] = context_learning
    if scaled_run is not None:
        payload["scaling"] = scaled_run.to_dict()
    return payload


def _run_single_task_in_subprocess(
    task_id: str,
    config: AppConfig,
    event_log_path: Path,
    prompt_log_path: Path,
    queue: multiprocessing.Queue[Any],
) -> None:
    """子进程入口。

    benchmark 模式下每个任务在子进程里运行，父进程可以在超时时直接终止它。
    """

    try:
        queue.put(
            {
                "ok": True,
                "run_result": _run_single_task_core(
                    task_id=task_id,
                    config=config,
                    event_log_path=event_log_path,
                    prompt_log_path=prompt_log_path,
                ),
            }
        )
    except BaseException as exc:  # noqa: BLE001
        # 子进程未捕获异常也要写 events.jsonl，避免只在最终 failure_reason 里看到一行错误。
        _append_jsonl(
            event_log_path,
            {
                "type": "task_uncaught_error",
                "task_id": task_id,
                "error": str(exc),
            },
        )
        queue.put(
            {
                "ok": False,
                "error": str(exc),
            }
        )


def _run_single_task_with_timeout(
    *,
    task_id: str,
    config: AppConfig,
    event_log_path: Path,
    prompt_log_path: Path,
) -> dict[str, Any]:
    """带进程级超时控制地执行单个任务。"""

    timeout_seconds = config.run.task_timeout_seconds
    if timeout_seconds <= 0:
        return _run_single_task_core(
            task_id=task_id,
            config=config,
            event_log_path=event_log_path,
            prompt_log_path=prompt_log_path,
        )

    queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    # 隔离模型调用和工具执行；如果任务卡死，父进程可以强制回收子进程。
    process = multiprocessing.Process(
        target=_run_single_task_in_subprocess,
        args=(task_id, config, event_log_path, prompt_log_path, queue),
    )
    process.start()
    try:
        # 先从队列取结果，再回收子进程，避免大对象仍滞留在 Queue 管道里导致 join 卡住。
        result = queue.get(timeout=timeout_seconds)
    except Empty:
        if process.is_alive():
            # 超时后终止子进程，并立刻把 timeout 事件写入任务目录。
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join()
            _append_jsonl(
                event_log_path,
                {
                    "type": "task_timeout",
                    "task_id": task_id,
                    "timeout_seconds": timeout_seconds,
                },
            )
            return _failure_run_result_payload(
                task_id,
                f"Task timed out after {timeout_seconds} seconds.",
            )

        process.join(timeout=1.0)
        exit_code = process.exitcode
        if exit_code not in (None, 0):
            failure_reason = f"Task exited unexpectedly with exit code {exit_code}."
            _append_jsonl(
                event_log_path,
                {
                    "type": "task_process_error",
                    "task_id": task_id,
                    "exit_code": exit_code,
                },
            )
            return _failure_run_result_payload(task_id, failure_reason)
        return _failure_run_result_payload(task_id, "Task exited without returning a result.")
    finally:
        # 父进程负责关闭自己持有的队列句柄，避免 feeder 线程悬挂。
        queue.close()
        queue.join_thread()

    process.join(timeout=1.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join()
        _append_jsonl(
            event_log_path,
            {
                "type": "task_process_error",
                "task_id": task_id,
                "error": "Task returned a result but did not exit cleanly.",
            },
        )
        return _failure_run_result_payload(
            task_id,
            "Task returned a result but did not exit cleanly.",
        )

    if result.get("ok"):
        return dict(result["run_result"])
    return _failure_run_result_payload(task_id, f"Task failed with uncaught error: {result['error']}")


def _write_task_outputs(
    task_id: str,
    run_output_dir: Path,
    run_result: dict[str, Any],
    *,
    task_output_dir: Path | None = None,
) -> TaskRunArtifacts:
    """写入任务最终产物，包括 trace.json 和 prediction.csv。"""

    task_output_dir = task_output_dir or run_output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_output_dir / "trace.json"
    event_log_path = task_output_dir / "events.jsonl"
    prompt_log_path = task_output_dir / "prompts.jsonl"
    _write_json(trace_path, run_result)

    context_profile = run_result.get("context_profile")
    if context_profile is not None:
        _write_json(task_output_dir / "context_profile.json", {"context_profile": context_profile})

    context_learning = run_result.get("context_learning")
    if isinstance(context_learning, dict):
        _write_json(task_output_dir / "context_learning_trace.json", context_learning)
        report = context_learning.get("report")
        if isinstance(report, dict):
            _write_json(task_output_dir / "context_learning_report.json", report)

    prediction_csv_path: Path | None = None
    answer = run_result.get("answer")
    if isinstance(answer, dict):
        prediction_csv_path = task_output_dir / "prediction.csv"
        _write_csv(
            prediction_csv_path,
            list(answer.get("columns", [])),
            [list(row) for row in answer.get("rows", [])],
        )

    return TaskRunArtifacts(
        task_id=task_id,
        task_output_dir=task_output_dir,
        prediction_csv_path=prediction_csv_path,
        trace_path=trace_path,
        event_log_path=event_log_path,
        prompt_log_path=prompt_log_path,
        succeeded=bool(run_result.get("succeeded")),
        failure_reason=run_result.get("failure_reason"),
    )


def run_single_task(
    *,
    task_id: str,
    config: AppConfig,
    run_output_dir: Path,
    model=None,
    tools: ToolRegistry | None = None,
) -> TaskRunArtifacts:
    """运行单个任务并写入该任务目录下的所有产物。"""

    started_at = perf_counter()
    # 先创建任务目录和 events.jsonl 路径，这样运行中就可以实时追加事件。
    task_output_dir = run_output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)
    event_log_path = task_output_dir / "events.jsonl"
    prompt_log_path = task_output_dir / "prompts.jsonl"
    if model is None and tools is None:
        run_result = _run_single_task_with_timeout(
            task_id=task_id,
            config=config,
            event_log_path=event_log_path,
            prompt_log_path=prompt_log_path,
        )
    else:
        run_result = _run_single_task_core(
            task_id=task_id,
            config=config,
            event_log_path=event_log_path,
            prompt_log_path=prompt_log_path,
            model=model,
            tools=tools,
        )
    run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
    return _write_task_outputs(
        task_id,
        run_output_dir,
        run_result,
        task_output_dir=task_output_dir,
    )


def run_benchmark(
    *,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    limit: int | None = None,
    progress_callback: Callable[[TaskRunArtifacts], None] | None = None,
) -> tuple[Path, list[TaskRunArtifacts]]:
    """运行整批 benchmark，并汇总 summary.json。"""

    effective_run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    dataset = DABenchPublicDataset(config.dataset.root_path)
    tasks = dataset.iter_tasks()
    if limit is not None:
        tasks = tasks[:limit]

    effective_workers = config.run.max_workers
    if effective_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if model is not None or tools is not None:
        effective_workers = 1

    task_ids = [task.task_id for task in tasks]

    task_artifacts: list[TaskRunArtifacts]
    if effective_workers == 1:
        # 单 worker 时复用同一个 model/tools 实例，便于测试和调试。
        shared_model = model or build_model_adapter(config)
        shared_tools = tools or create_default_tool_registry()
        task_artifacts = []
        for task_id in task_ids:
            artifact = run_single_task(
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
                model=shared_model,
                tools=shared_tools,
            )
            task_artifacts.append(artifact)
            if progress_callback is not None:
                progress_callback(artifact)
    else:
        # 多 worker 时每个任务独立运行，任务内部仍会使用子进程做超时隔离。
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_index = {
                executor.submit(
                    run_single_task,
                    task_id=task_id,
                    config=config,
                    run_output_dir=run_output_dir,
                ): index
                for index, task_id in enumerate(task_ids)
            }
            indexed_artifacts: list[TaskRunArtifacts | None] = [None] * len(task_ids)
            for future in as_completed(future_to_index):
                artifact = future.result()
                indexed_artifacts[future_to_index[future]] = artifact
                if progress_callback is not None:
                    progress_callback(artifact)
            task_artifacts = [artifact for artifact in indexed_artifacts if artifact is not None]

    summary_path = run_output_dir / "summary.json"
    _write_json(
        summary_path,
        {
            "run_id": effective_run_id,
            "task_count": len(task_artifacts),
            "succeeded_task_count": sum(1 for artifact in task_artifacts if artifact.succeeded),
            "max_workers": effective_workers,
            "tasks": [artifact.to_dict() for artifact in task_artifacts],
        },
    )
    return run_output_dir, task_artifacts
