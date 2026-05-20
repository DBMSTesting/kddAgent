from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_agent_baseline.agents.model import ModelAdapter
from data_agent_baseline.agents.prompt import (
    CONTEXT_LEARNING_SYSTEM_PROMPT,
    build_context_learning_prompt,
    build_system_prompt,
)
from data_agent_baseline.agents.react import (
    _assistant_history_message,
    _assistant_message,
    _pseudo_tool_calls,
    _python_error_nearby_code,
    _request_metrics,
    _tool_call_name_and_args,
    _tool_calls,
)
from data_agent_baseline.agents.runtime import AgentRuntimeState, StepRecord
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.tools.registry import ToolExecutionResult, ToolRegistry


SUBMIT_CONTEXT_LEARNING_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_context_learning",
        "description": (
            "Submit the question-free data learning report. This is the only valid "
            "terminating action for the learning stage."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fields": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "meaning": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                        "required": ["field", "meaning", "notes"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                },
                "relationships": {"type": "array", "items": {"type": "string"}},
                "warnings": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["fields", "relationships", "warnings"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True, slots=True)
class ContextLearningAgentConfig:
    max_steps: int = 16


@dataclass(frozen=True, slots=True)
class ContextLearningRunResult:
    task_id: str
    report: dict[str, Any] | None
    steps: list[StepRecord]
    failure_reason: str | None

    @property
    def succeeded(self) -> bool:
        return self.report is not None and self.failure_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "report": self.report,
            "steps": [step.to_dict() for step in self.steps],
            "failure_reason": self.failure_reason,
            "succeeded": self.succeeded,
        }


_SAMPLE_VALUES_PER_COLUMN = 5
_SAMPLE_SCAN_CSV_ROWS = 500
_SAMPLE_VALUE_MAX_CHARS = 80


def _truncate_sample(value: Any) -> str:
    text = str(value) if value is not None else ""
    text = text.replace("\n", " ").replace("\r", " ").strip()
    if len(text) > _SAMPLE_VALUE_MAX_CHARS:
        return text[:_SAMPLE_VALUE_MAX_CHARS] + "…"
    return text


def _collect_samples_for_csv(path: Path) -> dict[str, list[str]]:
    """Read up to `_SAMPLE_SCAN_CSV_ROWS` rows and return up to N unique values per column."""
    samples: dict[str, list[str]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return samples
            seen: list[set[str]] = [set() for _ in header]
            results: list[list[str]] = [[] for _ in header]
            for row_index, row in enumerate(reader):
                if row_index >= _SAMPLE_SCAN_CSV_ROWS:
                    break
                for col_index, cell in enumerate(row[: len(header)]):
                    if cell is None:
                        continue
                    cell_str = str(cell).strip()
                    if not cell_str or cell_str in seen[col_index]:
                        continue
                    if len(results[col_index]) >= _SAMPLE_VALUES_PER_COLUMN:
                        continue
                    seen[col_index].add(cell_str)
                    results[col_index].append(_truncate_sample(cell_str))
            for col_index, name in enumerate(header):
                if results[col_index]:
                    samples[str(name)] = results[col_index]
    except Exception:
        return samples
    return samples


def _collect_samples_for_sqlite_table(connection: sqlite3.Connection, table: str, columns: list[str]) -> dict[str, list[str]]:
    samples: dict[str, list[str]] = {}
    for column in columns:
        try:
            cursor = connection.execute(
                f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL LIMIT {_SAMPLE_VALUES_PER_COLUMN}'
            )
            values = [_truncate_sample(row[0]) for row in cursor.fetchall()]
            values = [v for v in values if v]
        except Exception:
            continue
        if values:
            samples[column] = values
    return samples


def build_context_profile(context_dir: Path) -> list[dict[str, object]]:
    profile: list[dict[str, object]] = []
    for path in sorted(context_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(context_dir).as_posix()
        suffix = path.suffix.lower()
        fields: list[str] = []
        tables: list[dict[str, object]] = []
        column_samples: dict[str, list[str]] = {}
        try:
            if suffix == ".csv":
                with path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.reader(handle)
                    fields = [str(item) for item in next(reader, [])]
                column_samples = _collect_samples_for_csv(path)
            elif suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                records = payload.get("records") if isinstance(payload, dict) else None
                if isinstance(records, list) and records:
                    seen: dict[str, None] = {}
                    sample_seen: dict[str, set[str]] = {}
                    sample_results: dict[str, list[str]] = {}
                    for record in records:
                        if not isinstance(record, dict):
                            continue
                        for key, value in record.items():
                            skey = str(key)
                            seen.setdefault(skey, None)
                            if value is None:
                                continue
                            sample_seen.setdefault(skey, set())
                            sample_results.setdefault(skey, [])
                            text = _truncate_sample(value)
                            if not text or text in sample_seen[skey]:
                                continue
                            if len(sample_results[skey]) >= _SAMPLE_VALUES_PER_COLUMN:
                                continue
                            sample_seen[skey].add(text)
                            sample_results[skey].append(text)
                    fields = list(seen)
                    column_samples = {k: v for k, v in sample_results.items() if v}
                elif isinstance(payload, dict):
                    fields = [str(key) for key in payload.keys()]
            elif suffix in {".db", ".sqlite", ".sqlite3"}:
                with sqlite3.connect(path) as connection:
                    cursor = connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                    )
                    for (table_name,) in cursor.fetchall():
                        columns = [
                            str(row[1])
                            for row in connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
                        ]
                        table_entry: dict[str, object] = {"name": str(table_name), "columns": columns}
                        table_samples = _collect_samples_for_sqlite_table(connection, str(table_name), columns)
                        if table_samples:
                            table_entry["column_samples"] = table_samples
                        tables.append(table_entry)
        except Exception:
            fields = []

        if tables:
            profile.append({"path": rel_path, "tables": tables, "kind": "data_sqlite"})
        elif fields:
            entry: dict[str, object] = {"path": rel_path, "fields": fields}
            if column_samples:
                entry["column_samples"] = column_samples
            entry["kind"] = "data_csv" if suffix == ".csv" else "data_json"
            profile.append(entry)
        elif suffix in {".md", ".txt"}:
            # Important distinction:
            #   - `knowledge.md` (any case) = REFERENCE: metric formulas, value codings, schema notes.
            #   - `doc/*.md` (or any other markdown) = DATA-IN-PROSE: each paragraph is a record
            #     written as English sentences. The agent MUST extract structured fields from it
            #     (e.g. "Case ID 43003 is a male subject born November 24th, 1937" describes
            #     a row of the Patient table). These docs are part of the queryable dataset.
            base = rel_path.lower().rsplit("/", 1)[-1]
            if base in {"knowledge.md", "readme.md"}:
                kind = "reference_knowledge"
            else:
                kind = "data_prose_doc"
            profile.append({"path": rel_path, "fields": [], "kind": kind})
    return profile


def _extract_report(action_input: dict[str, Any]) -> dict[str, Any]:
    report = action_input.get("report", action_input)
    if not isinstance(report, dict):
        raise ValueError("submit_context_learning input must be a JSON object.")
    return report


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normalize_string_item(item: Any) -> str | None:
    """Convert a list item to a non-empty string, or return None."""
    if isinstance(item, dict):
        parts = []
        for k, v in item.items():
            if isinstance(v, str) and v.strip():
                parts.append(f"{k}: {v}")
        return "; ".join(parts) if parts else None
    if isinstance(item, (int, float)):
        return str(item)
    if _is_non_empty_string(item):
        return item.strip()
    return None


def _normalize_report_string_lists(report: dict[str, Any]) -> None:
    for key in ("relationships", "warnings"):
        raw = report.get(key)
        if isinstance(raw, list):
            report[key] = _normalize_string_list(raw)


def _normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return value
    result: list[str] = []
    for item in value:
        normalized = _normalize_string_item(item)
        if normalized is not None:
            result.append(normalized)
    return result


def _validate_string_list(report: dict[str, Any], key: str, errors: list[dict[str, str]]) -> None:
    value = report.get(key)
    if not isinstance(value, list):
        errors.append({"error": f"{key} must be a list."})
        return
    for index, item in enumerate(value):
        if not _is_non_empty_string(item):
            errors.append({"error": f"{key}[{index}] must be a non-empty string."})


def _validate_context_learning_report(action_input: dict[str, Any]) -> ToolExecutionResult:
    report = _extract_report(action_input)
    errors: list[dict[str, str]] = []

    _normalize_report_string_lists(report)

    fields = report.get("fields")
    if not isinstance(fields, list) or not fields:
        errors.append({"error": "fields must be a non-empty list."})
    else:
        for index, field_entry in enumerate(fields):
            if not isinstance(field_entry, dict):
                errors.append({"error": f"fields[{index}] must be an object."})
                continue
            field = field_entry.get("field")
            meaning = field_entry.get("meaning")
            notes = field_entry.get("notes")
            if not _is_non_empty_string(field):
                errors.append({"error": f"fields[{index}].field is required."})
            if not _is_non_empty_string(meaning):
                errors.append({"field": str(field), "error": "meaning is required."})
            if not _is_non_empty_string(notes):
                errors.append({"field": str(field), "error": "notes is required."})

    _validate_string_list(report, "relationships", errors)
    _validate_string_list(report, "warnings", errors)

    content: dict[str, Any] = {"accepted": not errors, "errors": errors}
    if errors:
        content["instruction"] = (
            "Continue inspecting or revise the report. Submit fields, relationships, "
            "and warnings."
        )
        return ToolExecutionResult(ok=False, content=content)

    content["report"] = report
    return ToolExecutionResult(ok=True, content=content, is_terminal=True)


class ContextLearningAgent:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: ContextLearningAgentConfig | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config or ContextLearningAgentConfig()
        self.event_sink = event_sink

    def _emit_event(self, event: dict[str, Any]) -> None:
        if self.event_sink is not None:
            self.event_sink({"stage": "context_learning", **event})

    def _first_tool_call(
        self,
        task: PublicTask,
        step_index: int,
        assistant: dict[str, Any],
    ) -> list[dict[str, Any]]:
        calls = _tool_calls(assistant)
        if not calls:
            calls = _pseudo_tool_calls(assistant)
            if calls:
                self._emit_event(
                    {
                        "type": "pseudo_tool_call_recovered",
                        "task_id": task.task_id,
                        "step_index": step_index,
                        "recovered_tool_call_count": len(calls),
                    }
                )
        if len(calls) > 1:
            self._emit_event(
                {
                    "type": "tool_calls_truncated",
                    "task_id": task.task_id,
                    "step_index": step_index,
                    "returned_tool_call_count": len(calls),
                    "executed_tool_call_count": 1,
                }
            )
            return calls[:1]
        return calls

    def _tool_descriptions(self) -> str:
        lines = []
        for name in sorted(self.tools.specs):
            if name == "answer":
                continue
            spec = self.tools.specs[name]
            lines.append(f"- {spec.name}: {spec.description}")
            lines.append(f"  parameters: {spec.parameters}")
        lines.append("- submit_context_learning: Submit the question-free data learning report.")
        return "\n".join(lines)

    def _openai_tools(self) -> list[dict[str, Any]]:
        return [
            *self.tools.describe_for_openai_tools(exclude={"answer"}),
            SUBMIT_CONTEXT_LEARNING_TOOL,
        ]

    def _build_messages(
        self,
        task: PublicTask,
        state: AgentRuntimeState,
        *,
        context_profile: object,
    ) -> list[dict[str, Any]]:
        del state
        return [
            {
                "role": "system",
                "content": build_system_prompt("", system_prompt=CONTEXT_LEARNING_SYSTEM_PROMPT),
            },
            {
                "role": "user",
                "content": build_context_learning_prompt(task, context_profile),
            },
        ]

    def run(self, task: PublicTask, *, context_profile: object) -> ContextLearningRunResult:
        state = AgentRuntimeState()
        report: dict[str, Any] | None = None
        messages = self._build_messages(task, state, context_profile=context_profile)
        openai_tools = self._openai_tools()

        for step_index in range(1, self.config.max_steps + 1):
            self._emit_event(
                {
                    "type": "model_request",
                    "task_id": task.task_id,
                    "step_index": step_index,
                    **_request_metrics(messages),
                }
            )
            self._emit_event(
                {
                    "type": "model_prompt",
                    "task_id": task.task_id,
                    "step_index": step_index,
                    "messages": messages,
                    "tools": openai_tools,
                }
            )
            try:
                response = self.model.complete_with_tools(messages, openai_tools)
            except Exception as exc:
                observation = {"ok": False, "error": str(exc)}
                self._emit_event(
                    {
                        "type": "model_error",
                        "task_id": task.task_id,
                        "step_index": step_index,
                        "observation": observation,
                    }
                )
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__model_error__",
                        action_input={},
                        raw_response="",
                        observation=observation,
                        ok=False,
                    )
                )
                state.failure_reason = str(exc)
                break

            raw_response = json.dumps(response, ensure_ascii=False)
            self._emit_event(
                {
                    "type": "model_response",
                    "task_id": task.task_id,
                    "step_index": step_index,
                    "raw_response": raw_response,
                }
            )

            try:
                assistant = _assistant_message(response)
                calls = self._first_tool_call(task, step_index, assistant)
                messages.append(_assistant_history_message(assistant, tool_calls=calls))
                if not calls:
                    observation = {
                        "ok": False,
                        "error": "Model did not call a tool.",
                        "instruction": "Continue by calling a learning-stage tool.",
                    }
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought="",
                            action="__no_tool_call__",
                            action_input={},
                            raw_response=raw_response,
                            observation=observation,
                            ok=False,
                        )
                    )
                    messages.append({"role": "user", "content": json.dumps(observation, ensure_ascii=False)})
                    self._emit_event(
                        {
                            "type": "step_error",
                            "task_id": task.task_id,
                            "step_index": step_index,
                            "raw_response": raw_response,
                            "observation": observation,
                        }
                    )
                    continue

                for tool_call in calls:
                    action, action_input = _tool_call_name_and_args(tool_call)
                    if action == "submit_context_learning":
                        tool_result = _validate_context_learning_report(action_input)
                    else:
                        tool_result = self.tools.execute(task, action, action_input)

                    content = dict(tool_result.content)
                    if action == "execute_python" and not tool_result.ok:
                        content["error_source"] = "execute_python_code"
                        python_code_near = _python_error_nearby_code(
                            action_input.get("code"),
                            content.get("traceback"),
                        )
                        if python_code_near is not None:
                            content["python_code_near"] = python_code_near
                    observation = {
                        "ok": tool_result.ok,
                        "tool": action,
                        "content": content,
                    }
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought="",
                            action=action,
                            action_input=action_input,
                            raw_response=raw_response,
                            observation=observation,
                            ok=tool_result.ok,
                        )
                    )
                    self._emit_event(
                        {
                            "type": "tool_observation",
                            "task_id": task.task_id,
                            "step_index": step_index,
                            "action": action,
                            "action_input": action_input,
                            "observation": observation,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.get("id"),
                            "content": json.dumps(observation, ensure_ascii=False),
                        }
                    )
                    if tool_result.is_terminal:
                        maybe_report = content.get("report")
                        if isinstance(maybe_report, dict):
                            report = maybe_report
                        break

                if report is not None:
                    break
            except Exception as exc:
                observation = {"ok": False, "error": str(exc)}
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__error__",
                        action_input={},
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                )
                messages.append({"role": "user", "content": json.dumps(observation, ensure_ascii=False)})
                self._emit_event(
                    {
                        "type": "step_error",
                        "task_id": task.task_id,
                        "step_index": step_index,
                        "raw_response": raw_response,
                        "observation": observation,
                    }
                )

        if report is None and state.failure_reason is None:
            state.failure_reason = "Context learning did not submit a report within max_steps."

        return ContextLearningRunResult(
            task_id=task.task_id,
            report=report,
            steps=list(state.steps),
            failure_reason=state.failure_reason,
        )
