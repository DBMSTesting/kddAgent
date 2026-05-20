from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_REPEAT_TOOL_SOFT_LIMIT = 3
_REPEAT_TOOL_HARD_LIMIT = 5
_EXEC_PYTHON_SOFT_LIMIT = 12
_EXEC_PYTHON_HARD_LIMIT = 25


def _tool_call_signature(action: str, action_input: dict[str, Any]) -> str:
    try:
        canonical = json.dumps(action_input, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        canonical = repr(action_input)
    digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{action}:{digest}"

from data_agent_baseline.agents.model import ModelAdapter
from data_agent_baseline.agents.prompt import (
    REACT_SYSTEM_PROMPT,
    build_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.runtime import AgentRunResult, AgentRuntimeState, StepRecord
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class ReActAgentConfig:
    """Runtime settings for the tool-calling agent."""

    max_steps: int = 16


def _python_error_nearby_code(code: object, traceback_text: object, *, context_lines: int = 2) -> str | None:
    if not isinstance(code, str) or not code:
        return None
    if not isinstance(traceback_text, str):
        return None

    matches = re.findall(r'File "<string>", line (\d+)', traceback_text)
    if not matches:
        return None

    line_number = int(matches[-1])
    lines = code.splitlines()
    if line_number < 1 or line_number > len(lines):
        return None

    start = max(line_number - context_lines - 1, 0)
    end = min(line_number + context_lines, len(lines))
    rendered_lines = []
    for index in range(start, end):
        marker = ">>" if index + 1 == line_number else "  "
        rendered_lines.append(f"{marker} {index + 1}: {lines[index]}")
    return "\n".join(rendered_lines)


def _assistant_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Model response missing choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise RuntimeError("Model response missing assistant message.")
    message.setdefault("role", "assistant")
    if message.get("content") is None:
        message["content"] = ""
    return message


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise RuntimeError("Model response tool_calls must be a list.")
    return [call for call in calls if isinstance(call, dict)]


def _pseudo_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    texts = []
    for key in ("content", "reasoning_content", "reason_content"):
        value = message.get(key)
        if isinstance(value, str) and value:
            texts.append(value)

    calls: list[dict[str, Any]] = []
    for text in texts:
        for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL | re.IGNORECASE):
            function_match = re.search(
                r"<function=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</function>",
                block,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if function_match is None:
                continue
            name = function_match.group(1)
            body = function_match.group(2)
            arguments: dict[str, Any] = {}
            for param_name, raw_value in re.findall(
                r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</parameter>",
                body,
                flags=re.DOTALL | re.IGNORECASE,
            ):
                arguments[param_name] = _parse_pseudo_tool_value(raw_value)
            calls.append(
                {
                    "id": f"pseudo_call_{len(calls) + 1}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
    return calls


def _parse_pseudo_tool_value(raw_value: str) -> Any:
    value = raw_value.strip()
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass
    return value


def _assistant_history_message(
    message: dict[str, Any],
    *,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    history_message: dict[str, Any] = {
        "role": "assistant",
        "content": _assistant_history_content(message),
    }
    calls = _tool_calls(message) if tool_calls is None else tool_calls
    if calls:
        history_calls = []
        for call in calls:
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            history_calls.append(
                {
                    "id": call.get("id"),
                    "type": call.get("type", "function"),
                    "function": {
                        "name": function.get("name"),
                        "arguments": function.get("arguments") or "{}",
                    },
                }
            )
        history_message["tool_calls"] = history_calls
    return history_message


def _assistant_history_content(message: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("reasoning_content", "reason_content"):
        rc = message.get(key)
        if isinstance(rc, str) and rc:
            parts.append(_strip_pseudo_tool_calls(rc))
    content = message.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    return "\n".join(parts)


def _strip_pseudo_tool_calls(text: str) -> str:
    """Keep reasoning context, but do not teach the model to emit text tool calls."""
    stripped = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)
    stripped = re.sub(r"<function=.*?</function>", "", stripped, flags=re.DOTALL | re.IGNORECASE)
    return stripped.strip()


def _tool_call_name_and_args(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise RuntimeError("Tool call missing function payload.")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise RuntimeError("Tool call missing function name.")
    raw_arguments = function.get("arguments") or "{}"
    if isinstance(raw_arguments, dict):
        arguments = raw_arguments
    elif isinstance(raw_arguments, str):
        arguments = json.loads(raw_arguments)
    else:
        raise RuntimeError("Tool call arguments must be a JSON object.")
    if not isinstance(arguments, dict):
        raise RuntimeError("Tool call arguments must decode to a JSON object.")
    return name, arguments


def _request_metrics(messages: list[dict[str, Any]]) -> dict[str, int]:
    request_text = json.dumps(messages, ensure_ascii=False)
    return {
        "message_count": len(messages),
        "request_chars": len(request_text),
        "request_bytes": len(request_text.encode("utf-8")),
    }


class ReActAgent:
    """Agent loop backed by native model tool calls."""

    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: ReActAgentConfig | None = None,
        system_prompt: str | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config or ReActAgentConfig()
        self.system_prompt = system_prompt or REACT_SYSTEM_PROMPT
        self.event_sink = event_sink

    def _emit_event(self, event: dict[str, Any]) -> None:
        if self.event_sink is not None:
            self.event_sink(event)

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

    def _build_initial_messages(
        self,
        task: PublicTask,
        *,
        context_learning_report: object | None = None,
        context_profile: object | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": build_system_prompt("", system_prompt=self.system_prompt),
            },
            {
                "role": "user",
                "content": build_task_prompt(
                    task,
                    context_learning_report=context_learning_report,
                    context_profile=context_profile,
                ),
            },
        ]

    def _record_tool_step(
        self,
        *,
        task: PublicTask,
        state: AgentRuntimeState,
        step_index: int,
        raw_response: str,
        action: str,
        action_input: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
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
        if tool_result.is_terminal:
            state.answer = tool_result.answer
        return observation, tool_result.is_terminal

    def run(
        self,
        task: PublicTask,
        *,
        context_learning_report: object | None = None,
        context_profile: object | None = None,
    ) -> AgentRunResult:
        state = AgentRuntimeState()
        messages = self._build_initial_messages(
            task,
            context_learning_report=context_learning_report,
            context_profile=context_profile,
        )
        openai_tools = self.tools.describe_for_openai_tools()
        tool_call_counts: dict[str, int] = {}
        per_action_count: dict[str, int] = {}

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
                        "instruction": "Continue by calling an available tool. Use answer only for the final table.",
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

                    signature = _tool_call_signature(action, action_input)
                    if action != "answer":
                        tool_call_counts[signature] = tool_call_counts.get(signature, 0) + 1
                        per_action_count[action] = per_action_count.get(action, 0) + 1
                    repeat_count = tool_call_counts.get(signature, 0)
                    action_count = per_action_count.get(action, 0)

                    # Hard cap on execute_python — task_396 burned 37 Python calls
                    # iterating on the wrong file. Force the agent to commit or
                    # switch tools instead of grinding Python loops.
                    if action == "execute_python" and action_count > _EXEC_PYTHON_HARD_LIMIT:
                        observation = {
                            "ok": False,
                            "tool": action,
                            "content": {
                                "error": (
                                    f"You have made {action_count} execute_python calls on this task, "
                                    f"exceeding the hard cap of {_EXEC_PYTHON_HARD_LIMIT}. This is almost "
                                    "always a sign that you are iterating on the wrong file or the wrong "
                                    "join. You MUST now either (a) call `answer` with your best current "
                                    "answer, or (b) switch to execute_context_sql / inspect_sqlite_schema "
                                    "to query the actual data tables. Do NOT call execute_python again."
                                ),
                                "exec_python_count": action_count,
                            },
                        }
                        state.steps.append(
                            StepRecord(
                                step_index=step_index,
                                thought="",
                                action="__execute_python_capped__",
                                action_input=action_input,
                                raw_response=raw_response,
                                observation=observation,
                                ok=False,
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                         "content": json.dumps(observation, ensure_ascii=False)})
                        self._emit_event({"type": "exec_python_capped", "task_id": task.task_id,
                                          "step_index": step_index, "count": action_count})
                        continue

                    if action != "answer" and repeat_count >= _REPEAT_TOOL_HARD_LIMIT:
                        observation = {
                            "ok": False,
                            "tool": action,
                            "content": {
                                "error": (
                                    f"Tool `{action}` has been called {repeat_count} times with the "
                                    "exact same arguments. This is a loop. The observation will not "
                                    "change. You MUST now either (a) call `answer` with your best "
                                    "current answer, or (b) call a different tool with different "
                                    "arguments. Do NOT repeat this call."
                                ),
                                "repeat_count": repeat_count,
                                "signature": signature,
                            },
                        }
                        state.steps.append(
                            StepRecord(
                                step_index=step_index,
                                thought="",
                                action="__repeat_blocked__",
                                action_input=action_input,
                                raw_response=raw_response,
                                observation=observation,
                                ok=False,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.get("id"),
                                "content": json.dumps(observation, ensure_ascii=False),
                            }
                        )
                        self._emit_event(
                            {
                                "type": "repeat_tool_call_blocked",
                                "task_id": task.task_id,
                                "step_index": step_index,
                                "action": action,
                                "signature": signature,
                                "repeat_count": repeat_count,
                            }
                        )
                        continue

                    observation, is_terminal = self._record_tool_step(
                        task=task,
                        state=state,
                        step_index=step_index,
                        raw_response=raw_response,
                        action=action,
                        action_input=action_input,
                    )

                    if (
                        action != "answer"
                        and repeat_count >= _REPEAT_TOOL_SOFT_LIMIT
                        and isinstance(observation.get("content"), dict)
                    ):
                        observation["content"]["repeat_warning"] = (
                            f"You have called `{action}` with these arguments {repeat_count} times. "
                            "If the answer is already visible in earlier observations, call `answer` now."
                        )

                    if (
                        action == "execute_python"
                        and action_count >= _EXEC_PYTHON_SOFT_LIMIT
                        and isinstance(observation.get("content"), dict)
                    ):
                        observation["content"]["python_loop_warning"] = (
                            f"You have made {action_count} execute_python calls on this task. "
                            "Consider whether: (a) the data lives in a sqlite/csv that "
                            "execute_context_sql could query faster, (b) you are iterating on a "
                            "REFERENCE DOC (knowledge.md) by mistake instead of the actual data tables, "
                            "or (c) you already have enough information to call `answer`."
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.get("id"),
                            "content": json.dumps(observation, ensure_ascii=False),
                        }
                    )
                    if is_terminal:
                        break

                if state.answer is not None:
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

        if state.answer is None and state.failure_reason is None:
            state.failure_reason = "Agent did not submit an answer within max_steps."

        return AgentRunResult(
            task_id=task.task_id,
            answer=state.answer,
            steps=list(state.steps),
            failure_reason=state.failure_reason,
        )


def parse_model_step(raw_response: str) -> Any:
    raise RuntimeError(
        "Text ReAct parsing has been removed. Use native tool_calls from complete_with_tools()."
    )
