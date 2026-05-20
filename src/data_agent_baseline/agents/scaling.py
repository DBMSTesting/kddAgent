"""Test-time scaling: run the agent twice with different prompt styles and reconcile.

Pipeline:
1. Run candidate A with the baseline `REACT_SYSTEM_PROMPT`.
2. Run candidate B with the divide-and-conquer `DC_REACT_SYSTEM_PROMPT`.
3. If both produce an answer, hash their column signatures (same logic as scoring).
   - Same signature → consensus, return A.
   - Different signature → ask the model to arbitrate by reading the question, both
     candidate answers, and a compact summary of each candidate's trace.
4. If only one produces an answer, return that. If neither, return the one with more
   completed tool calls.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage
from data_agent_baseline.agents.prompt import (
    DC_REACT_SYSTEM_PROMPT,
    REACT_SYSTEM_PROMPT,
)
from data_agent_baseline.agents.react import ReActAgent, ReActAgentConfig
from data_agent_baseline.agents.runtime import AgentRunResult
from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.scoring import TableData, _normalize_cell  # type: ignore
from data_agent_baseline.tools.registry import ToolRegistry


_ARBITRATION_TABLE_ROW_LIMIT = 12
_ARBITRATION_CELL_CHARS = 200
_ARBITRATION_REASONING_CHARS = 1500


def _answer_signature(answer: AnswerTable | dict[str, Any] | None) -> tuple[tuple[str, ...], ...] | None:
    """Return a column-set signature (each column → sorted normalized values).

    Returns None if the answer is missing or has no rows.
    Column NAMES are ignored; only the multiset of column-value tuples matters,
    matching the scoring rubric.
    """
    if answer is None:
        return None
    if isinstance(answer, AnswerTable):
        columns = list(answer.columns)
        rows = [list(row) for row in answer.rows]
    else:
        columns = list(answer.get("columns") or [])
        rows = [list(row) for row in (answer.get("rows") or [])]
    if not columns:
        return None
    table = TableData(
        columns=columns,
        rows=[[str(cell) if cell is not None else "" for cell in row] for row in rows],
    )
    sigs = tuple(sorted(table.column_signatures))
    return sigs


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def _render_answer_for_arbitration(label: str, result: AgentRunResult) -> str:
    answer = result.answer
    if answer is None:
        return f"### Candidate {label}\nNo answer was submitted. failure_reason: {result.failure_reason}\n"
    columns = list(answer.columns)
    rows = list(answer.rows)
    lines = [f"### Candidate {label}", f"columns: {columns}", f"row_count: {len(rows)}"]
    if rows:
        preview = []
        for row in rows[:_ARBITRATION_TABLE_ROW_LIMIT]:
            preview.append([_truncate(str(cell), _ARBITRATION_CELL_CHARS) for cell in row])
        lines.append("preview rows:")
        for row in preview:
            lines.append(f"  {row}")
        if len(rows) > _ARBITRATION_TABLE_ROW_LIMIT:
            lines.append(f"  … +{len(rows) - _ARBITRATION_TABLE_ROW_LIMIT} more rows")
    return "\n".join(lines)


def _trace_summary_for_arbitration(label: str, result: AgentRunResult) -> str:
    actions: list[str] = []
    last_python = ""
    last_sql = ""
    for step in result.steps:
        if step.action == "answer":
            continue
        actions.append(step.action)
        if step.action == "execute_python":
            code = step.action_input.get("code") if isinstance(step.action_input, dict) else None
            if isinstance(code, str):
                last_python = code
        elif step.action == "execute_context_sql":
            sql = step.action_input.get("sql") if isinstance(step.action_input, dict) else None
            if isinstance(sql, str):
                last_sql = sql
    summary = [f"### Candidate {label} trace", f"tool sequence: {actions}"]
    if last_sql:
        summary.append(f"last SQL: {_truncate(last_sql, _ARBITRATION_REASONING_CHARS)}")
    if last_python:
        summary.append(f"last Python: {_truncate(last_python, _ARBITRATION_REASONING_CHARS)}")
    return "\n".join(summary)


def _arbitrate(
    *,
    task: PublicTask,
    candidate_a: AgentRunResult,
    candidate_b: AgentRunResult,
    model: ModelAdapter,
) -> tuple[str, str]:
    """Ask the model to choose A or B. Returns (choice, raw_response)."""
    system = (
        "You are a strict judge for a data analysis competition. "
        "Two agents produced different answer tables for the same question. "
        "Your job is to decide which candidate's table is closer to what the question asks for. "
        "Consider: (1) does the column count and intent match the question type? "
        "(2) do the values look plausible given the question (e.g. ratios should not be integers like 0/1; "
        "'list X' should produce one row per X; counts should be small non-negative integers)? "
        "(3) was the reasoning trace coherent? "
        "Respond with EXACTLY one of: <choice>A</choice>, <choice>B</choice>, or <choice>TIE</choice>. "
        "Do not output anything else."
    )
    user = "\n\n".join(
        [
            f"Question: {task.question}",
            _render_answer_for_arbitration("A", candidate_a),
            _render_answer_for_arbitration("B", candidate_b),
            _trace_summary_for_arbitration("A", candidate_a),
            _trace_summary_for_arbitration("B", candidate_b),
            "Pick the candidate whose answer best fits the question's structure and content.",
        ]
    )
    messages = [ModelMessage(role="system", content=system), ModelMessage(role="user", content=user)]
    try:
        response = model.complete(messages)
    except Exception as exc:  # noqa: BLE001
        return "ERROR", f"arbitration call failed: {exc}"
    match = re.search(r"<choice>\s*(A|B|TIE)\s*</choice>", response, re.IGNORECASE)
    if match is None:
        # fallback: scan for a bare A/B in last lines
        upper = response.upper()
        if "CHOICE: A" in upper or upper.strip().endswith("A"):
            return "A", response
        if "CHOICE: B" in upper or upper.strip().endswith("B"):
            return "B", response
        return "TIE", response
    return match.group(1).upper(), response


@dataclass(frozen=True, slots=True)
class ScaledRunResult:
    chosen: AgentRunResult
    chooser: str
    arbitration_raw: str | None
    candidate_a: AgentRunResult
    candidate_b: AgentRunResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "chooser": self.chooser,
            "arbitration_raw": self.arbitration_raw,
            "candidate_a": self.candidate_a.to_dict(),
            "candidate_b": self.candidate_b.to_dict(),
        }


def _wrap_event_sink(
    base: Callable[[dict[str, Any]], None] | None,
    stage: str,
) -> Callable[[dict[str, Any]], None] | None:
    if base is None:
        return None

    def sink(event: dict[str, Any]) -> None:
        if "stage" not in event:
            tagged = {"stage": stage, **event}
        else:
            tagged = event
        base(tagged)

    return sink


def run_scaled_react(
    *,
    task: PublicTask,
    model: ModelAdapter,
    tools: ToolRegistry,
    agent_config: ReActAgentConfig,
    context_profile: object | None = None,
    context_learning_report: object | None = None,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> ScaledRunResult:
    """Run two ReAct agents with different prompts, then reconcile."""

    agent_a = ReActAgent(
        model=model,
        tools=tools,
        config=agent_config,
        system_prompt=REACT_SYSTEM_PROMPT,
        event_sink=_wrap_event_sink(event_sink, "scaled_a"),
    )
    if event_sink is not None:
        event_sink({"type": "scaled_candidate_start", "candidate": "A", "task_id": task.task_id})
    result_a = agent_a.run(
        task,
        context_learning_report=context_learning_report,
        context_profile=context_profile,
    )
    if event_sink is not None:
        event_sink(
            {
                "type": "scaled_candidate_done",
                "candidate": "A",
                "task_id": task.task_id,
                "has_answer": result_a.answer is not None,
                "step_count": len(result_a.steps),
                "failure_reason": result_a.failure_reason,
            }
        )

    agent_b = ReActAgent(
        model=model,
        tools=tools,
        config=agent_config,
        system_prompt=DC_REACT_SYSTEM_PROMPT,
        event_sink=_wrap_event_sink(event_sink, "scaled_b"),
    )
    if event_sink is not None:
        event_sink({"type": "scaled_candidate_start", "candidate": "B", "task_id": task.task_id})
    result_b = agent_b.run(
        task,
        context_learning_report=context_learning_report,
        context_profile=context_profile,
    )
    if event_sink is not None:
        event_sink(
            {
                "type": "scaled_candidate_done",
                "candidate": "B",
                "task_id": task.task_id,
                "has_answer": result_b.answer is not None,
                "step_count": len(result_b.steps),
                "failure_reason": result_b.failure_reason,
            }
        )

    chosen, chooser, arbitration_raw = _select_candidate(
        task=task,
        result_a=result_a,
        result_b=result_b,
        model=model,
        event_sink=event_sink,
    )
    return ScaledRunResult(
        chosen=chosen,
        chooser=chooser,
        arbitration_raw=arbitration_raw,
        candidate_a=result_a,
        candidate_b=result_b,
    )


def _select_candidate(
    *,
    task: PublicTask,
    result_a: AgentRunResult,
    result_b: AgentRunResult,
    model: ModelAdapter,
    event_sink: Callable[[dict[str, Any]], None] | None,
) -> tuple[AgentRunResult, str, str | None]:
    has_a = result_a.answer is not None
    has_b = result_b.answer is not None

    if has_a and not has_b:
        _emit_decision(event_sink, task, "a_only", None, result_a, result_b)
        return result_a, "a_only", None
    if has_b and not has_a:
        _emit_decision(event_sink, task, "b_only", None, result_a, result_b)
        return result_b, "b_only", None
    if not has_a and not has_b:
        # Neither produced an answer; keep whichever made more progress.
        if len(result_b.steps) > len(result_a.steps):
            _emit_decision(event_sink, task, "fallback_b", None, result_a, result_b)
            return result_b, "fallback_b", None
        _emit_decision(event_sink, task, "fallback_a", None, result_a, result_b)
        return result_a, "fallback_a", None

    sig_a = _answer_signature(result_a.answer)
    sig_b = _answer_signature(result_b.answer)
    if sig_a is not None and sig_a == sig_b:
        _emit_decision(event_sink, task, "consensus", None, result_a, result_b)
        return result_a, "consensus", None

    choice, raw_response = _arbitrate(
        task=task, candidate_a=result_a, candidate_b=result_b, model=model
    )
    if choice == "A":
        chosen = result_a
        chooser = "arbitration_a"
    elif choice == "B":
        chosen = result_b
        chooser = "arbitration_b"
    elif choice == "TIE":
        chosen = result_a
        chooser = "arbitration_tie"
    else:
        chosen = result_a
        chooser = "arbitration_error_fallback_a"
    _emit_decision(event_sink, task, chooser, raw_response, result_a, result_b)
    return chosen, chooser, raw_response


def _emit_decision(
    event_sink: Callable[[dict[str, Any]], None] | None,
    task: PublicTask,
    chooser: str,
    arbitration_raw: str | None,
    result_a: AgentRunResult,
    result_b: AgentRunResult,
) -> None:
    if event_sink is None:
        return
    event: dict[str, Any] = {
        "type": "scaled_decision",
        "task_id": task.task_id,
        "chooser": chooser,
        "a_has_answer": result_a.answer is not None,
        "b_has_answer": result_b.answer is not None,
        "a_signature_hash": _hash_signature(result_a.answer),
        "b_signature_hash": _hash_signature(result_b.answer),
    }
    if arbitration_raw is not None:
        event["arbitration_raw"] = arbitration_raw
    event_sink(event)


def _hash_signature(answer: AnswerTable | None) -> str | None:
    sig = _answer_signature(answer)
    if sig is None:
        return None
    return json.dumps(sig, ensure_ascii=False)[:80]
