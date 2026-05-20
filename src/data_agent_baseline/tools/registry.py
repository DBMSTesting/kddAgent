from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.tools.filesystem import (
    inspect_markdown_outline,
    list_context_tree,
    read_csv_preview,
    read_doc_preview,
    read_json_preview,
    read_markdown_section,
    resolve_context_path,
)
from data_agent_baseline.tools.python_exec import execute_python_code
from data_agent_baseline.tools.sqlite import execute_read_only_sql, inspect_sqlite_schema

EXECUTE_PYTHON_TIMEOUT_SECONDS = 30


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ok: bool
    content: dict[str, Any]
    is_terminal: bool = False
    answer: AnswerTable | None = None


ToolHandler = Callable[[PublicTask, dict[str, Any]], ToolExecutionResult]


def _list_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_depth = int(action_input.get("max_depth", 4))
    return ToolExecutionResult(ok=True, content=list_context_tree(task, max_depth=max_depth))


def _read_csv(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_rows = int(action_input.get("max_rows", 4))
    return ToolExecutionResult(ok=True, content=read_csv_preview(task, path, max_rows=max_rows))


def _read_json(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 1000))
    return ToolExecutionResult(ok=True, content=read_json_preview(task, path, max_chars=max_chars))


def _read_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_doc_preview(task, path, max_chars=max_chars))


def _inspect_markdown_outline(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    return ToolExecutionResult(ok=True, content=inspect_markdown_outline(task, path))


def _read_markdown_section(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    heading_line = int(action_input["heading_line"])
    max_chars = int(action_input.get("max_chars", 8000))
    return ToolExecutionResult(
        ok=True,
        content=read_markdown_section(task, path, heading_line=heading_line, max_chars=max_chars),
    )


def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))


_EMPTY_RESULT_HINT = (
    "Empty result (0 rows). Common causes you should check NOW before trusting this: "
    "(1) JOIN key type mismatch — verify with `SELECT typeof(col) FROM A LIMIT 1` on both sides; "
    "(2) leading/trailing whitespace in text keys — try `TRIM(col)`; "
    "(3) case sensitivity — try `LOWER(col)` on both sides; "
    "(4) NULL values silently dropping rows in WHERE — check `SELECT COUNT(*), COUNT(col), SUM(col IS NULL) FROM ...`; "
    "(5) the filter value is a synonym, not the exact stored cell value — re-run with `SELECT DISTINCT col FROM table LIMIT 20` to see real values; "
    "(6) the parent table's row count vs the join result — if parent has rows but join is empty, the JOIN itself is broken. "
    "Do NOT submit answer=0 / answer=[] based on this empty result without first running at least one of these diagnostic queries."
)


def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    content = execute_read_only_sql(path, sql, limit=limit)
    # Annotate empty SELECT results with a debugging checklist so the agent does
    # not silently accept empty results from a broken JOIN/filter.
    if isinstance(content, dict):
        rows = content.get("rows")
        is_select = sql.lstrip().lower().startswith(("select", "with"))
        if is_select and isinstance(rows, list) and not rows:
            content = dict(content)
            content["empty_result_hint"] = _EMPTY_RESULT_HINT
    return ToolExecutionResult(ok=True, content=content)


def _execute_python(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    code = str(action_input["code"])
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


_LIST_QUESTION_RE = re.compile(
    r"\b(list|please list|what are the|which|name the|name all|name every|find all|"
    r"identify all|enumerate|show all|tell me which)\b",
    re.IGNORECASE,
)
_RATIO_QUESTION_RE = re.compile(
    r"how many times\b.*\b(more|greater|larger|higher|bigger|less|smaller|lower|fewer)\b",
    re.IGNORECASE | re.DOTALL,
)


_NULL_CELL_VALUES = {"", "null", "none", "nan", "nat", "<na>", "na"}


def _is_null_cell(cell: Any) -> bool:
    if cell is None:
        return True
    if isinstance(cell, float):
        # NaN check
        return cell != cell
    if isinstance(cell, str):
        return cell.strip().lower() in _NULL_CELL_VALUES
    return False


def _is_all_null_row(row: list[Any]) -> bool:
    return all(_is_null_cell(cell) for cell in row)


def _canonical_row_key(row: list[Any]) -> tuple[str, ...]:
    """Stable string repr for dedup (matches scoring normalization style)."""
    out: list[str] = []
    for cell in row:
        if _is_null_cell(cell):
            out.append("")
        elif isinstance(cell, float) and cell.is_integer():
            # Treat 4.0 and 4 as the same row when deduping
            out.append(str(int(cell)))
        else:
            out.append(str(cell).strip())
    return tuple(out)


def _post_process_rows(rows: list[list[Any]]) -> tuple[list[list[Any]], dict[str, int]]:
    """Drop fully-NULL rows and deduplicate exact-duplicate rows.

    Returns (cleaned_rows, stats).
    """
    seen: set[tuple[str, ...]] = set()
    cleaned: list[list[Any]] = []
    null_dropped = 0
    dup_dropped = 0
    for row in rows:
        if _is_all_null_row(row):
            null_dropped += 1
            continue
        key = _canonical_row_key(row)
        if key in seen:
            dup_dropped += 1
            continue
        seen.add(key)
        cleaned.append(row)
    stats = {"null_rows_dropped": null_dropped, "duplicate_rows_dropped": dup_dropped}
    return cleaned, stats


def _looks_like_count_value(rows: list[list[Any]]) -> bool:
    """Single integer-valued cell, suggesting the agent answered with a count."""
    if len(rows) != 1 or len(rows[0]) != 1:
        return False
    cell = rows[0][0]
    if isinstance(cell, bool):
        return False
    if isinstance(cell, int):
        return True
    if isinstance(cell, float):
        return cell.is_integer()
    if isinstance(cell, str):
        text = cell.strip()
        if not text:
            return False
        try:
            number = float(text)
        except ValueError:
            return False
        return number == int(number)
    return False


def _answer(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    columns = action_input.get("columns")
    rows = action_input.get("rows")
    if not isinstance(columns, list) or not columns or not all(isinstance(item, str) for item in columns):
        raise ValueError("answer.columns must be a non-empty list of strings.")
    if not isinstance(rows, list):
        raise ValueError("answer.rows must be a list.")

    normalized_rows: list[list[Any]] = []
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("Each answer row must be a list.")
        if len(row) != len(columns):
            raise ValueError("Each answer row must match the number of columns.")
        normalized_rows.append(list(row))

    question = task.question or ""
    confirmed = bool(action_input.get("override_validation"))

    if not confirmed:
        if not normalized_rows and _LIST_QUESTION_RE.search(question):
            return ToolExecutionResult(
                ok=False,
                content={
                    "error": "validation_failed",
                    "reason": (
                        "The question asks you to LIST entities, but your answer has zero rows. "
                        "An empty result is almost certainly wrong here. Re-investigate the data "
                        "(check alternate tables, fuzzy filter values, broader date ranges, the "
                        "knowledge.md notes, or value hints) and try again. If after a real "
                        "re-investigation you are certain the answer is empty, call `answer` again "
                        "with `override_validation: true` to bypass this check."
                    ),
                    "rule": "empty_rows_on_list_question",
                },
            )

        if (
            _RATIO_QUESTION_RE.search(question)
            and _looks_like_count_value(normalized_rows)
        ):
            cell = normalized_rows[0][0]
            return ToolExecutionResult(
                ok=False,
                content={
                    "error": "validation_failed",
                    "reason": (
                        f"The question asks 'how many times … more/greater than …', which is a "
                        f"RATIO (e.g. 2.73 = A/B), not a count. Your answer cell is `{cell}`, "
                        "which looks like a count. Compute the two quantities A and B separately, "
                        "print both, and return A/B as a real number. If you really intend a count, "
                        "call `answer` again with `override_validation: true`."
                    ),
                    "rule": "ratio_question_returned_count",
                },
            )

    cleaned_rows, cleanup_stats = _post_process_rows(normalized_rows)

    answer = AnswerTable(columns=list(columns), rows=cleaned_rows)
    content: dict[str, Any] = {
        "status": "submitted",
        "column_count": len(columns),
        "row_count": len(cleaned_rows),
    }
    if cleanup_stats["null_rows_dropped"] or cleanup_stats["duplicate_rows_dropped"]:
        content["post_processing"] = cleanup_stats
        content["row_count_before_cleanup"] = len(normalized_rows)
    return ToolExecutionResult(
        ok=True,
        content=content,
        is_terminal=True,
        answer=answer,
    )


@dataclass(slots=True)
class ToolRegistry:
    specs: dict[str, ToolSpec]
    handlers: dict[str, ToolHandler]

    def describe_for_prompt(self) -> str:
        lines = []
        for name in sorted(self.specs):
            spec = self.specs[name]
            lines.append(f"- {spec.name}: {spec.description}")
            lines.append(f"  parameters: {spec.parameters}")
        return "\n".join(lines)

    def describe_for_openai_tools(self, *, exclude: set[str] | None = None) -> list[dict[str, Any]]:
        excluded = exclude or set()
        tools = []
        for name in sorted(self.specs):
            if name in excluded:
                continue
            spec = self.specs[name]
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        return tools

    def execute(self, task: PublicTask, action: str, action_input: dict[str, Any]) -> ToolExecutionResult:
        if action not in self.handlers:
            raise KeyError(f"Unknown tool: {action}")
        return self.handlers[action](task, action_input)


def create_default_tool_registry() -> ToolRegistry:
    specs = {
        "answer": ToolSpec(
            name="answer",
            description=(
                "Submit the final answer table. This is the only valid terminating action. "
                "The tool will reject empty answers to 'list/which' questions and integer "
                "answers to 'how many times more than' (ratio) questions unless "
                "`override_validation: true` is set after a deliberate re-check."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {},
                        },
                    },
                    "override_validation": {
                        "type": "boolean",
                        "description": (
                            "Set true only after re-investigating to confirm that an empty "
                            "result or an integer ratio answer is genuinely correct."
                        ),
                    },
                },
                "required": ["columns", "rows"],
                "additionalProperties": False,
            },
        ),
        "execute_context_sql": ToolSpec(
            name="execute_context_sql",
            description="Run a read-only SQL query against a sqlite/db file inside context.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a sqlite/db file."},
                    "sql": {"type": "string", "description": "Read-only SQL query to execute."},
                    "limit": {"type": "integer", "default": 200, "minimum": 1},
                },
                "required": ["path", "sql"],
                "additionalProperties": False,
            },
        ),
        "execute_python": ToolSpec(
            name="execute_python",
            description=(
                "Execute arbitrary Python code with the task context directory as the "
                "working directory. When opening markdown, txt, CSV, or JSON files in Python, "
                "use encoding='utf-8'. "
                "The tool returns the code's captured stdout as `output`. "
                f"The execution timeout is fixed at {EXECUTE_PYTHON_TIMEOUT_SECONDS} seconds."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute with the task context directory as cwd.",
                    },
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        ),
        "inspect_sqlite_schema": ToolSpec(
            name="inspect_sqlite_schema",
            description="Inspect tables and columns in a sqlite/db file inside context.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a sqlite/db file."},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        "read_markdown_outline": ToolSpec(
            name="read_markdown_outline",
            description=(
                "Read a Markdown (.md) document outline by returning all headings with line numbers. "
                "Use this first for Markdown files, especially long knowledge or doc files, before reading sections."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a Markdown file."},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        "list_context": ToolSpec(
            name="list_context",
            description="List files and directories available under context.",
            parameters={
                "type": "object",
                "properties": {
                    "max_depth": {"type": "integer", "default": 4, "minimum": 1},
                },
                "additionalProperties": False,
            },
        ),
        "read_csv": ToolSpec(
            name="read_csv",
            description=(
                "Read only a small preview of a CSV file inside context. This is for learning "
                "columns and sample value formats, not for proving final query results."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a CSV file."},
                    "max_rows": {"type": "integer", "default": 4, "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        "read_doc": ToolSpec(
            name="read_doc",
            description=(
                "Read a non-Markdown text-like document inside context"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a text-like document."},
                    "max_chars": {"type": "integer", "default": 4000, "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        "read_markdown_section": ToolSpec(
            name="read_markdown_section",
            description=(
                "Read one section of a Markdown document, starting at a heading line returned by "
                "read_markdown_outline and ending before the next heading of the same or higher level. "
                "Use this for Markdown (.md) files after choosing the relevant heading."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a Markdown file."},
                    "heading_line": {
                        "type": "integer",
                        "description": "Line number of the Markdown heading to read.",
                        "minimum": 1,
                    },
                    "max_chars": {"type": "integer", "default": 8000, "minimum": 1},
                },
                "required": ["path", "heading_line"],
                "additionalProperties": False,
            },
        ),
        "read_json": ToolSpec(
            name="read_json",
            description="Read a preview of a JSON file inside context.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a JSON file."},
                    "max_chars": {"type": "integer", "default": 1000, "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
    }
    handlers = {
        "answer": _answer,
        "execute_context_sql": _execute_context_sql,
        "execute_python": _execute_python,
        "inspect_sqlite_schema": _inspect_sqlite_schema,
        "list_context": _list_context,
        "read_csv": _read_csv,
        "read_doc": _read_doc,
        "read_json": _read_json,
        "read_markdown_outline": _inspect_markdown_outline,
        "read_markdown_section": _read_markdown_section,
    }
    return ToolRegistry(specs=specs, handlers=handlers)
