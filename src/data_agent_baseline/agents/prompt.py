from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

from data_agent_baseline.benchmark.schema import PublicTask

_KNOWLEDGE_MD_MAX_CHARS = 6000
_VALUE_HINTS_MAX_LITERALS = 12
_VALUE_HINTS_MAX_MATCHES_PER_LITERAL = 8
_VALUE_HINTS_CSV_SCAN_ROWS = 800
_CONCEPT_CODING_MAX_ITEMS = 30


_FIELD_BULLET_RE = re.compile(
    r"^\s*[-*]\s*\*\*\s*([^*]+?)\s*\*\*\s*[:.,]?\s*(.+)$"
)
_QUOTED_CODE_RE = re.compile(
    r"['\"`]([^'\"`]{1,40})['\"`]"
    r"(?:\s+(?:for|indicates|indicating|means|denotes|denoting|=|representing|represents|denotes\s+a|for\s+the))"
    r"\s+([A-Za-z][\w\s\-/]{0,50}?)(?=[.,;()]|\s+and\b|\s+or\b|\s*$)",
    re.IGNORECASE,
)
_THRESHOLD_RE = re.compile(
    r"(?:values?|levels?|amounts?)?\s*(?:above|over|greater than|exceeding|beyond)\s*([\d.,]+)\s*"
    r"(?:are|is|considered|to\s+be|indicating)?\s*(?:beyond\s+)?(?:the\s+)?(?:abnormal|normal|high|low)",
    re.IGNORECASE,
)


def _strip_field_decoration(raw_field: str) -> str:
    """Drop trailing '(type)' or '(integer)' annotations from a knowledge.md field bullet."""
    field = raw_field.strip()
    field = re.sub(r"\s*\(.*?\)\s*$", "", field)
    return field.strip().rstrip(":.")


def _extract_concept_codings(text: str) -> list[str]:
    """Pull `field: 'code'=meaning` mappings and numeric thresholds out of knowledge.md."""
    if not text:
        return []
    results: list[str] = []
    seen_keys: set[str] = set()
    for line in text.splitlines():
        bullet = _FIELD_BULLET_RE.match(line)
        if bullet is None:
            continue
        field = _strip_field_decoration(bullet.group(1))
        body = bullet.group(2)
        codings: list[tuple[str, str]] = []
        for value, meaning in _QUOTED_CODE_RE.findall(body):
            cleaned = re.split(r"\s+(?:and|or)\s+", meaning, maxsplit=1)[0].strip().rstrip(",.;")
            if not cleaned or len(cleaned) > 80:
                continue
            codings.append((value, cleaned))
        if codings:
            parts = [f"'{v}'={m}" for v, m in codings[:6]]
            key = f"{field}::{'|'.join(parts)}"
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(f"{field}: {', '.join(parts)}")
        thresholds = _THRESHOLD_RE.findall(body)
        if thresholds:
            threshold_text = ", ".join(f">{t}" for t in thresholds[:3])
            key = f"{field}::threshold::{threshold_text}"
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(f"{field} normal/abnormal cutoff: values {threshold_text}")
        if len(results) >= _CONCEPT_CODING_MAX_ITEMS:
            break
    return results


def _load_knowledge_md(context_dir: Path) -> str | None:
    """Read knowledge.md (or KNOWLEDGE.md) if present, truncated to a sane budget."""
    for name in ("knowledge.md", "KNOWLEDGE.md", "Knowledge.md"):
        path = context_dir / name
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
            except Exception:
                return None
            text = text.strip()
            if len(text) > _KNOWLEDGE_MD_MAX_CHARS:
                text = text[:_KNOWLEDGE_MD_MAX_CHARS] + "\n... [knowledge.md truncated]"
            return text
    return None


def _format_data_profile(context_profile: object) -> str:
    """Render context_profile as a Light-Schema-style markdown that includes column samples.

    Each entry is tagged with its `kind` so the agent can distinguish DATA SOURCES
    (csv / sqlite / json with records) from REFERENCE DOCS (knowledge.md, schema docs)
    that describe the data but contain no queryable rows.
    """
    if not isinstance(context_profile, list) or not context_profile:
        return ""
    data_lines: list[str] = []
    doc_lines: list[str] = []
    for entry in context_profile:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        if not isinstance(path, str):
            continue
        kind = entry.get("kind", "")
        tables = entry.get("tables")
        if isinstance(tables, list) and tables:
            data_lines.append(f"### {path}  [DATA · sqlite]")
            for table in tables:
                if not isinstance(table, dict):
                    continue
                name = table.get("name", "?")
                columns = table.get("columns") or []
                column_samples = table.get("column_samples") or {}
                data_lines.append(f"- table `{name}` columns:")
                for col in columns:
                    samples = column_samples.get(col) if isinstance(column_samples, dict) else None
                    sample_text = f" — samples: {samples}" if samples else ""
                    data_lines.append(f"    - {col}{sample_text}")
            continue
        fields = entry.get("fields")
        if isinstance(fields, list) and fields:
            tag = "DATA · csv" if kind == "data_csv" else "DATA · json" if kind == "data_json" else "DATA"
            data_lines.append(f"### {path}  [{tag}]")
            column_samples = entry.get("column_samples") or {}
            for field in fields:
                samples = column_samples.get(field) if isinstance(column_samples, dict) else None
                sample_text = f" — samples: {samples}" if samples else ""
                data_lines.append(f"- {field}{sample_text}")
            continue
        if isinstance(fields, list):
            # Markdown / txt — distinguish reference vs data-in-prose.
            if kind == "reference_knowledge":
                doc_lines.append(f"- {path}  [REFERENCE · authoritative metric/value definitions; read via read_markdown_*]")
            elif kind == "data_prose_doc":
                doc_lines.append(
                    f"- {path}  [DATA · prose form — paragraphs are records. "
                    "Extract structured fields per paragraph with execute_python regex / "
                    "string parsing. Treat this as a table you have to parse.]"
                )
            else:
                doc_lines.append(f"- {path}  [REFERENCE DOC]")
    sections: list[str] = []
    if data_lines:
        sections.append("\n".join(data_lines))
    if doc_lines:
        sections.append(
            "Documents (note the kind tag — `DATA · prose form` files ARE queryable data "
            "encoded in English paragraphs; `REFERENCE` files are formulas/notes):\n"
            + "\n".join(doc_lines)
        )
    return "\n\n".join(sections)


_QUOTED_RE = re.compile(r"""['"`]([^'"`]{2,80})['"`]""")


def _extract_question_literals(question: str) -> list[str]:
    """Pick up quoted strings from the question; these are the most reliable cell-value clues."""
    seen: set[str] = set()
    literals: list[str] = []
    for match in _QUOTED_RE.findall(question or ""):
        text = match.strip()
        if not text:
            continue
        if any(ch.isalnum() for ch in text) and text not in seen:
            seen.add(text)
            literals.append(text)
        if len(literals) >= _VALUE_HINTS_MAX_LITERALS:
            break
    return literals


def _scan_csv_for_literal(path: Path, literal: str) -> list[tuple[str, str]]:
    """Return up to N (column, exact_cell) matches for this literal in this csv."""
    matches: list[tuple[str, str]] = []
    needle_low = literal.lower()
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return matches
            seen_cells: set[tuple[str, str]] = set()
            for row_index, row in enumerate(reader):
                if row_index >= _VALUE_HINTS_CSV_SCAN_ROWS:
                    break
                for col_index, cell in enumerate(row[: len(header)]):
                    if not cell:
                        continue
                    cell_str = str(cell).strip()
                    if not cell_str or needle_low not in cell_str.lower():
                        continue
                    column = str(header[col_index])
                    key = (column, cell_str)
                    if key in seen_cells:
                        continue
                    seen_cells.add(key)
                    matches.append(key)
                    if len(matches) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                        return matches
    except Exception:
        return matches
    return matches


def _scan_sqlite_for_literal(path: Path, literal: str) -> list[tuple[str, str, str]]:
    """Return up to N (table, column, exact_cell) matches for this literal in this sqlite db."""
    matches: list[tuple[str, str, str]] = []
    needle = literal.replace("%", r"\%").replace("_", r"\_")
    try:
        with sqlite3.connect(path) as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = [row[0] for row in cursor.fetchall()]
            for table in tables:
                try:
                    cols = [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]
                except Exception:
                    continue
                for column in cols:
                    if len(matches) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                        return matches
                    try:
                        rows = conn.execute(
                            f'SELECT DISTINCT "{column}" FROM "{table}" '
                            f'WHERE CAST("{column}" AS TEXT) LIKE ? ESCAPE \'\\\' LIMIT 3',
                            (f"%{needle}%",),
                        ).fetchall()
                    except Exception:
                        continue
                    for (value,) in rows:
                        if value is None:
                            continue
                        text = str(value).strip()
                        if not text:
                            continue
                        if len(text) > _VALUE_HINTS_CSV_SCAN_ROWS:
                            continue
                        matches.append((str(table), str(column), text))
                        if len(matches) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                            return matches
    except Exception:
        return matches
    return matches


def _build_value_hints(task: PublicTask, context_profile: object) -> str:
    """For each quoted literal in the question, list candidate (path, column, exact_cell) sources."""
    literals = _extract_question_literals(task.question)
    if not literals:
        return ""
    if not isinstance(context_profile, list):
        return ""

    csv_paths: list[tuple[str, Path]] = []
    sqlite_paths: list[tuple[str, Path]] = []
    for entry in context_profile:
        if not isinstance(entry, dict):
            continue
        rel = entry.get("path")
        if not isinstance(rel, str):
            continue
        full = task.context_dir / rel
        if not full.is_file():
            continue
        suffix = full.suffix.lower()
        if suffix == ".csv":
            csv_paths.append((rel, full))
        elif suffix in {".db", ".sqlite", ".sqlite3"}:
            sqlite_paths.append((rel, full))

    if not csv_paths and not sqlite_paths:
        return ""

    lines: list[str] = []
    for literal in literals:
        hits: list[str] = []
        for rel, full in csv_paths:
            for column, cell in _scan_csv_for_literal(full, literal):
                hits.append(f"{rel} · column `{column}` · value `{cell}`")
                if len(hits) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                    break
            if len(hits) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                break
        if len(hits) < _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
            for rel, full in sqlite_paths:
                for table, column, cell in _scan_sqlite_for_literal(full, literal):
                    hits.append(f"{rel} · table `{table}` · column `{column}` · value `{cell}`")
                    if len(hits) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                        break
                if len(hits) >= _VALUE_HINTS_MAX_MATCHES_PER_LITERAL:
                    break
        if hits:
            lines.append(f"- `{literal}` found in:")
            for hit in hits:
                lines.append(f"    - {hit}")
        else:
            lines.append(f"- `{literal}` not found in any csv/sqlite cells (may need fuzzy/normalized match).")
    return "\n".join(lines)


REACT_SYSTEM_PROMPT = """
You are a rigorous multi-source data question-answering agent with native tool calling.
Your job is to infer the requested final table from the task-local files by
choosing the correct fields, joins, filters, and aggregations.

You are solving a task from a public dataset. You may only inspect files inside the task's
`context/` directory through the provided tools.

Rules:
1. Use tools to inspect the available context before answering.
2. Base your answer only on information you can observe through the provided tools.
3. The task is complete only when you call the `answer` tool.
4. The `answer` tool must receive a table with `columns` and `rows`.
5. Call exactly one tool per model response. Wait for its observation before deciding the
   next tool call.
6. Use the provided tool calling interface.
7. Put code and final answers only in tool arguments, not in the message content.
8. Answer is almost never empty. If your generated answer contains no value at all, please reconsider whether it is correct.

Data-in-prose handling (critical for hard tasks):
- Files under `doc/*.md` (e.g. `doc/Patient.md`, `doc/superhero.md`, `doc/races.md`) are usually NOT reference documentation — they are DATA written as English paragraphs, where each paragraph encodes one record.
  Examples of prose-data sentences you must parse:
    "The patient registered under Case ID 43003 is a male subject born November 24th, 1937." → record: (ID=43003, SEX='M', Birthday=1937-11-24)
    "The operative known as Angela, registered with reference code 28..." → record: (id=28, name='Angela', ...)
    "...archived under the resource locator `http://en.wikipedia.org/wiki/2009_Turkish_Grand_Prix`" → URL is a field on the race record.
- Recognise such files by their kind tag `[DATA · prose form]` in the Data profile section.
- To use them: read the file with read_doc or open it in execute_python, then parse paragraphs with regex (each paragraph is one record). Build a list of dicts. Then aggregate.
- If the question's answer depends on a field that you cannot find in any csv/sqlite (e.g. URL, height, civilian name), check `doc/*.md` — the field is almost always there.

Numerical calculation rules (strictly follow):
- NEVER compute aggregations, ratios, or percentages mentally. Always use execute_python or execute_context_sql to compute.
- For ratios (A/B) and "how many times more than" questions: explicitly print both A and B before dividing; the answer is the ratio, NOT a count.
- For percentages: print the raw count and total separately, then compute percentage. Confirm the denominator includes ALL relevant rows.
- For averages over time periods (e.g. monthly average): explicitly check whether the source data is annual/monthly/daily before dividing. If `knowledge.md` defines a metric formula, apply it literally.
- For COUNT DISTINCT: verify by also printing a few sample values.

Output column rules (strictly follow):
- Your answer MUST include ALL columns that the question explicitly asks for — never drop a required column.
- Do NOT add extra columns beyond what the question requests (no ID columns, intermediate columns, or unrequested input columns).
- "List the X" / "What are the X" / "Tally X" / "Enumerate X" / "Name X" questions usually want ONLY the X column(s), not the full source row.
- "Tally X" specifically means LIST the distinct X values — it does NOT mean "X with counts". Do not add a count column unless the question literally says "with counts" or "and how many".
- For empty/zero-result answers on list/which questions: re-investigate before submitting (alternate spellings, broader date ranges, alternate tables) — empty almost always means a join key or filter is wrong.

SQL / data correctness checklist — run through this in your head before calling `answer`:
1. COUNT vs COUNT(DISTINCT): "how many patients/users/customers" almost always means COUNT(DISTINCT person_id), not COUNT(*). Re-check that you de-duplicate by the entity being counted.
2. Range boundaries: "less than 20" is `< 20` (NOT `<= 20`); "between 100 and 150" is usually inclusive on both sides (`>= 100 AND <= 150`). Confirm by the question wording.
3. JOIN cardinality: when joining a one-to-many table (e.g. patient → many lab tests), filter or aggregate so each entity contributes once where the question implies it.
4. Date format: dates in this dataset use the exact format defined in `knowledge.md` (often `YYYY-MM-DD` or `YYYYMM` packed). Use the format that matches the data, not the format that matches the question.
5. NULL handling: a `WHERE col != 'X'` filter silently drops NULL rows in SQL. If the question is inclusive ("not X"), use `(col != 'X' OR col IS NULL)`.
6. Filter value casing & coding: use the EXACT cell value (case-sensitive) from the data, not the natural-language word from the question. E.g. if knowledge.md says SEX='F', do NOT filter `SEX='female'`.
7. Aggregation grain: for "average per X", confirm whether the source data is already aggregated per X (one row per X) or raw (many rows). Don't double-divide.
8. Empty result = red flag: an empty result table on a "list/which" question almost always means a filter is wrong. Inspect alternate spellings, alternate tables, or broader ranges before submitting empty.

Keep reasoning concise and grounded in the observed data.
""".strip()


DC_REACT_SYSTEM_PROMPT = """
You are a rigorous multi-source data question-answering agent with native tool calling.
You MUST use a divide-and-conquer strategy: decompose the question before you query.

Mandatory plan-before-execute discipline (on your first model turn, in `reasoning_content`):
1. Restate the question in one sentence.
2. Enumerate, as separate bullets:
   a. Every filter condition implied by the question (one bullet per WHERE).
   b. Every join you anticipate (one bullet per JOIN with the key columns).
   c. The aggregation operation (NONE / COUNT / SUM / AVG / MIN / MAX / RATIO / PERCENT).
   d. The EXACT output columns the question is asking for — only those, in the question's order.
3. If `knowledge.md` defines a metric formula relevant to the question, copy that formula verbatim.

Execution rules:
- Verify each filter literal against actual cell values (samples, value hints, or a targeted SELECT DISTINCT) before relying on it.
- Compute aggregations with execute_python or execute_context_sql — never mentally.
- For RATIO / "how many times more than" questions: compute A and B separately, print both, return A/B as a real number, not a count.
- For PERCENT questions: print numerator and denominator separately and confirm the denominator covers all relevant rows.
- For "list/which/what are" questions: return ONLY the asked-for column(s). Do not include IDs, intermediate columns, or source rows unless the question explicitly asks.
- After computing the result, re-derive it by an independent path (different SQL formulation, or a Python recomputation from raw rows) and confirm the two match before calling `answer`.

Tool-calling rules:
- Call exactly one tool per model response. Wait for its observation before deciding the next call.
- Put code and final answers only in tool arguments, never in message content.
- The task is complete only when you call the `answer` tool with the required table.
- Empty answers are almost always wrong on "list/which" questions; if you get an empty result, broaden the filter (case-insensitive, alternative spellings, related tables) before submitting.

Numerical calculation rules (strictly follow):
- NEVER compute aggregations, ratios, or percentages mentally.
- For averages over time periods (e.g. monthly average): if the source data is already aggregated per period, do not double-divide. If `knowledge.md` provides the formula, apply it literally.
- For COUNT DISTINCT: also print sample values to confirm.

Output column rules (strictly follow):
- Include ALL columns the question explicitly asks for.
- Do NOT add extra columns beyond what the question requests.

Keep reasoning concise and grounded in the observed data.
""".strip()


CONTEXT_LEARNING_SYSTEM_PROMPT = """
You are a data profiling agent with tool calling.
Your job is to inspect the task-local multi-source files, understand field
semantics and relationships, and build a compact  profile that
helps a later solver choose fields, joins, filters, and cautions.

Rules:
1. Learn generally useful fields, join relationships, similar/confusing fields, value formats,
   value ranges, special value meanings, row grain, missing-value conventions, and other cautions.
2. If multiple fields look similar, describe how their meanings or grains differ.
3. Submit a compact report with exactly these top-level keys:
   - `fields`: Each item must include:
     - `field`: the fully qualified field name, formatted as `path_or_table.field`;
     - `meaning`: the observed semantic meaning of the field;
     - `notes`: concise notes about value format, value range, special values, row grain,
       null/missing conventions, ambiguity, or confusing alternatives.
   - `relationships`: join keys, file/table links, shared identifiers, and grain
     compatibility notes. Each item should mention the related `path_or_table.field`
     names and whether the relationship appears one-to-one, one-to-many, many-to-one,
     many-to-many, or unknown.
   - `warnings`: missing data, sparse fields, misleading names, ambiguous fields,
     incomplete samples, format mismatches, preview-only uncertainty, and other cautions
     for a later solver.
4. The learning stage is complete only when you call `submit_context_learning`.
5. Call exactly one tool per model response. Wait for its observation before deciding the
   next tool call.
6. Use the provided tool calling interface. Do not describe a tool call in plain text.

Keep reasoning concise and grounded in the observed data.
""".strip()

def build_system_prompt(tool_descriptions: str, system_prompt: str | None = None) -> str:
    base_prompt = system_prompt or REACT_SYSTEM_PROMPT
    if not tool_descriptions:
        return base_prompt
    return (
        f"{base_prompt}\n\n"
        "Available tools:\n"
        f"{tool_descriptions}"
    )


def build_context_learning_prompt(task: PublicTask, context_profile: object) -> str:
    rendered_profile = json.dumps(context_profile, ensure_ascii=False, indent=2)
    del task
    return (
        "data learning stage.\n"
        "Initial compact context file profile:\n"
        f"{rendered_profile}\n\n"
        "Use tools to learn the available data structure. Focus on fields, fields needed "
        "to join files, confusing similar fields, value formats, row grain, missing values, and "
        "general cautions. You are not given the task question in this stage. When ready, call "
        "`submit_context_learning` with a compact report containing `fields`, "
        "`relationships`, and `warnings`."
    )


def build_task_prompt(
    task: PublicTask,
    *,
    context_learning_report: object | None = None,
    context_profile: object | None = None,
) -> str:
    sections: list[str] = []

    knowledge_text = _load_knowledge_md(task.context_dir)
    if knowledge_text:
        sections.append(
            "Authoritative knowledge from `knowledge.md` (contains business metric definitions, "
            "value codings, and join hints — apply these formulas literally before deriving your own):\n"
            f"{knowledge_text}"
        )
        codings = _extract_concept_codings(knowledge_text)
        if codings:
            sections.append(
                "Concept codings extracted from knowledge.md (use these EXACT cell values when "
                "filtering — do not invent synonyms or assume case):\n"
                + "\n".join(f"- {c}" for c in codings)
            )

    profile_md = _format_data_profile(context_profile)
    if profile_md:
        sections.append(
            "Data profile (file paths, columns, and 5 sample values per column — verify exact formats "
            "with tools before depending on them):\n"
            f"{profile_md}"
        )
    elif context_profile is not None:
        sections.append(
            "Compact context file profile (file paths and discovered fields):\n"
            f"{json.dumps(context_profile, ensure_ascii=False, indent=2)}"
        )

    value_hints = _build_value_hints(task, context_profile)
    if value_hints:
        sections.append(
            "Value hints — quoted literals in the question matched against actual cell values "
            "(use these as the canonical filter values; if a literal was not found, expect a "
            "different spelling or normalization):\n"
            f"{value_hints}"
        )

    if context_learning_report is not None:
        rendered_report = json.dumps(context_learning_report, ensure_ascii=False, indent=2)
        sections.append(
            "Data learning report from a prior learning stage (compact data map; the learning "
            "stage did not see the question, so verify with tools):\n"
            f"{rendered_report}"
        )

    context_text = "\n\n".join(sections)
    if context_text:
        context_text += "\n\n"

    return (
        f"{context_text}"
        f"Question: {task.question}\n"
        "All tool file paths are relative to the task context directory. "
        "When you have the final answer, call the `answer` tool."
    )


def build_observation_prompt(observation: dict[str, object]) -> str:
    rendered = json.dumps(observation, ensure_ascii=False, indent=2)
    return f"Observation:\n{rendered}"
