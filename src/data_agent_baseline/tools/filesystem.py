from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from data_agent_baseline.benchmark.schema import PublicTask


MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def resolve_context_path(task: PublicTask, relative_path: str) -> Path:
    candidate = (task.context_dir / relative_path).resolve()
    context_root = task.context_dir.resolve()
    if context_root not in candidate.parents and candidate != context_root:
        raise ValueError(f"Path escapes context dir: {relative_path}")
    if not candidate.exists():
        raise FileNotFoundError(f"Missing context asset: {relative_path}")
    return candidate


def list_context_tree(task: PublicTask, *, max_depth: int = 4) -> dict[str, object]:
    entries: list[dict[str, object]] = []

    def walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        for child in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name)):
            rel_path = child.relative_to(task.context_dir).as_posix()
            entries.append(
                {
                    "path": rel_path,
                    "kind": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
            if child.is_dir():
                walk(child, depth + 1)

    walk(task.context_dir, 1)
    return {
        "root": str(task.context_dir),
        "entries": entries,
    }


def read_csv_preview(task: PublicTask, relative_path: str, *, max_rows: int = 4) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows:
        return {
            "path": relative_path,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    header = rows[0]
    data_rows = rows[1:]
    return {
        "path": relative_path,
        "columns": header,
        "rows": data_rows[:max_rows],
        "row_count": len(data_rows),
        "returned_row_count": min(len(data_rows), max_rows),
        "truncated": len(data_rows) > max_rows,
    }


def read_json_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    preview = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "path": relative_path,
        "preview": preview[:max_chars],
        "truncated": len(preview) > max_chars,
    }


def read_doc_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "path": relative_path,
        "preview": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


def inspect_markdown_outline(task: PublicTask, relative_path: str) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    headings = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            match = MARKDOWN_HEADING_RE.match(line.rstrip("\n"))
            if match is None:
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            headings.append(
                {
                    "line": line_number,
                    "outline": f"{'  ' * (level - 1)}{'#' * level} {title}",
                }
            )
    return {
        "path": relative_path,
        "headings": headings,
    }


def read_markdown_section(
    task: PublicTask,
    relative_path: str,
    *,
    heading_line: int,
    max_chars: int = 8000,
) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if heading_line < 1 or heading_line > len(lines):
        raise ValueError(f"heading_line must be between 1 and {len(lines)}.")

    start_index = heading_line - 1
    start_match = MARKDOWN_HEADING_RE.match(lines[start_index])
    if start_match is None:
        raise ValueError(f"Line {heading_line} is not a markdown heading.")

    start_level = len(start_match.group(1))
    end_index = len(lines)
    for index in range(start_index + 1, len(lines)):
        match = MARKDOWN_HEADING_RE.match(lines[index])
        if match is not None and len(match.group(1)) <= start_level:
            end_index = index
            break

    section_lines = lines[start_index:end_index]
    text = "\n".join(section_lines)
    return {
        "path": relative_path,
        "section_start_line": heading_line,
        "section_end_line": end_index,
        "content": text[:max_chars],
        "truncated": len(text) > max_chars,
    }
