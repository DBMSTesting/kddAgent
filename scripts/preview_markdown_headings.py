from __future__ import annotations

import argparse
import re
from pathlib import Path


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def extract_headings(path: Path) -> list[tuple[int, int, str]]:
    headings: list[tuple[int, int, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            match = HEADING_RE.match(line.rstrip("\n"))
            if match is None:
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            headings.append((line_number, level, title))
    return headings


def render_headings(headings: list[tuple[int, int, str]]) -> str:
    if not headings:
        return "(no markdown headings found)"
    lines = []
    for line_number, level, title in headings:
        indent = "  " * (level - 1)
        lines.append(f"L{line_number}: {indent}{'#' * level} {title}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview markdown heading outline with line numbers.")
    parser.add_argument("path", type=Path, help="Markdown file path.")
    args = parser.parse_args()

    path = args.path.resolve()
    headings = extract_headings(path)
    print(f"path: {path}")
    print(f"heading_count: {len(headings)}")
    print("")
    print(render_headings(headings))


if __name__ == "__main__":
    main()
