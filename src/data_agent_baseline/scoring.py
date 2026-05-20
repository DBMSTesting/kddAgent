from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path


DEFAULT_REDUNDANCY_PENALTY = Decimal("0.1")
NULL_TOKENS = {"", "null", "none", "nan", "nat", "<na>"}
NUMERIC_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
DATE_PATTERN = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")


def _normalize_cell(value: str) -> str:
    text = value.strip().replace("\r", "").replace("\n", "")
    if text.lower() in NULL_TOKENS:
        return ""

    if NUMERIC_PATTERN.fullmatch(text):
        try:
            decimal_value = Decimal(text).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return format(decimal_value, ".2f")
        except InvalidOperation:
            pass

    date_match = DATE_PATTERN.fullmatch(text)
    if date_match is not None:
        year, month, day = (int(part) for part in date_match.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            pass

    parsed_datetime = _parse_datetime(text)
    if parsed_datetime is not None:
        dt_value, had_timezone = parsed_datetime
        if had_timezone:
            return dt_value.astimezone(UTC).isoformat().replace("+00:00", "Z")
        return dt_value.isoformat()

    return text


def _parse_datetime(text: str) -> tuple[datetime, bool] | None:
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    try:
        dt_value = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return dt_value, dt_value.tzinfo is not None


def _join_name_parts(left: str, right: str) -> str:
    return " ".join(part for part in (left, right) if part).strip()


@dataclass(frozen=True, slots=True)
class TableData:
    columns: list[str]
    rows: list[list[str]]

    @property
    def normalized_rows(self) -> list[list[str]]:
        return [[_normalize_cell(cell) for cell in row] for row in self.rows]

    @property
    def column_signatures(self) -> list[tuple[str, ...]]:
        normalized_rows = self.normalized_rows
        if not self.columns:
            return []
        return [
            tuple(sorted(row[index] for row in normalized_rows))
            for index in range(len(self.columns))
        ]

    @property
    def combined_pair_signatures(self) -> dict[tuple[int, int], tuple[str, ...]]:
        normalized_rows = self.normalized_rows
        pair_signatures: dict[tuple[int, int], tuple[str, ...]] = {}
        for left_index in range(len(self.columns)):
            for right_index in range(len(self.columns)):
                if left_index == right_index:
                    continue
                pair_signatures[(left_index, right_index)] = tuple(
                    sorted(
                        _join_name_parts(row[left_index], row[right_index])
                        for row in normalized_rows
                    )
                )
        return pair_signatures


@dataclass(frozen=True, slots=True)
class MatchResult:
    matched_gold_columns: int
    matched_prediction_columns: int


@dataclass(frozen=True, slots=True)
class TaskScore:
    task_id: str
    score: float
    recall: float
    matched_gold_columns: int
    matched_prediction_columns: int
    gold_columns: int
    predicted_columns: int
    extra_columns: int
    reason: str
    prediction_path: str | None
    gold_path: str

    @property
    def matched(self) -> bool:
        return self.matched_gold_columns == self.gold_columns and self.gold_columns > 0

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["matched"] = self.matched
        return payload


@dataclass(frozen=True, slots=True)
class RunScoreSummary:
    run_dir: str
    gold_dir: str
    task_count: int
    average_score: float
    fully_matched_task_count: int
    tasks: list[TaskScore]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_dir": self.run_dir,
            "gold_dir": self.gold_dir,
            "task_count": self.task_count,
            "average_score": self.average_score,
            "fully_matched_task_count": self.fully_matched_task_count,
            "tasks": [task.to_dict() for task in self.tasks],
        }


def load_csv_table(path: Path) -> TableData:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = list(csv.reader(handle))
    if not reader:
        return TableData(columns=[], rows=[])
    header = list(reader[0])
    rows = [list(row) for row in reader[1:]]
    normalized_rows = [_normalize_row(row, len(header)) for row in rows]
    return TableData(columns=header, rows=normalized_rows)


def _normalize_row(row: list[str], width: int) -> list[str]:
    if len(row) < width:
        return row + [""] * (width - len(row))
    if len(row) > width:
        return row[:width]
    return row


def _best_match(gold: TableData, prediction: TableData) -> MatchResult:
    gold_signatures = gold.column_signatures
    prediction_signatures = prediction.column_signatures
    gold_pairs = gold.combined_pair_signatures
    prediction_pairs = prediction.combined_pair_signatures
    gold_count = len(gold_signatures)
    prediction_count = len(prediction_signatures)

    @lru_cache(maxsize=None)
    def search(used_gold_mask: int, used_prediction_mask: int) -> MatchResult:
        best = MatchResult(matched_gold_columns=0, matched_prediction_columns=0)

        for gold_index in range(gold_count):
            if used_gold_mask & (1 << gold_index):
                continue

            gold_signature = gold_signatures[gold_index]

            for prediction_index in range(prediction_count):
                if used_prediction_mask & (1 << prediction_index):
                    continue
                if prediction_signatures[prediction_index] != gold_signature:
                    continue
                candidate = search(
                    used_gold_mask | (1 << gold_index),
                    used_prediction_mask | (1 << prediction_index),
                )
                best = _pick_better(
                    best,
                    MatchResult(
                        matched_gold_columns=candidate.matched_gold_columns + 1,
                        matched_prediction_columns=candidate.matched_prediction_columns + 1,
                    ),
                )

            for left_index in range(prediction_count):
                if used_prediction_mask & (1 << left_index):
                    continue
                for right_index in range(prediction_count):
                    if left_index == right_index or used_prediction_mask & (1 << right_index):
                        continue
                    if prediction_pairs[(left_index, right_index)] != gold_signature:
                        continue
                    candidate = search(
                        used_gold_mask | (1 << gold_index),
                        used_prediction_mask | (1 << left_index) | (1 << right_index),
                    )
                    best = _pick_better(
                        best,
                        MatchResult(
                            matched_gold_columns=candidate.matched_gold_columns + 1,
                            matched_prediction_columns=candidate.matched_prediction_columns + 2,
                        ),
                    )

            for other_gold_index in range(gold_count):
                if other_gold_index == gold_index or used_gold_mask & (1 << other_gold_index):
                    continue
                combined_signature = gold_pairs[(gold_index, other_gold_index)]
                for prediction_index in range(prediction_count):
                    if used_prediction_mask & (1 << prediction_index):
                        continue
                    if prediction_signatures[prediction_index] != combined_signature:
                        continue
                    candidate = search(
                        used_gold_mask | (1 << gold_index) | (1 << other_gold_index),
                        used_prediction_mask | (1 << prediction_index),
                    )
                    best = _pick_better(
                        best,
                        MatchResult(
                            matched_gold_columns=candidate.matched_gold_columns + 2,
                            matched_prediction_columns=candidate.matched_prediction_columns + 1,
                        ),
                    )

            break

        return best

    return search(0, 0)


def _pick_better(current: MatchResult, candidate: MatchResult) -> MatchResult:
    if candidate.matched_gold_columns > current.matched_gold_columns:
        return candidate
    if candidate.matched_gold_columns == current.matched_gold_columns and (
        candidate.matched_prediction_columns > current.matched_prediction_columns
    ):
        return candidate
    return current


def score_prediction_table(
    prediction: TableData,
    gold: TableData,
    *,
    redundancy_penalty: Decimal = DEFAULT_REDUNDANCY_PENALTY,
) -> TaskScore:
    gold_columns = len(gold.columns)
    predicted_columns = len(prediction.columns)
    match_result = _best_match(gold, prediction)
    matched_gold_columns = match_result.matched_gold_columns
    matched_prediction_columns = match_result.matched_prediction_columns
    extra_columns = max(predicted_columns - matched_prediction_columns, 0)

    recall = Decimal("0")
    if gold_columns > 0:
        recall = Decimal(matched_gold_columns) / Decimal(gold_columns)

    redundancy = Decimal("0")
    if predicted_columns > 0:
        redundancy = Decimal(extra_columns) / Decimal(predicted_columns)

    final_score = max(Decimal("0"), recall - (redundancy_penalty * redundancy))
    reason = "all gold columns matched" if matched_gold_columns == gold_columns else "partial column coverage"

    return TaskScore(
        task_id="",
        score=float(final_score),
        recall=float(recall),
        matched_gold_columns=matched_gold_columns,
        matched_prediction_columns=matched_prediction_columns,
        gold_columns=gold_columns,
        predicted_columns=predicted_columns,
        extra_columns=extra_columns,
        reason=reason,
        prediction_path=None,
        gold_path="",
    )


def score_task(
    task_id: str,
    prediction_path: Path | None,
    gold_path: Path,
    *,
    redundancy_penalty: Decimal = DEFAULT_REDUNDANCY_PENALTY,
) -> TaskScore:
    if not gold_path.exists():
        raise FileNotFoundError(f"Missing gold file for {task_id}: {gold_path}")
    gold_table = load_csv_table(gold_path)

    if prediction_path is None or not prediction_path.exists():
        return TaskScore(
            task_id=task_id,
            score=0.0,
            recall=0.0,
            matched_gold_columns=0,
            matched_prediction_columns=0,
            gold_columns=len(gold_table.columns),
            predicted_columns=0,
            extra_columns=0,
            reason="missing prediction.csv",
            prediction_path=str(prediction_path) if prediction_path is not None else None,
            gold_path=str(gold_path),
        )

    scored = score_prediction_table(
        load_csv_table(prediction_path),
        gold_table,
        redundancy_penalty=redundancy_penalty,
    )
    return TaskScore(
        task_id=task_id,
        score=scored.score,
        recall=scored.recall,
        matched_gold_columns=scored.matched_gold_columns,
        matched_prediction_columns=scored.matched_prediction_columns,
        gold_columns=scored.gold_columns,
        predicted_columns=scored.predicted_columns,
        extra_columns=scored.extra_columns,
        reason=scored.reason,
        prediction_path=str(prediction_path),
        gold_path=str(gold_path),
    )


def discover_run_task_ids(run_dir: Path) -> list[str]:
    return sorted(path.name for path in run_dir.iterdir() if path.is_dir() and path.name.startswith("task_"))


def score_run(
    run_dir: Path,
    gold_root: Path,
    *,
    redundancy_penalty: Decimal = DEFAULT_REDUNDANCY_PENALTY,
) -> RunScoreSummary:
    task_ids = discover_run_task_ids(run_dir)
    task_scores = [
        score_task(
            task_id=task_id,
            prediction_path=run_dir / task_id / "prediction.csv",
            gold_path=gold_root / task_id / "gold.csv",
            redundancy_penalty=redundancy_penalty,
        )
        for task_id in task_ids
    ]
    task_count = len(task_scores)
    average_score = sum(task.score for task in task_scores) / task_count if task_count else 0.0
    fully_matched_task_count = sum(1 for task in task_scores if task.matched)
    return RunScoreSummary(
        run_dir=str(run_dir),
        gold_dir=str(gold_root),
        task_count=task_count,
        average_score=average_score,
        fully_matched_task_count=fully_matched_task_count,
        tasks=task_scores,
    )


def write_score_summary(path: Path, summary: RunScoreSummary) -> None:
    path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
