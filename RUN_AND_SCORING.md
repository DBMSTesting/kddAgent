# Run and Scoring Guide

This document records the local startup flow, run output layout, and scoring rules for this starter kit.

## Start a Run

Install dependencies from the project root:

```bash
uv sync
```

Check that the configured dataset root exists and count the public tasks:

```bash
uv run dabench status --config configs/react_baseline.example.yaml
```

Set the model API key in an environment variable before running tasks. The example config reads
`agent.api_key` from `${DASHSCOPE_API_KEY}`.

PowerShell:

```powershell
$env:DASHSCOPE_API_KEY = "your_api_key"
```

Persist it for future PowerShell sessions:

```powershell
[Environment]::SetEnvironmentVariable("DASHSCOPE_API_KEY", "your_api_key", "User")
```

Inspect one task before running it:

```bash
uv run dabench inspect-task task_11 --config configs/react_baseline.example.yaml
```

Run one task:

```bash
uv run dabench run-task task_11 --config configs/react_baseline.example.yaml
```

Run the full public benchmark:

```bash
uv run dabench run-benchmark --config configs/react_baseline.example.yaml
```

Run only the first `N` public tasks for a quick smoke test:

```bash
uv run dabench run-benchmark --config configs/react_baseline.example.yaml --limit 3
```

## Run Artifacts

The run directory is `artifacts/runs/<run_id>/`.

If `run.run_id` is empty in the config, the runner creates a UTC timestamp run id. If
`run.run_id` is set, it must be a single directory name and must not already exist.

Each task writes its files under:

```text
artifacts/runs/<run_id>/<task_id>/
|-- trace.json
`-- prediction.csv
```

`run-benchmark` also writes:

```text
artifacts/runs/<run_id>/summary.json
```

## Score a Run

Score a run against the public gold answers:

```bash
uv run python scripts/score_run.py <run_id>
```

`<run_id>` can be either a run id under `artifacts/runs/` or a path to a run directory:

```bash
uv run python scripts/score_run.py 20260503T120000Z
uv run python scripts/score_run.py artifacts/runs/20260503T120000Z
```

Save a detailed JSON report:

```bash
uv run python scripts/score_run.py 20260503T120000Z --save-json artifacts/runs/20260503T120000Z/score.json
```

Use a custom gold directory:

```bash
uv run python scripts/score_run.py 20260503T120000Z --gold-root data/public/output
```

Change the redundancy penalty lambda:

```bash
uv run python scripts/score_run.py 20260503T120000Z --penalty 0.1
```

## Scoring Details

The scoring script compares each task's `prediction.csv` with
`data/public/output/<task_id>/gold.csv`.

- Column names are ignored.
- Row order is ignored by sorting values within each column.
- Duplicate columns are counted.
- Missing `prediction.csv` scores `0`.
- Empty strings and `null`, `none`, `nan`, `nat`, `<na>` are normalized to empty cells.
- Numeric cells are normalized to two decimal places using half-up rounding.
- Dates in `YYYY-M-D` or `YYYY-MM-DD` form are normalized to ISO dates.
- ISO datetimes are normalized; timezone-aware datetimes are converted to UTC with a `Z` suffix.
- A predicted column can match a gold column by exact normalized column values.
- Two predicted columns can match one gold column if joining the two predicted values with a space matches the gold column.
- One predicted column can match two gold columns if joining the two gold values with a space matches the predicted column.
- Extra predicted columns receive a redundancy penalty.

Per-task score:

```text
recall = matched_gold_columns / gold_columns
redundancy = extra_columns / predicted_columns
score = max(0, recall - penalty * redundancy)
```

The default penalty is `0.1`. The run score is the arithmetic mean of all discovered
`task_*` directories in the run directory.

## 中文说明

在项目根目录先安装依赖：

```powershell
uv sync
```

检查数据集和配置：

```powershell
uv run dabench status --config configs/react_baseline.example.yaml
```

查看单个任务：

```powershell
uv run dabench inspect-task task_11 --config configs/react_baseline.example.yaml
```

运行单个任务：

```powershell
uv run dabench run-task task_11 --config configs/react_baseline.example.yaml
```

运行全部公开任务：

```powershell
uv run dabench run-benchmark --config configs/react_baseline.example.yaml
```

只跑前几个任务做测试：

```powershell
uv run dabench run-benchmark --config configs/react_baseline.example.yaml --limit 3
```

运行产物位于 `artifacts/runs/<run_id>/`。每个任务目录下会生成 `trace.json` 和
`prediction.csv`，批量运行还会生成 `summary.json`。

评分：

```powershell
uv run python scripts/score_run.py <run_id>
```

也可以传完整路径：

```powershell
uv run python scripts/score_run.py artifacts/runs/<run_id>
```

保存详细评分结果：

```powershell
uv run python scripts/score_run.py <run_id> --save-json artifacts/runs/<run_id>/score.json
```

评分规则：列名不参与匹配，行顺序不参与匹配，重复列会计数；缺少 `prediction.csv`
得 `0` 分；空值、数字、日期和 ISO 时间会先规范化；多余预测列会按默认 `0.1`
的 penalty 扣分。单任务分数为：

```text
recall = matched_gold_columns / gold_columns
redundancy = extra_columns / predicted_columns
score = max(0, recall - penalty * redundancy)
```

整次运行的分数是 run 目录中所有 `task_*` 任务分数的平均值。



```
.\.venv\Scripts\python.exe scripts\run_recent_failed.py
```
