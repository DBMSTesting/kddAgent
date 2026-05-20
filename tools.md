# 项目工具说明与实现逻辑

本文总结当前项目中 ReAct agent 可调用工具的描述、参数格式和实际实现逻辑。相关代码主要位于：

- `src/data_agent_baseline/tools/registry.py`
- `src/data_agent_baseline/tools/filesystem.py`
- `src/data_agent_baseline/tools/sqlite.py`
- `src/data_agent_baseline/tools/python_exec.py`

## 1. 工具注册机制

所有默认工具都在 `create_default_tool_registry()` 中注册。

每个工具由 `ToolSpec` 描述：

```python
@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
```

字段含义：

- `name`：工具名称，模型输出 JSON 的 `action` 字段必须使用这个名称。
- `description`：工具用途，会被写入 system prompt 的 `Available tools` 部分。
- `input_schema`：工具参数示例，会提示模型如何填写 `action_input`。

工具执行结果统一封装为 `ToolExecutionResult`：

```python
@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ok: bool
    content: dict[str, Any]
    is_terminal: bool = False
    answer: AnswerTable | None = None
```

字段含义：

- `ok`：工具执行是否成功。
- `content`：返回给模型的 observation 内容。
- `is_terminal`：是否终止 agent 循环。
- `answer`：终止型工具提交的最终答案。

工具注册表 `ToolRegistry` 保存两张表：

- `specs`：工具名到 `ToolSpec` 的映射，用于生成 prompt。
- `handlers`：工具名到实际执行函数的映射，用于运行工具。

模型输出某个 `action` 后，系统通过：

```python
self.tools.execute(task, model_step.action, model_step.action_input)
```

查找并执行对应工具。如果工具名不存在，会抛出：

```text
Unknown tool: ...
```

该异常会被 ReAct runtime 捕获，并作为失败 observation 回传给模型。

## 2. 工具描述如何进入 Prompt

工具描述由 `ToolRegistry.describe_for_prompt()` 生成：

```python
def describe_for_prompt(self) -> str:
    lines = []
    for name in sorted(self.specs):
        spec = self.specs[name]
        lines.append(f"- {spec.name}: {spec.description}")
        lines.append(f"  input_schema: {spec.input_schema}")
    return "\n".join(lines)
```

生成格式类似：

```text
- read_csv: Read a preview of a CSV file inside context.
  input_schema: {'path': 'relative/path/to/file.csv', 'max_rows': 20}
```

这段文本会被 `build_system_prompt()` 拼进 system prompt 的 `Available tools:` 下面。

当前实现每一轮模型调用都会提供所有已注册工具的描述。

## 3. 路径安全逻辑

文件类工具和 SQLite 工具都会使用 `resolve_context_path()` 解析路径：

```python
def resolve_context_path(task: PublicTask, relative_path: str) -> Path:
    candidate = (task.context_dir / relative_path).resolve()
    context_root = task.context_dir.resolve()
    if context_root not in candidate.parents and candidate != context_root:
        raise ValueError(f"Path escapes context dir: {relative_path}")
    if not candidate.exists():
        raise FileNotFoundError(f"Missing context asset: {relative_path}")
    return candidate
```

它做两件事：

1. 防止路径逃逸任务的 `context/` 目录。
2. 检查目标文件是否存在。

因此模型传入的路径必须是相对于任务 `context/` 的路径，例如：

```text
csv/member.csv
json/posts.json
db/users.db
knowledge.md
```

如果路径不存在，会返回失败 observation：

```text
Missing context asset: ...
```

如果路径试图逃逸上下文目录，会返回：

```text
Path escapes context dir: ...
```

## 4. list_context

### Prompt 描述

```text
List files and directories available under context.
```

### input_schema

```python
{"max_depth": 4}
```

### 模型调用示例

```json
{"thought":"I should inspect the available files first.","action":"list_context","action_input":{"max_depth":4}}
```

### 实际执行函数

注册层函数：

```python
def _list_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_depth = int(action_input.get("max_depth", 4))
    return ToolExecutionResult(ok=True, content=list_context_tree(task, max_depth=max_depth))
```

底层函数：

```python
def list_context_tree(task: PublicTask, *, max_depth: int = 4) -> dict[str, object]:
```

### 实现逻辑

`list_context_tree()` 从任务的 `context_dir` 开始递归遍历文件树。

遍历规则：

- 默认最大深度是 `4`。
- 按目录优先、名称排序。
- 对每个条目返回：
  - `path`：相对 `context/` 的路径。
  - `kind`：`dir` 或 `file`。
  - `size`：文件大小；目录为 `null`。

返回结构：

```json
{
  "root": ".../task_x/context",
  "entries": [
    {
      "path": "csv/member.csv",
      "kind": "file",
      "size": 3575
    }
  ]
}
```

### 适用场景

这是 agent 通常应该首先调用的工具，用于了解当前任务有哪些 CSV、JSON、Markdown、SQLite 等上下文资产。

## 5. read_csv

### Prompt 描述

```text
Read a preview of a CSV file inside context.
```

### input_schema

```python
{"path": "relative/path/to/file.csv", "max_rows": 20}
```

### 模型调用示例

```json
{"thought":"I need to inspect the CSV columns.","action":"read_csv","action_input":{"path":"csv/member.csv","max_rows":20}}
```

### 实际执行函数

注册层函数：

```python
def _read_csv(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_rows = int(action_input.get("max_rows", 20))
    return ToolExecutionResult(ok=True, content=read_csv_preview(task, path, max_rows=max_rows))
```

底层函数：

```python
def read_csv_preview(task: PublicTask, relative_path: str, *, max_rows: int = 20) -> dict[str, object]:
```

### 实现逻辑

执行步骤：

1. 使用 `resolve_context_path()` 检查文件路径。
2. 使用 UTF-8 编码打开 CSV：

   ```python
   with path.open(newline="", encoding="utf-8") as handle:
   ```

3. 使用标准库 `csv.reader` 读取完整 CSV。
4. 第一行作为表头 `columns`。
5. 后续行作为数据行，只返回前 `max_rows` 行预览。
6. 返回完整数据行数 `row_count`。

空文件返回：

```json
{
  "path": "csv/example.csv",
  "columns": [],
  "rows": [],
  "row_count": 0
}
```

非空文件返回：

```json
{
  "path": "csv/example.csv",
  "columns": ["id", "name"],
  "rows": [["1", "Alice"]],
  "row_count": 100
}
```

### 重要限制

- 该工具只返回预览，不返回完整 CSV。
- 如果需要对完整 CSV 做计算，通常应使用 `execute_python`。
- 当前实现会把整个 CSV 读入内存，然后截断返回；对很大的 CSV 可能有内存压力。

## 6. read_json

### Prompt 描述

```text
Read a preview of a JSON file inside context.
```

### input_schema

```python
{"path": "relative/path/to/file.json", "max_chars": 4000}
```

### 模型调用示例

```json
{"thought":"I need to inspect the JSON structure.","action":"read_json","action_input":{"path":"json/posts.json","max_chars":4000}}
```

### 实际执行函数

注册层函数：

```python
def _read_json(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_json_preview(task, path, max_chars=max_chars))
```

底层函数：

```python
def read_json_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
```

### 实现逻辑

执行步骤：

1. 使用 `resolve_context_path()` 检查文件路径。
2. 使用 UTF-8 读取 JSON 文本：

   ```python
   payload = json.loads(path.read_text(encoding="utf-8"))
   ```

3. 使用 `json.dumps(..., ensure_ascii=False, indent=2)` 格式化 JSON。
4. 返回前 `max_chars` 个字符作为 preview。
5. 返回 `truncated` 标记，说明是否被截断。

返回结构：

```json
{
  "path": "json/posts.json",
  "preview": "{ ... }",
  "truncated": true
}
```

### 重要限制

- 该工具只适合查看 JSON 结构和小范围预览。
- 它会先完整解析 JSON，再截断格式化文本；大 JSON 会占用较多内存。
- 如果需要搜索、过滤或聚合完整 JSON，通常应使用 `execute_python`。

## 7. read_doc

### Prompt 描述

```text
Read a text-like document inside context.
```

### input_schema

```python
{"path": "relative/path/to/file.md", "max_chars": 4000}
```

### 模型调用示例

```json
{"thought":"I should read the knowledge guide for semantic definitions.","action":"read_doc","action_input":{"path":"knowledge.md","max_chars":4000}}
```

### 实际执行函数

注册层函数：

```python
def _read_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_doc_preview(task, path, max_chars=max_chars))
```

底层函数：

```python
def read_doc_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
```

### 实现逻辑

执行步骤：

1. 使用 `resolve_context_path()` 检查文件路径。
2. 使用 `Path.read_text(errors="replace")` 读取文本。
3. 返回前 `max_chars` 个字符。
4. 返回 `truncated` 标记。

返回结构：

```json
{
  "path": "knowledge.md",
  "preview": "# ...",
  "truncated": true
}
```

### 重要限制

- 当前没有显式指定 `encoding`，会使用系统默认编码。
- `errors="replace"` 会把无法解码的字符替换掉，而不是抛异常。
- 该工具只返回文本预览，不支持全文搜索。

## 8. inspect_sqlite_schema

### Prompt 描述

```text
Inspect tables and columns in a sqlite/db file inside context.
```

### input_schema

```python
{"path": "relative/path/to/file.sqlite"}
```

### 模型调用示例

```json
{"thought":"I should inspect the database schema first.","action":"inspect_sqlite_schema","action_input":{"path":"db/users.db"}}
```

### 实际执行函数

注册层函数：

```python
def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))
```

底层函数：

```python
def inspect_sqlite_schema(path: Path) -> dict[str, object]:
```

### 实现逻辑

执行步骤：

1. 使用 `resolve_context_path()` 检查数据库路径。
2. 使用只读 SQLite 连接打开数据库：

   ```python
   uri = f"file:{path.resolve().as_posix()}?mode=ro"
   sqlite3.connect(uri, uri=True)
   ```

3. 查询 `sqlite_master` 中的普通表：

   ```sql
   SELECT name, sql
   FROM sqlite_master
   WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
   ORDER BY name
   ```

4. 返回每张表的表名和建表 SQL。

返回结构：

```json
{
  "path": ".../db/users.db",
  "tables": [
    {
      "name": "users",
      "create_sql": "CREATE TABLE users (...)"
    }
  ]
}
```

### 适用场景

在执行 SQL 查询前，应先使用该工具确认：

- 数据库里有哪些表。
- 表名是否区分大小写。
- 字段名是什么。
- 字段类型和主外键信息。

## 9. execute_context_sql

### Prompt 描述

```text
Run a read-only SQL query against a sqlite/db file inside context.
```

### input_schema

```python
{"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200}
```

### 模型调用示例

```json
{"thought":"I can answer this with SQL.","action":"execute_context_sql","action_input":{"path":"db/users.db","sql":"SELECT COUNT(*) AS count FROM users","limit":200}}
```

### 实际执行函数

注册层函数：

```python
def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    return ToolExecutionResult(ok=True, content=execute_read_only_sql(path, sql, limit=limit))
```

底层函数：

```python
def execute_read_only_sql(path: Path, sql: str, *, limit: int = 200) -> dict[str, object]:
```

### 实现逻辑

执行步骤：

1. 使用 `resolve_context_path()` 检查数据库路径。
2. 对 SQL 做简单只读校验：

   ```python
   normalized_sql = sql.lstrip().lower()
   if not normalized_sql.startswith(("select", "with", "pragma")):
       raise ValueError("Only read-only SQL statements are allowed.")
   ```

3. 使用只读 SQLite 连接打开数据库。
4. 执行 SQL。
5. 从 `cursor.description` 提取列名。
6. 使用 `fetchmany(limit + 1)` 多取一行，用于判断是否截断。
7. 最多返回 `limit` 行。

返回结构：

```json
{
  "path": ".../db/users.db",
  "columns": ["count"],
  "rows": [[42]],
  "row_count": 1,
  "truncated": false
}
```

### 重要限制

- 只允许以 `SELECT`、`WITH`、`PRAGMA` 开头的语句。
- 这个校验是字符串前缀校验，不是完整 SQL 安全解析。
- 数据库连接是只读模式，能防止写入数据库文件。
- 如果表名或字段名错，SQLite 异常会作为失败 observation 返回给模型。
- 默认最多返回 200 行。

## 10. execute_python

### Prompt 描述

```text
Execute arbitrary Python code with the task context directory as the working directory. The tool returns the code's captured stdout as `output`. The execution timeout is fixed at 30 seconds.
```

### input_schema

```python
{
    "code": "import os\nprint(sorted(os.listdir('.')))",
}
```

### 模型调用示例

```json
{"thought":"I need to process the full file.","action":"execute_python","action_input":{"code":"import os\nprint(sorted(os.listdir('.')))"}}
```

### 实际执行函数

注册层函数：

```python
def _execute_python(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    code = str(action_input["code"])
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)
```

底层函数：

```python
def execute_python_code(context_root: Path, code: str, *, timeout_seconds: int = 30) -> dict[str, Any]:
```

### 实现逻辑

执行步骤：

1. 创建临时目录，用于保存 stdout 和 stderr。
2. 启动独立 `multiprocessing.Process` 执行模型提供的 Python 代码。
3. 子进程中先切换工作目录：

   ```python
   os.chdir(context_root)
   ```

4. 通过 `_capture_process_streams()` 捕获 stdout 和 stderr。
5. 使用 `exec(code, namespace, namespace)` 执行代码。
6. 执行成功时，子进程通过队列返回：

   ```json
   {"success": true}
   ```

7. 执行异常时，返回：

   ```json
   {
     "success": false,
     "error": "...",
     "traceback": "..."
   }
   ```

8. 主进程读取捕获的 stdout/stderr，并追加到结果中。
9. 如果超过 30 秒，终止子进程并返回超时错误。

成功返回结构：

```json
{
  "success": true,
  "output": "...",
  "stderr": ""
}
```

失败返回结构：

```json
{
  "success": false,
  "error": "...",
  "traceback": "...",
  "output": "...",
  "stderr": "..."
}
```

超时返回结构：

```json
{
  "success": false,
  "output": "...",
  "stderr": "...",
  "error": "Python execution timed out after 30 seconds."
}
```

### 执行命名空间

子进程执行代码时提供的 namespace 包含：

```python
{
    "__builtins__": __builtins__,
    "__name__": "__main__",
    "context_root": context_root,
    "Path": Path,
}
```

模型代码可以直接使用：

```python
Path
context_root
```

也可以自行 `import csv`、`import json`、`import sqlite3` 等标准库。

### 重要限制与风险

- 这是任意 Python 代码执行工具，能力很强。
- 当前没有对 Python 代码做沙箱限制。
- 代码运行在独立进程中，但仍可访问进程权限允许访问的资源。
- 工作目录是任务的 `context/` 目录，但代码本身理论上可以尝试访问其他路径。
- 通过超时限制防止无限运行，默认 30 秒。
- stdout/stderr 使用 UTF-8 读取并用 `errors="replace"` 处理坏字符。

## 11. answer

### Prompt 描述

```text
Submit the final answer table. This is the only valid terminating action.
```

### input_schema

```python
{
    "columns": ["column_name"],
    "rows": [["value_1"]],
}
```

### 模型调用示例

```json
{"thought":"I have the final answer.","action":"answer","action_input":{"columns":["count"],"rows":[[42]]}}
```

### 实际执行函数

```python
def _answer(_: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
```

### 实现逻辑

执行步骤：

1. 从 `action_input` 中读取：

   ```python
   columns = action_input.get("columns")
   rows = action_input.get("rows")
   ```

2. 校验 `columns`：

   - 必须是 list。
   - 不能为空。
   - 每个元素必须是字符串。

3. 校验 `rows`：

   - 必须是 list。
   - 每一行必须是 list。
   - 每一行长度必须等于 `columns` 数量。

4. 将 rows 规范化为 `list[list[Any]]`。
5. 构造最终 `AnswerTable`：

   ```python
   answer = AnswerTable(columns=list(columns), rows=normalized_rows)
   ```

6. 返回终止型 `ToolExecutionResult`：

   ```python
   ToolExecutionResult(
       ok=True,
       content={
           "status": "submitted",
           "column_count": len(columns),
           "row_count": len(normalized_rows),
       },
       is_terminal=True,
       answer=answer,
   )
   ```

返回给模型的 observation 内容：

```json
{
  "status": "submitted",
  "column_count": 1,
  "row_count": 1
}
```

### 终止效果

`answer` 是唯一终止工具。它返回 `is_terminal=True` 后，ReAct 循环结束，runner 会把 `AnswerTable` 写成 `prediction.csv`。

### 常见失败

如果模型传入非法格式，会抛出错误：

```text
answer.columns must be a non-empty list of strings.
answer.rows must be a list.
Each answer row must be a list.
Each answer row must match the number of columns.
```

这些错误会被 ReAct runtime 包装为失败 observation，模型下一轮仍有机会修正。

## 12. 当前默认工具总览

| 工具名 | 主要用途 | 是否终止 | 底层模块 |
| --- | --- | --- | --- |
| `list_context` | 查看 context 文件树 | 否 | `filesystem.py` |
| `read_csv` | 读取 CSV 预览 | 否 | `filesystem.py` |
| `read_json` | 读取 JSON 预览 | 否 | `filesystem.py` |
| `read_doc` | 读取文本/Markdown 预览 | 否 | `filesystem.py` |
| `inspect_sqlite_schema` | 查看 SQLite 表结构 | 否 | `sqlite.py` |
| `execute_context_sql` | 执行只读 SQLite 查询 | 否 | `sqlite.py` |
| `execute_python` | 执行 Python 分析代码 | 否 | `python_exec.py` |
| `answer` | 提交最终答案表格 | 是 | `registry.py` |

## 13. 工具调用结果如何回灌给模型

工具执行成功后，`react.py` 会把结果包装成 observation：

```python
observation = {
    "ok": tool_result.ok,
    "tool": model_step.action,
    "content": tool_result.content,
}
```

工具执行失败、JSON 解析失败或 action 不存在时，会包装为：

```python
observation = {
    "ok": False,
    "error": str(exc),
}
```

然后 `build_observation_prompt()` 把 observation 格式化成：

```text
Observation:
{
  ...
}
```

作为下一轮 `user` 消息发给模型。

## 14. 当前实现的几个注意点

1. `read_csv` 和 `read_json` 已显式使用 UTF-8 编码，避免 Windows 中文环境默认 GBK 导致解码失败。
2. `read_doc` 仍使用系统默认编码，但设置了 `errors="replace"`。
3. `execute_context_sql` 使用只读连接和语句前缀限制，但不是完整 SQL 安全解析。
4. `execute_python` 没有真正沙箱，只靠独立进程和 30 秒超时控制风险。
5. `describe_for_prompt()` 当前把 `input_schema` 直接格式化成 Python dict 字符串，而不是标准 JSON。
6. 所有工具描述默认每一轮都会全部写入 system prompt。
7. 工具的参数校验较轻，大多数错误依赖异常机制反馈给模型。
