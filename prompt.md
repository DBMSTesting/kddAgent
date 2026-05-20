# 项目提示词工程总结

本文总结本项目中提示词的组成、生成方式和运行时流向。相关代码主要位于：

- `src/data_agent_baseline/agents/prompt.py`
- `src/data_agent_baseline/agents/react.py`
- `src/data_agent_baseline/tools/registry.py`

## 1. 总体设计

本项目使用 ReAct 风格的提示词工程。模型每一轮都需要输出一个结构化 JSON，JSON 中包含：

- `thought`：当前简短思考
- `action`：要调用的工具名
- `action_input`：工具参数

模型不直接自由回答问题，而是通过工具查看任务上下文文件，逐步获得观察结果，最后必须调用 `answer` 工具提交最终表格答案。

每一轮发给模型的消息包括：

1. `system` 消息：系统规则 + 全量工具描述 + 输出格式示例
2. `user` 消息：当前任务问题
3. 历史 `assistant` 消息：模型上一轮原始 JSON 输出
4. 历史 `user` 消息：上一轮工具执行结果，也就是 observation

## 2. 固定 System Prompt

固定系统提示词定义在 `prompt.py` 的 `REACT_SYSTEM_PROMPT`：

````text
You are a ReAct-style data agent.

You are solving a task from a public dataset. You may only inspect files inside the task's `context/` directory through the provided tools.

Rules:
1. Use tools to inspect the available context before answering.
2. Base your answer only on information you can observe through the provided tools.
3. The task is complete only when you call the `answer` tool.
4. The `answer` tool must receive a table with `columns` and `rows`.
5. Always return exactly one JSON object with keys `thought`, `action`, and `action_input`.
6. Always wrap that JSON object in exactly one fenced code block that starts with ```json and ends with ```.
7. Do not output any text before or after the fenced JSON block.

Keep reasoning concise and grounded in the observed data.
````

这段 prompt 主要约束模型：

- 必须使用工具查看上下文后再回答
- 只能基于工具观察到的信息作答
- 必须通过 `answer` 工具终止任务
- 输出格式必须是单个 fenced JSON 代码块
- 不允许在 JSON 代码块前后输出额外文本

## 3. 输出格式示例

`prompt.py` 中的 `RESPONSE_EXAMPLES` 给了两个示例。

查看上下文时：

```json
{"thought":"I should inspect the available files first.","action":"list_context","action_input":{"max_depth":4}}
```

提交最终答案时：

```json
{"thought":"I have the final result table.","action":"answer","action_input":{"columns":["average_long_shots"],"rows":[["63.5"]]}}
```

这些示例会被拼进 system prompt，帮助模型稳定输出符合解析器要求的格式。

## 4. 工具描述 Prompt

工具描述不是写死在 `prompt.py` 里，而是在 `tools/registry.py` 中通过 `ToolSpec` 定义，再动态拼接进 system prompt。

每个工具由三个字段描述：

```python
@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
```

含义如下：

- `name`：工具名，模型需要把它放到 JSON 的 `action` 字段中
- `description`：工具用途说明
- `input_schema`：工具参数格式示例，模型需要把它放到 `action_input` 中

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

因此每次调用模型时，默认会把所有已注册工具都放进 prompt。当前默认工具包括：

- `answer`：提交最终答案表格，是唯一合法的终止动作
- `execute_context_sql`：在上下文目录内的 sqlite/db 文件上执行只读 SQL
- `execute_python`：在任务上下文目录中执行 Python 代码
- `inspect_sqlite_schema`：查看 sqlite/db 文件中的表和字段
- `list_context`：列出上下文目录中的文件和目录
- `read_csv`：读取 CSV 文件预览
- `read_doc`：读取文本类文档
- `read_json`：读取 JSON 文件预览

最终工具描述在 system prompt 中的形式类似：

```text
Available tools:
- read_csv: Read a preview of a CSV file inside context.
  input_schema: {'path': 'relative/path/to/file.csv', 'max_rows': 20}
```

## 5. System Prompt 的最终拼接

`prompt.py` 中的 `build_system_prompt()` 负责生成最终 system 消息：

```python
def build_system_prompt(tool_descriptions: str, system_prompt: str | None = None) -> str:
    base_prompt = system_prompt or REACT_SYSTEM_PROMPT
    return (
        f"{base_prompt}\n\n"
        "Available tools:\n"
        f"{tool_descriptions}\n\n"
        f"{RESPONSE_EXAMPLES}\n\n"
        "You must always return a single ```json fenced block containing one JSON object "
        "with keys `thought`, `action`, and `action_input`, and no extra text."
    )
```

最终 system prompt 的结构是：

```text
固定系统规则

Available tools:
全量工具描述

输出格式示例

再次强调必须返回单个 fenced JSON 代码块
```

这里最后又重复强调了一遍输出格式，目的是降低模型输出额外解释文本或非 JSON 内容的概率。

## 6. 任务 Prompt

每个任务的用户提示词由 `build_task_prompt()` 生成：

```python
def build_task_prompt(task: PublicTask) -> str:
    return (
        f"Question: {task.question}\n"
        "All tool file paths are relative to the task context directory. "
        "When you have the final table, call the `answer` tool."
    )
```

它包含两部分：

- 当前任务问题：`Question: {task.question}`
- 文件路径约束和终止方式说明

示例结构：

```text
Question: ...
All tool file paths are relative to the task context directory. When you have the final table, call the `answer` tool.
```

## 7. Observation Prompt

工具执行结果会被包装成 observation，再作为下一轮 `user` 消息返回给模型。

对应函数是 `build_observation_prompt()`：

```python
def build_observation_prompt(observation: dict[str, object]) -> str:
    rendered = json.dumps(observation, ensure_ascii=False, indent=2)
    return f"Observation:\n{rendered}"
```

它会把工具结果字典格式化成 JSON，并加上 `Observation:` 前缀。

成功工具调用的 observation 通常类似：

```json
{
  "ok": true,
  "tool": "read_csv",
  "content": {
    "path": "data.csv",
    "rows": []
  }
}
```

失败时通常类似：

```json
{
  "ok": false,
  "error": "Unknown tool: ..."
}
```

这让模型下一轮能看到自己刚才调用了什么工具、是否成功、返回了什么内容。

## 8. Prompt 流向

运行时提示词流向在 `agents/react.py` 的 `_build_messages()` 中完成。

核心流程：

```python
system_content = build_system_prompt(
    self.tools.describe_for_prompt(),
    system_prompt=self.system_prompt,
)
messages = [ModelMessage(role="system", content=system_content)]
messages.append(ModelMessage(role="user", content=build_task_prompt(task)))
for step in state.steps:
    messages.append(ModelMessage(role="assistant", content=step.raw_response))
    messages.append(
        ModelMessage(role="user", content=build_observation_prompt(step.observation))
    )
```

也就是说，每轮调用模型前都会重新构造完整上下文：

```text
system: 系统规则 + 全量工具描述 + 输出示例
user: 当前任务问题
assistant: 第 1 轮模型原始 JSON 输出
user: 第 1 轮工具 observation
assistant: 第 2 轮模型原始 JSON 输出
user: 第 2 轮工具 observation
...
```

所以模型每一轮都能看到：

- 当前任务问题
- 所有可用工具
- 自己之前输出过什么 action
- 工具返回过什么 observation

## 9. 模型输出解析与执行

模型输出会先被 `parse_model_step()` 解析。解析器要求模型输出至少包含：

- `thought`
- `action`
- `action_input`

如果模型输出包含 fenced code block，代码会先通过 `_strip_json_fence()` 去掉外层 Markdown 代码块。

然后 `_load_single_json_object()` 使用 JSON 解析器读取单个 JSON 对象，并拒绝 JSON 之后的额外文本。

解析成功后：

```python
tool_result = self.tools.execute(task, model_step.action, model_step.action_input)
```

系统根据 `action` 找到对应工具并执行。工具执行结果会被整理为 observation：

```python
observation = {
    "ok": tool_result.ok,
    "tool": model_step.action,
    "content": tool_result.content,
}
```

如果解析失败、工具名不存在或工具执行异常，则异常会被捕获，并转换成失败 observation 给下一轮模型修正：

```python
observation = {
    "ok": False,
    "error": str(exc),
}
```

## 10. 终止条件

任务的正常终止方式是模型调用 `answer` 工具。

`answer` 工具要求输入：

```json
{
  "columns": ["column_name"],
  "rows": [["value_1"]]
}
```

`answer` 工具会校验：

- `columns` 必须是非空字符串列表
- `rows` 必须是列表
- 每一行必须是列表
- 每一行长度必须与 `columns` 数量一致

调用成功后，`ToolExecutionResult.is_terminal=True`，ReAct 循环结束。

如果达到 `max_steps` 仍未提交答案，则运行失败，失败原因是：

```text
Agent did not submit an answer within max_steps.
```

## 11. 配置与 Prompt 的关系

`configs/react_baseline.example.yaml` 不直接存放提示词内容，只配置模型和运行参数：

```yaml
agent:
  model: qwen3.5-35b-a3b
  api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
  api_key: ${DASHSCOPE_API_KEY}
  max_steps: 32
  temperature: 0.0
```

其中与提示词行为间接相关的是：

- `max_steps`：最多允许多少轮 ReAct 工具调用
- `temperature`：模型输出稳定性

真正的提示词内容仍然主要来自 `prompt.py` 和 `registry.py`。

## 12. 修改提示词的位置

常见修改位置：

- 修改 agent 行为规则：改 `prompt.py` 中的 `REACT_SYSTEM_PROMPT`
- 修改输出格式示例：改 `prompt.py` 中的 `RESPONSE_EXAMPLES`
- 修改任务问题包装方式：改 `prompt.py` 中的 `build_task_prompt()`
- 修改工具结果回灌格式：改 `prompt.py` 中的 `build_observation_prompt()`
- 修改工具说明：改 `registry.py` 中各个 `ToolSpec.description`
- 修改工具参数提示：改 `registry.py` 中各个 `ToolSpec.input_schema`
- 修改消息流向：改 `react.py` 中的 `_build_messages()`

## 13. 一句话总结

本项目的提示词工程是一个典型的 ReAct 循环：系统提示词规定行为和输出格式，工具注册表动态生成工具说明，任务 prompt 提供问题，工具 observation 持续回灌上下文，模型反复输出 `thought/action/action_input`，直到通过 `answer` 工具提交最终表格答案。
