# mini-agent：从零实现的最小可用 Agent

不依赖任何 Agent 框架（没有 LangChain / LangGraph / OpenHands），只用 Python 标准库，
实现了一个能调用工具、支持多 session、会管理 context 的最小 Agent Runtime。

| 题目要求 | 实现位置 |
| --- | --- |
| 基本循环：输入 → 判断回复还是调工具 → 调工具 → 继续或返回 | `mini_agent/agent.py` `_run_loop` |
| 工具注册（名称、描述、参数 Schema），模型按 Schema 自主决策 | `mini_agent/tools.py`、`mini_agent/builtin_tools.py` |
| calculator / search(mock) / todo（另加 weather mock） | `mini_agent/builtin_tools.py` |
| 解析 LLM 输出：思考、工具调用、最终答案 | `mini_agent/parser.py` |
| 多 session 互相独立、随时续聊（重启进程后也能续） | `mini_agent/session.py` |
| 最大轮次、记住状态、纯对话追问、带工具追问、基础压缩 | `mini_agent/context.py` |
| 异常处理 | 模型重试、工具异常兜底、格式错误自纠、最大步数、摘要失败兜底 |
| 工具调用 trace / 执行日志 | `mini_agent/trace.py`（内存 + JSONL 文件） |
| 测试用例 | `tests/`，60 个用例，用假模型跑，不需要 API key |

## 快速开始

需要 Python 3.10+，没有第三方依赖。

```bash
# 1. 跑测试（不需要 API key）
python -m unittest discover -s tests -v
# 或者：pytest -q

# 2. 离线演示（不需要 API key，用规则模拟的模型把整条链路跑一遍）
python -m mini_agent --offline

# 3. 接真实模型（任何 OpenAI 兼容接口）
cp .env.example .env      # 在 .env 里填 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
python -m mini_agent
```

**密钥安全**：代码里没有任何密钥。密钥只从环境变量或本地 `.env` 读取，`.env` 已写进 `.gitignore`。

CLI 命令：`/new [标题]` 新开窗口，`/list` 列出窗口，`/switch <id>` 切回某个窗口，
`/todos` 看当前窗口待办，`/trace` 看执行日志，`/quit` 退出。
`python -m mini_agent --session <id>` 可以在重启后接着某个窗口聊。

离线演示示例：

```
[f4813167] 你> 帮我查广州天气，再记个待办：带伞
  · 调用工具 weather {"city": "广州"} → 成功
  · 调用工具 todo {"action": "add", "content": "带伞"} → 成功
Agent> 广州今天：多云，18~24℃，东北风 2 级（mock 数据）
已添加待办 #1：带伞
[f4813167] 你> 算一下 (3+4)*2 - 5
  · 调用工具 calculator {"expression": "(3+4)*2 - 5"} → 成功
Agent> (3+4)*2 - 5 = 9
[f4813167] 你> 刚才的结果是多少
Agent> 上一轮我的回答是：(3+4)*2 - 5 = 9      ← 纯对话追问，不调工具
[f4813167] 你> /new 窗口2
已新开窗口：f61d8e05
[f61d8e05] 你> 看看我的待办
  · 调用工具 todo {"action": "list"} → 成功
Agent> 当前没有待办                            ← 窗口 2 看不到窗口 1 的待办
```

## 目录结构

```
mini_agent/
  agent.py          核心循环（Agent Runtime）
  parser.py         解析模型输出
  tools.py          工具注册中心 + 参数校验
  builtin_tools.py  calculator / search / weather / todo
  session.py        session 管理与持久化、忙碌锁
  context.py        拼 context、压缩
  trace.py          执行日志
  llm.py            模型客户端（真实 / 假模型）
  demo_llm.py       离线演示用的规则模型
  prompts.py        prompt 模板
  config.py         配置（只从环境变量读）
  cli.py            命令行
tests/              测试用例
docs/
  AI_PROMPT_LOG.md         AI Prompt 与问题解决记录
  ARCHITECTURE_ANSWERS.md  架构设计题答案
```

## 系统设计

### 1. 主循环

```
chat(session_id, 用户输入)
  ├─ 拿到 session，加忙碌锁（同一窗口同时只处理一条消息）
  ├─ 记下用户输入
  └─ for step in 1..max_steps:
        ├─ 需要的话压缩 context
        ├─ 拼 context → 调模型（失败重试，线性退避）
        ├─ 解析输出
        │   ├─ 格式错误 → 把错误作为 observation 反馈，下一步让模型自己改
        │   ├─ 工具调用 → 校验参数、执行、把结果写回 session → 继续循环
        │   └─ 最终答案 → 写回 session，返回
        └─ 超过 max_steps → 告诉用户停下了
  最后无论成功失败，session 都落盘
```

### 2. 输出协议：为什么用文本标签，而不是原生 function calling

模型按约定输出：

```
<thought>需要先查天气</thought>
<tool_call>{"name": "weather", "arguments": {"city": "广州"}}</tool_call>
```

或 `<thought>…</thought><final_answer>…</final_answer>`。工具结果以
`<observation tool="weather" status="ok">…</observation>` 的形式发回给模型。

- 题目要求「自己解析思考、工具调用、最终答案」，文本协议让这部分逻辑完全在我们手里。
- 不依赖某家厂商的 function calling 实现，任何只会输出文字的模型都能接。
- 一次输出可以有多个 `<tool_call>`，会按顺序执行。
- 解析器对模型宽容：去掉 ```json 代码块、没有标签的纯文字当作直接回复、
  截掉模型自己编造的 `<observation>` 之后的内容（请求里也加了 stop 词）。
- 代价：格式不如原生 function calling 稳，所以格式错误时会把错误原因反馈给模型重试。

### 3. 工具注册

每个工具 = `name` + `description` + `parameters`（JSON Schema）+ 执行函数。
所有 Schema 写进 system prompt，模型自己决定调哪个。执行前按 Schema 校验参数
（required、type、enum、多余字段），不合法就不执行，直接把错误反馈给模型。
工具里抛出的任何异常都变成 `ok=False` 的结果，不会让 Agent 崩掉。

calculator 没有用 `eval()`，而是解析成语法树后只允许数字和运算符，防止代码注入。

### 4. Session

- 每个窗口一个 session：`messages`（原文记录）、`summary`（压缩摘要）、`state`（结构化状态，如待办）。
- 工具通过 `ToolContext` 只能读写当前 session 的 `state`，所以窗口 1 和窗口 2 的待办互不影响。
- 每轮结束写成 `data/sessions/<id>.json`（先写临时文件再替换，防止写坏），重启后按 id 续聊。
- 同一 session 正在处理时又来消息，抛 `SessionBusyError`；不同 session 互不阻塞。

### 5. Context 管理

每次调用模型时拼出：

```
[system]    规则 + 工具 Schema + 当前状态（待办） + 更早对话的摘要
[历史]      最近若干轮的：用户输入、工具调用、工具结果、最终回答（不含旧的思考）
[本轮]      用户输入 + 本轮的思考、工具调用、工具结果
```

塞什么、不塞什么：

| 信息 | 处理 | 原因 |
| --- | --- | --- |
| 用户输入 | 保留 | 追问时要知道用户之前问过什么 |
| 最终回答 | 保留 | 纯对话追问（「你刚才说的…」）靠它 |
| 工具调用 + 结果 | 保留，过长截断 | 带工具追问（「刚才的结果再加 5」）靠它，结果是事实 |
| 本轮思考 | 保留 | 多步工具调用时模型需要知道自己刚才的计划 |
| 旧轮次思考 | 删除 | 只是推理草稿，留着浪费 token，还可能干扰新问题 |
| 格式错误和提示 | 只留本轮 | 对之后的对话没有价值 |
| 待办等状态 | 每次从 `session.state` 重新生成放进 system | 状态的唯一来源是 state，压缩对话时不会丢 |

限制和压缩：

- `max_steps`：一次用户输入最多调用几次模型，防止工具死循环。
- `max_history_turns` / `max_context_tokens`：保留原文的轮数、估算 token 数，超过就压缩。
- 压缩方式：最近 `keep_recent_turns` 轮保留原文，更早的交给模型合并成摘要（旧摘要 + 新片段 → 新摘要），
  放进 system。按「轮」切，所以工具调用和它的结果不会被拆开，本轮也永远不会被压缩。
- 摘要模型失败时，退回到「截断拼接」的兜底摘要，对话不中断。
- 单个工具输出超过 `max_tool_output_chars` 会截断，并注明原长度。

### 6. 异常处理

| 场景 | 处理 |
| --- | --- |
| 模型调用失败（网络、超时、HTTP 错误、返回格式不对） | 重试 `llm_max_retries` 次，仍失败就告诉用户稍后再试，session 照常保存 |
| 模型输出格式错误（JSON 坏了、标签没闭合、只有思考） | 错误原因作为 observation 反馈，让模型自己改 |
| 工具不存在 / 参数不合法 | 不执行，把错误和可用工具列表反馈给模型 |
| 工具执行抛异常 | 兜住，作为 `status="error"` 的结果反馈 |
| 工具一直调不完 | 达到 `max_steps` 停止 |
| 摘要失败 | 用兜底摘要 |
| session 不存在 / 正忙 / 文件损坏 | 明确的异常类型，CLI 给出提示 |

### 7. Trace

每个动作记一条事件：`user_input`、`llm_call`（耗时、尝试次数、估算 token）、`llm_output`（思考、
工具调用、最终答案、解析错误）、`tool_call`、`tool_result`（成功与否、耗时、结果）、
`context_compressed`、`llm_retry`、`error`、`max_steps_reached`、`final_answer`。
每条都带 `session_id`、`turn`、`step`，写入 `data/traces/<session_id>.jsonl`，可以按轮次完整回放一次对话。

## Memory 的召回时机与放置方式

这个项目里的 memory 分三层，都属于单个 session 内部：

| 层 | 存什么 | 何时召回 | 放在哪 |
| --- | --- | --- | --- |
| 结构化状态 | 待办列表等，工具直接读写 | **每次**调用模型前，从 `session.state` 重新生成 | system prompt 的「当前会话状态」段 |
| 摘要 | 被压缩掉的旧对话的要点 | **每次**调用模型时都带上；压缩发生在每步调用前、超过阈值时 | system prompt 末尾「更早对话的摘要」段 |
| 近期原文 | 最近几轮的用户输入、工具调用和结果、回答 | **每次**调用模型时按时间顺序带上 | system 之后，按 user / assistant 交替排列 |

为什么这样放：

- **召回时机是「每一步都召回」而不是「检索命中才召回」**：单个 session 的 memory 规模小，
  全量放进去成本可控，也不会出现「该想起来却没检索到」的问题。
- **状态和摘要放 system 开头**：它们是相对稳定的背景信息，放在前面有利于 KV cache 前缀复用；
  而且模型对开头和结尾的信息最敏感，中间最容易被忽略。
- **近期原文放后面，本轮放最后**：离当前问题最近、最相关的信息离生成位置最近。
- **状态单独存、不靠对话记录**：即使「记待办：交作业」这句话已经被压缩成摘要，
  待办本身依然完整地出现在 context 里（见 `test_state_survives_compression`）。

如果要做跨 session 的长期记忆（例如记住用户偏好），会再加一层：对话结束时抽取事实写入向量库/
结构化存储，在用户输入到达时按语义检索 top-k，放在 system 的状态段之后、并标注来源和时间。
这部分不在本题范围内，思路写在 `docs/ARCHITECTURE_ANSWERS.md` 的模块二。

## 已知限制

- token 是按字符粗略估算的，只用于判断要不要压缩。
- search / weather 是 mock 数据。
- 工具是串行执行的，没有实现异步工具（设计思路见架构题模块四）。
- 文本协议在弱模型上格式稳定性不如原生 function calling，靠格式错误反馈来兜底。
