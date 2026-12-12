# AI Prompt 与问题解决记录

开发中主要使用 Claude 作为编程助手。下面记录关键的 prompt、设计取舍、
开发中遇到或提前预判的问题和处理方式。

## 1. 需求拆解

**Prompt（概要）：** 把笔试题原文给 AI，要求：用 Python 从零写最小 Agent，不能用 Agent 框架；
只用标准库；测试要能在没有 API key 时用假模型跑通；API key 只能从环境变量读。

**AI 给出的拆分：** parser（解析）/ tools（注册 + 校验）/ session（隔离 + 持久化）/
context（拼接 + 压缩）/ trace（日志）/ agent（循环）/ llm（真实 + 假模型）。
采用这个拆分的原因：每个模块都能单独测试。

## 2. 关键设计决策

| 问题 | 考虑过的方案 | 最终选择和原因 |
| --- | --- | --- |
| 工具调用用什么协议 | 原生 function calling / 文本标签 | 文本标签。题目要求自己解析思考和工具调用；也不绑定某一家模型 |
| 工具结果用什么角色发回 | `tool` 角色 / `user` 角色 | `user` 角色 + `<observation>` 标签，和文本协议一致，任何接口都支持 |
| calculator 怎么实现 | `eval()` / 语法树白名单 | 语法树白名单。eval 能执行任意代码，模型传进 `__import__('os').system(...)` 就会被执行 |
| 历史里的思考要不要保留 | 全保留 / 全删 / 只留本轮 | 只留本轮。旧思考是草稿，浪费 token；本轮思考让模型记得自己正在执行的计划 |
| 待办状态怎么「记住」 | 靠对话历史 / 单独存 state | 单独存，每次注入 system。这样压缩对话时状态不会丢 |
| 压缩按什么切 | 按消息条数 / 按轮 | 按轮，保证工具调用和结果不被拆开，本轮永远不压缩 |

## 3. 遇到或提前预判的问题和解决

1. **模型自己编造工具结果（预判）。** 文本协议下，模型常会在 `<tool_call>` 后面接着写 `<observation>`
   甚至直接给答案。解决：请求里加 stop 词 `<observation`；parser 里也把 `<observation` 之后的内容全部丢掉，两道保险。
   对应测试 `test_hallucinated_observation_is_dropped`。

2. **参数校验把 `True` 当成整数（预判）。** Python 里 `bool` 是 `int` 的子类，`isinstance(True, int)` 为真，
   导致 `{"id": true}` 能通过 integer 校验。解决：校验时单独排除 bool。对应测试 `test_schema_validation`。

3. **`9**9**9` 能把 CPU 卡死（预判）。** 白名单只限制了「能用什么运算」，没限制「算多大」。解决：乘方的指数超过 100 直接拒绝。

4. **同一角色连续出现。** 一步里调用两个工具，会产生两条连续的 observation（都是 user 角色），
   有的接口要求 user/assistant 交替。解决：拼 context 时把连续同角色消息合并。对应测试 `test_roles_alternate`。

5. **trace 里看不出是第几轮。** 一开始只有 step，多轮对话时 step 会从 1 重新开始，回放时分不清。
   解决：加了 `_log` 包装，每条事件自动带 `turn`。

6. **摘要模型失败会让整个对话失败。** 解决：摘要失败时退回到截断拼接的兜底摘要，并在 trace 里记录 `fallback`。
   对应测试 `test_summarizer_failure_falls_back`。

7. **测试怎么不依赖真实模型。** 写了 `ScriptedLLM`：按剧本返回输出，并记录每次收到的 messages，
   这样测试不仅能检查最终回答，还能断言「模型在某一步看到了什么 context」（例如追问时能看到上一轮的工具结果、
   窗口 1 的 context 里看不到窗口 2 的内容）。

8. **pytest 找包的路径。** tests 目录下的 helpers 和根目录的包，pytest 默认不在导入路径里。解决：在 `pyproject.toml` 里配置
   `pythonpath = [".", "tests"]`。

9. **离线也想看到完整效果。** 写了一个规则模型 `RuleBasedLLM`，输出格式和真实模型一样，
   没有 API key 也能用 CLI 把「调工具 → 回答 → 追问 → 多窗口」跑一遍。

## 4. 没有做的和原因

- 异步工具、并行工具执行：题目没有要求，思路写在架构题模块四。
- 跨 session 的长期记忆：题目要求 session 之间互相独立，思路写在 README 和架构题模块二。
- 精确的 token 计数：只用于判断是否压缩，粗略估算足够，避免引入分词器依赖。
