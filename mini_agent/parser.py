"""解析 LLM 的输出：提取「思考 / 工具调用 / 最终答案」。

约定的输出格式（写在 system prompt 里）：

    <thought>我需要先算一下</thought>
    <tool_call>{"name": "calculator", "arguments": {"expression": "3*7"}}</tool_call>

或者：

    <thought>可以直接回答</thought>
    <final_answer>你好！</final_answer>

解析原则：对模型宽容，对格式错误给出明确的错误信息，让模型下一步自己改。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_THOUGHT_RE = re.compile(r"<thought>(.*?)</thought>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FINAL_RE = re.compile(r"<final_answer>(.*?)(?:</final_answer>|$)", re.S)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class ParsedOutput:
    thought: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str | None = None
    error: str | None = None  # 格式错误时的说明，会作为 observation 反馈给模型
    raw: str = ""


def _parse_tool_call(block: str) -> ToolCall:
    text = _FENCE_RE.sub("", block.strip())  # 去掉模型可能加的 ```json 代码块
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"tool_call 不是合法 JSON：{e.msg}") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        raise ValueError('tool_call 必须是 {"name": 工具名, "arguments": {...}}')
    args = obj.get("arguments", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("tool_call 的 arguments 必须是 JSON 对象")
    return ToolCall(name=obj["name"], arguments=args)


def parse_llm_output(raw: str) -> ParsedOutput:
    # 模型有时会自己「脑补」工具结果，<observation> 之后的内容一律丢掉
    text = raw.split("<observation", 1)[0]
    out = ParsedOutput(raw=raw)

    thought = _THOUGHT_RE.search(text)
    if thought:
        out.thought = thought.group(1).strip()

    blocks = _TOOL_CALL_RE.findall(text)
    if blocks:
        try:
            out.tool_calls = [_parse_tool_call(b) for b in blocks]
        except ValueError as e:
            out.error = str(e)
        # 有工具调用时忽略 final_answer：先拿到工具结果再回答
        return out

    if "<tool_call>" in text:
        out.error = "tool_call 标签没有闭合，请输出完整的 <tool_call>...</tool_call>"
        return out

    final = _FINAL_RE.search(text)
    if final:
        out.final_answer = final.group(1).strip()
        return out

    # 没有任何标签：去掉思考部分后，把剩下的文字当成直接回复（纯聊天模型常这样）
    rest = _THOUGHT_RE.sub("", text).strip()
    if rest:
        out.final_answer = rest
    else:
        out.error = "输出为空或只有思考，请给出 <tool_call> 或 <final_answer>"
    return out
