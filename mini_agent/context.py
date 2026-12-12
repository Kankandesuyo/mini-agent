"""Context 管理：决定每次调用模型时「塞什么、按什么顺序塞、太长了怎么办」。

每次调用模型时拼出的 messages：

    [system]  规则 + 工具 Schema + 当前会话状态（待办） + 更早对话的摘要
    [user]    第 1 轮用户输入              ┐
    [assistant] 工具调用 / 最终回答          │ 最近若干轮原文
    [user]    <observation>工具结果</observation> │（旧轮次去掉 thought）
    ...                                     ┘
    [user]    本轮用户输入 + 本轮的思考、工具调用、工具结果

取舍：
- 用户输入、最终回答、工具结果：保留（是事实，追问时要用）。
- 思考过程：只保留本轮的；旧轮次的 thought 是推理草稿，删掉省 token。
- 格式错误的输出和对应提示：只在本轮有用，旧轮次删掉。
- 待办等结构化状态：每次都从 session.state 重新生成放进 system，
  所以就算旧对话被压缩掉，状态也不会丢。
"""

from __future__ import annotations

import json
import math
from typing import Callable

from .config import AgentConfig
from .llm import BaseLLM, Message
from .prompts import SUMMARY_SYSTEM_PROMPT, SYSTEM_PROMPT
from .session import Session
from .tools import ToolRegistry

Summarizer = Callable[[str, str], str]  # (旧摘要, 新对话片段) -> 新摘要

PARSER_TOOL_NAME = "__format_error__"  # 解析失败时的反馈也存成一条 tool 消息


def estimate_tokens(text: str) -> int:
    """粗略估算 token：中文约 1 字 1 token，英文约 4 字符 1 token。
    这里只用来判断「要不要压缩」，不需要精确，也不必引入分词器。"""
    cjk = sum(1 for ch in text if ord(ch) > 127)
    return math.ceil(cjk + (len(text) - cjk) / 4)


def observation_text(msg: dict) -> str:
    status = "ok" if msg.get("ok") else "error"
    return f'<observation tool="{msg["name"]}" status="{status}">\n{msg["content"]}\n</observation>'


def render_assistant(msg: dict, include_thought: bool) -> str | None:
    if msg.get("invalid"):  # 解析失败的原始输出
        return msg["raw"] if include_thought else None
    parts = []
    if include_thought and msg.get("thought"):
        parts.append(f"<thought>{msg['thought']}</thought>")
    for call in msg.get("tool_calls", []):
        parts.append("<tool_call>" + json.dumps(call, ensure_ascii=False) + "</tool_call>")
    if msg.get("final") is not None:
        parts.append(f"<final_answer>{msg['final']}</final_answer>")
    return "\n".join(parts)


def render_state(session: Session) -> str:
    todos = session.state.get("todos", [])
    if not todos:
        return "待办：（无）"
    lines = [f"#{t['id']} [{'x' if t['done'] else ' '}] {t['content']}" for t in todos]
    return "待办：\n" + "\n".join(lines)


def transcript_for_summary(messages: list[dict]) -> str:
    """把要压缩的旧消息转成纯文本，交给摘要器。"""
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"用户：{m['content']}")
        elif m["role"] == "assistant" and m.get("final") is not None:
            lines.append(f"助手：{m['final']}")
        elif m["role"] == "assistant" and m.get("tool_calls"):
            lines.append("助手调用工具：" + json.dumps(m["tool_calls"], ensure_ascii=False))
        elif m["role"] == "tool" and m.get("name") != PARSER_TOOL_NAME:
            lines.append(f"工具结果[{m['name']}]：{m['content']}")
    return "\n".join(line[:300] for line in lines)


class LLMSummarizer:
    """用同一个模型做摘要。"""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def __call__(self, old_summary: str, transcript: str) -> str:
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": f"已有摘要：\n{old_summary or '（无）'}\n\n新的对话片段：\n{transcript}"},
        ]
        summary = self.llm.chat(messages).strip()
        if not summary:
            raise ValueError("摘要为空")
        return summary


def truncate_summarizer(old_summary: str, transcript: str, limit: int = 1200) -> str:
    """不调模型的兜底摘要：直接拼接并只保留最后 limit 个字符。
    质量一般，但保证模型挂了的时候 context 依然能被压下来。"""
    merged = (old_summary + "\n" + transcript).strip()
    return merged if len(merged) <= limit else "…" + merged[-limit:]


class ContextManager:
    def __init__(self, config: AgentConfig, registry: ToolRegistry, summarizer: Summarizer | None = None):
        self.config = config
        self.registry = registry
        self.summarizer = summarizer or truncate_summarizer

    # ---------------------------------------------------------------- 拼 context
    def build(self, session: Session) -> list[Message]:
        system = SYSTEM_PROMPT.format(tools=self.registry.render_for_prompt(), state=render_state(session))
        if session.summary:
            system += f"\n\n## 更早对话的摘要\n{session.summary}"
        messages: list[Message] = [{"role": "system", "content": system}]

        for msg in session.messages:
            current = msg["turn"] == session.turn_count  # 是不是本轮
            if msg["role"] == "user":
                content = msg["content"]
                role = "user"
            elif msg["role"] == "assistant":
                content = render_assistant(msg, include_thought=current)
                role = "assistant"
            else:  # tool 结果用 user 角色发回去（我们走文本协议，不用原生 tool 角色）
                if msg["name"] == PARSER_TOOL_NAME and not current:
                    continue
                content = observation_text(msg)
                role = "user"
            if not content:
                continue
            # 连续两条同角色消息合并成一条，兼容对角色交替有要求的接口
            if messages[-1]["role"] == role and role != "system":
                messages[-1]["content"] += "\n" + content
            else:
                messages.append({"role": role, "content": content})
        return messages

    # ---------------------------------------------------------------- 压缩
    def needs_compression(self, session: Session) -> bool:
        turns = {m["turn"] for m in session.messages}
        if len(turns) > self.config.max_history_turns:
            return True
        total = sum(estimate_tokens(m["content"]) for m in self.build(session))
        return total > self.config.max_context_tokens

    def compress(self, session: Session) -> dict | None:
        """把「最近 keep_recent_turns 轮」之前的消息压成摘要。

        按「轮」切，而不是按条数切：保证一次工具调用和它的结果不会被拆开，
        本轮正在进行的消息也永远不会被压缩。
        返回压缩信息（给 trace 用）；没东西可压时返回 None。
        """
        keep = max(1, self.config.keep_recent_turns)
        turns = sorted({m["turn"] for m in session.messages})
        if len(turns) <= keep:
            return None  # 只剩最近几轮了，靠工具输出截断控制长度
        cutoff = turns[-keep]
        old = [m for m in session.messages if m["turn"] < cutoff]
        recent = [m for m in session.messages if m["turn"] >= cutoff]

        transcript = transcript_for_summary(old)
        used = "llm"
        try:
            new_summary = self.summarizer(session.summary, transcript)
        except Exception as e:  # 摘要失败不能让对话中断，用兜底方案
            used = f"fallback({type(e).__name__})"
            new_summary = truncate_summarizer(session.summary, transcript)
        if self.summarizer is truncate_summarizer:
            used = "truncate"

        session.summary = new_summary
        session.messages = recent
        return {"removed_messages": len(old), "kept_messages": len(recent), "summarizer": used}

    def maybe_compress(self, session: Session) -> dict | None:
        if self.needs_compression(session):
            return self.compress(session)
        return None
