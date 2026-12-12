"""测试公共工具：构造一个用假模型（ScriptedLLM）驱动的 Agent，不需要任何 API key。"""

from __future__ import annotations

import json

from mini_agent import Agent, AgentConfig, ScriptedLLM, SessionManager, Tracer
from mini_agent.context import truncate_summarizer


def tool_call(name: str, **arguments) -> str:
    """生成一段「模型要调用工具」的输出。"""
    return f"<thought>需要用 {name}</thought>\n<tool_call>{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)}</tool_call>"


def final(text: str, thought: str = "可以回答了") -> str:
    """生成一段「模型给出最终答案」的输出。"""
    return f"<thought>{thought}</thought>\n<final_answer>{text}</final_answer>"


def make_agent(script, storage_dir=None, summarizer=truncate_summarizer, **config_overrides):
    config = AgentConfig(**config_overrides)
    llm = ScriptedLLM(script)
    agent = Agent(
        llm,
        sessions=SessionManager(storage_dir),
        config=config,
        tracer=Tracer(),
        summarizer=summarizer,
    )
    agent.retry_backoff = 0  # 测试里不真的等待
    return agent, llm


def all_text(messages) -> str:
    """把发给模型的 messages 拼成一个字符串，方便用 assertIn 检查。"""
    return "\n".join(m["content"] for m in messages)
