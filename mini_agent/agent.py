"""Agent Runtime：核心循环。

    接收用户输入
      └─ loop（最多 max_steps 步）
           1. 需要的话先压缩 context
           2. 拼 context，调用模型（失败自动重试）
           3. 解析输出：
              - 格式错误 → 把错误反馈给模型，进入下一步让它自己改
              - 工具调用 → 执行工具，结果写回 session，进入下一步
              - 最终答案 → 返回给用户，结束
      └─ 超过 max_steps → 体面地停下并告诉用户
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .builtin_tools import build_default_registry
from .config import AgentConfig
from .context import PARSER_TOOL_NAME, ContextManager, LLMSummarizer, Summarizer, estimate_tokens
from .llm import BaseLLM, LLMError, Message
from .parser import parse_llm_output
from .session import Session, SessionManager
from .tools import ToolContext, ToolRegistry
from .trace import Tracer


@dataclass
class AgentResponse:
    session_id: str
    answer: str
    steps: int  # 本轮一共调用了几次模型
    stop_reason: str  # final | max_steps | llm_error
    tool_calls: list[dict] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        llm: BaseLLM,
        registry: ToolRegistry | None = None,
        sessions: SessionManager | None = None,
        config: AgentConfig | None = None,
        tracer: Tracer | None = None,
        summarizer: Summarizer | None = None,
    ):
        self.llm = llm
        self.config = config or AgentConfig()
        self.registry = registry or build_default_registry()
        self.sessions = sessions or SessionManager()
        self.tracer = tracer or Tracer()
        self.context = ContextManager(self.config, self.registry, summarizer or LLMSummarizer(llm))
        self.retry_backoff = 0.5  # 重试间隔（秒），测试里设为 0

    # ---------------------------------------------------------------- 对外接口
    def new_session(self, title: str = "") -> str:
        return self.sessions.create(title).id

    def chat(self, session_id: str, user_input: str) -> AgentResponse:
        user_input = user_input.strip()
        if not user_input:
            return AgentResponse(session_id, "请输入内容。", 0, "empty_input")
        session = self.sessions.get(session_id)  # 不存在会抛 SessionNotFound
        with self.sessions.acquire(session_id):  # 同一 session 正忙会抛 SessionBusyError
            session.turn_count += 1
            session.add("user", content=user_input)
            self._log(session, "user_input", content=user_input)
            try:
                return self._run_loop(session)
            finally:
                self.sessions.save(session)  # 无论成功失败都落盘，保证能续聊

    # ---------------------------------------------------------------- 核心循环
    def _run_loop(self, session: Session) -> AgentResponse:
        tool_log: list[dict] = []
        for step in range(1, self.config.max_steps + 1):
            compressed = self.context.maybe_compress(session)
            if compressed:
                self._log(session, "context_compressed", step=step, **compressed)

            messages = self.context.build(session)
            try:
                raw = self._call_llm(session, messages, step)
            except LLMError as e:
                answer = "抱歉，模型服务暂时不可用，请稍后再试。"
                session.add("assistant", final=answer, error=str(e))
                self._log(session, "error", step=step, kind="llm", message=str(e))
                return AgentResponse(session.id, answer, step, "llm_error", tool_log)

            parsed = parse_llm_output(raw)
            self._log(
                session, "llm_output", step=step, thought=parsed.thought,
                tool_calls=[asdict(c) for c in parsed.tool_calls],
                final_answer=parsed.final_answer, parse_error=parsed.error,
            )

            # 情况 1：格式错误 —— 告诉模型哪里错了，让它下一步重新输出
            if parsed.error:
                session.add("assistant", invalid=True, raw=raw)
                session.add("tool", name=PARSER_TOOL_NAME, ok=False,
                            content=f"输出格式错误：{parsed.error}。请按约定格式重新输出。")
                continue

            # 情况 2：调用工具 —— 执行后把结果写回 session，继续循环
            if parsed.tool_calls:
                session.add("assistant", thought=parsed.thought,
                            tool_calls=[asdict(c) for c in parsed.tool_calls])
                for call in parsed.tool_calls:
                    self._log(session, "tool_call", step=step, name=call.name, arguments=call.arguments)
                    result = self.registry.execute(call.name, call.arguments, ToolContext(session.id, session.state))
                    content = self._truncate(result.content)
                    session.add("tool", name=call.name, ok=result.ok, content=content)
                    self._log(session, "tool_result", step=step, name=call.name, ok=result.ok,
                                    duration_ms=result.duration_ms, content=content)
                    tool_log.append({"name": call.name, "arguments": call.arguments, "ok": result.ok})
                continue

            # 情况 3：最终答案 —— 结束本轮
            session.add("assistant", thought=parsed.thought, final=parsed.final_answer)
            self._log(session, "final_answer", step=step, content=parsed.final_answer)
            return AgentResponse(session.id, parsed.final_answer, step, "final", tool_log)

        # 走到这里说明超过了最大步数
        answer = (f"抱歉，这个问题我尝试了 {self.config.max_steps} 步还没完成，先停下来。"
                  "你可以换个说法，或者把问题拆小一点再问我。")
        session.add("assistant", final=answer)
        self._log(session, "max_steps_reached", steps=self.config.max_steps)
        return AgentResponse(session.id, answer, self.config.max_steps, "max_steps", tool_log)

    # ---------------------------------------------------------------- 辅助函数
    def _log(self, session: Session, event: str, **data) -> None:
        """记 trace 时自动带上第几轮，方便按轮次回放。"""
        self.tracer.log(session.id, event, turn=session.turn_count, **data)

    def _call_llm(self, session: Session, messages: list[Message], step: int) -> str:
        attempts = self.config.llm_max_retries + 1
        for attempt in range(1, attempts + 1):
            start = time.perf_counter()
            try:
                raw = self.llm.chat(messages)
                self._log(
                    session, "llm_call", step=step, attempt=attempt,
                    duration_ms=int((time.perf_counter() - start) * 1000),
                    approx_tokens=sum(estimate_tokens(m["content"]) for m in messages),
                )
                return raw
            except LLMError as e:
                self._log(session, "llm_retry", step=step, attempt=attempt, error=str(e))
                if attempt == attempts:
                    raise
                time.sleep(self.retry_backoff * attempt)  # 简单的线性退避
        raise LLMError("unreachable")  # pragma: no cover

    def _truncate(self, text: str) -> str:
        limit = self.config.max_tool_output_chars
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n…（输出过长，已截断，原长 {len(text)} 字符）"
