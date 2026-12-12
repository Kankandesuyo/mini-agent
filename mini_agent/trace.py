"""执行日志（trace）。

每个关键动作记一条事件：用户输入、调用模型、模型输出解析结果、工具调用、
工具结果、压缩、异常、最终回答。事件既保存在内存里（方便测试和 /trace 命令），
也按 session 追加写入 JSONL 文件（一行一个 JSON，方便 grep 和回放）。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger("mini_agent")

_PREVIEW = 500  # 日志里文本最多保留多少字符，避免日志文件爆炸


def _clip(value):
    if isinstance(value, str) and len(value) > _PREVIEW:
        return value[:_PREVIEW] + f"…(+{len(value) - _PREVIEW})"
    return value


class Tracer:
    def __init__(self, trace_dir: str | None = None):
        self.events: list[dict] = []
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)

    def log(self, session_id: str, event: str, **data) -> dict:
        record = {
            "ts": round(time.time(), 3),
            "session_id": session_id,
            "event": event,
            **{k: _clip(v) for k, v in data.items()},
        }
        self.events.append(record)
        logger.debug("%s %s %s", session_id, event, data)
        if self.trace_dir:
            path = self.trace_dir / f"{session_id}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def for_session(self, session_id: str) -> list[dict]:
        return [e for e in self.events if e["session_id"] == session_id]
