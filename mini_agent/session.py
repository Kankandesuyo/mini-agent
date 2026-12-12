"""Session 管理：每个窗口一个 session，互相独立，可以随时接着聊。

一个 session 里存三样东西：
- messages：原文对话记录（用户输入、模型的工具调用和回答、工具结果）
- summary：更早对话被压缩后的摘要
- state：结构化状态，例如 todo 列表

session 存成 JSON 文件，进程重启后也能按 id 续聊。
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path


class SessionNotFound(KeyError):
    pass


class SessionBusyError(RuntimeError):
    """同一个 session 正在处理上一条消息时，又来了新消息。"""


@dataclass
class Session:
    id: str
    title: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    turn_count: int = 0  # 用户发过几条消息
    messages: list[dict] = field(default_factory=list)
    summary: str = ""
    state: dict = field(default_factory=dict)

    def add(self, role: str, **fields) -> dict:
        msg = {"role": role, "turn": self.turn_count, **fields}
        self.messages.append(msg)
        self.updated_at = time.time()
        return msg

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        return cls(**data)


class SessionManager:
    def __init__(self, storage_dir: str | None = None):
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()  # 保护上面两个 dict 本身
        self.storage_dir = Path(storage_dir) if storage_dir else None
        if self.storage_dir:
            self.storage_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 增 / 查
    def create(self, title: str = "") -> Session:
        session = Session(id=uuid.uuid4().hex[:8], title=title)
        with self._guard:
            self._sessions[session.id] = session
        self.save(session)
        return session

    def get(self, session_id: str) -> Session:
        with self._guard:
            if session_id in self._sessions:
                return self._sessions[session_id]
        session = self._load(session_id)  # 内存里没有，就去磁盘找（进程重启后续聊）
        with self._guard:
            return self._sessions.setdefault(session_id, session)

    def list(self) -> list[Session]:
        if self.storage_dir:
            for p in self.storage_dir.glob("*.json"):
                if p.stem not in self._sessions:
                    try:
                        self.get(p.stem)
                    except (SessionNotFound, ValueError):
                        continue
        return sorted(self._sessions.values(), key=lambda s: s.updated_at, reverse=True)

    # ---------------------------------------------------------------- 持久化
    def save(self, session: Session) -> None:
        if not self.storage_dir:
            return
        path = self.storage_dir / f"{session.id}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(session.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # 先写临时文件再替换，写到一半崩溃也不会损坏原文件

    def _load(self, session_id: str) -> Session:
        if not self.storage_dir or not session_id.isalnum():  # isalnum 防止 ../ 路径穿越
            raise SessionNotFound(session_id)
        path = self.storage_dir / f"{session_id}.json"
        if not path.is_file():
            raise SessionNotFound(session_id)
        try:
            return Session.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"session 文件损坏：{path}") from e

    # ---------------------------------------------------------------- 并发
    @contextmanager
    def acquire(self, session_id: str):
        """同一 session 同一时间只处理一条消息；不同 session 互不阻塞。"""
        with self._guard:
            lock = self._locks.setdefault(session_id, threading.Lock())
        if not lock.acquire(blocking=False):
            raise SessionBusyError(f"session {session_id} 正在处理上一条消息，请稍后再发")
        try:
            yield
        finally:
            lock.release()
