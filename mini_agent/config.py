"""配置：所有参数都从环境变量（或 .env 文件）读取，代码里不写任何密钥。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """极简 .env 读取器：把 KEY=VALUE 写进环境变量（已存在的环境变量优先）。

    不引入 python-dotenv，是为了让项目零第三方依赖、clone 下来就能跑。
    """
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    try:
        return int(value) if value else default
    except ValueError:
        return default


@dataclass
class AgentConfig:
    # —— LLM 连接（OpenAI 兼容接口：DeepSeek / 通义 / GLM / 豆包等都可以）——
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout: int = 60
    llm_max_retries: int = 2  # LLM 调用失败后最多重试几次

    # —— Agent 循环 ——
    max_steps: int = 8  # 一次用户输入里，最多「想→调工具」几轮，防止死循环

    # —— Context 管理 ——
    max_context_tokens: int = 6000  # 估算的 token 超过它就触发压缩
    max_history_turns: int = 20  # 原文保留的对话轮数上限，超过也触发压缩
    keep_recent_turns: int = 4  # 压缩时，最近几轮保留原文不动
    max_tool_output_chars: int = 2000  # 单次工具输出过长时截断

    # —— 存储 ——
    session_dir: str = "data/sessions"
    trace_dir: str = "data/traces"

    @classmethod
    def from_env(cls) -> "AgentConfig":
        load_dotenv()
        d = cls()
        return cls(
            llm_base_url=os.environ.get("LLM_BASE_URL", d.llm_base_url),
            llm_api_key=os.environ.get("LLM_API_KEY", ""),
            llm_model=os.environ.get("LLM_MODEL", d.llm_model),
            llm_timeout=_int_env("LLM_TIMEOUT", d.llm_timeout),
            llm_max_retries=_int_env("LLM_MAX_RETRIES", d.llm_max_retries),
            max_steps=_int_env("AGENT_MAX_STEPS", d.max_steps),
            max_context_tokens=_int_env("AGENT_MAX_CONTEXT_TOKENS", d.max_context_tokens),
            max_history_turns=_int_env("AGENT_MAX_HISTORY_TURNS", d.max_history_turns),
            keep_recent_turns=_int_env("AGENT_KEEP_RECENT_TURNS", d.keep_recent_turns),
            max_tool_output_chars=_int_env("AGENT_MAX_TOOL_OUTPUT_CHARS", d.max_tool_output_chars),
            session_dir=os.environ.get("AGENT_SESSION_DIR", d.session_dir),
            trace_dir=os.environ.get("AGENT_TRACE_DIR", d.trace_dir),
        )
