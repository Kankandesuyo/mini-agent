"""LLM 客户端。

Agent 只依赖一个很小的接口：chat(messages) -> str。
- OpenAICompatibleLLM：真实模型，走 OpenAI 兼容的 /chat/completions。
- ScriptedLLM：假模型，按剧本返回固定文本，给单元测试用，不需要 API key。

注意：这里故意不用厂商的原生 function calling，而是让模型按我们约定的
文本协议输出（<thought>/<tool_call>/<final_answer>），再由 parser.py 解析。
这样同一套 Runtime 能接任何只会「输出文字」的模型。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Sequence, Union

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}


class LLMError(Exception):
    """调用模型失败（网络、超时、HTTP 错误、返回格式不对）。"""


class BaseLLM:
    def chat(self, messages: list[Message]) -> str:  # pragma: no cover - 接口
        raise NotImplementedError


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 60):
        if not api_key:
            # 密钥只能从环境变量来，绝不写死在代码里
            raise ValueError("缺少 LLM_API_KEY：请在环境变量或 .env 里设置")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            # 模型有时会自己编造 <observation>，在这里截停；parser 里还有第二道保险
            "stop": ["<observation"],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # 只取前 200 个字符，避免把大段响应打进日志
            detail = e.read().decode("utf-8", "ignore")[:200]
            raise LLMError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMError(f"请求失败: {e}") from e
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"返回格式不对: {str(data)[:200]}") from e


# 剧本里的一项：可以是固定字符串，可以是一个异常（模拟调用失败），
# 也可以是函数（根据收到的 messages 动态决定返回什么）。
ScriptItem = Union[str, Exception, Callable[[list[Message]], str]]


class ScriptedLLM(BaseLLM):
    """测试用的假模型：按顺序返回剧本里的内容，并记录每次收到的 messages。"""

    def __init__(self, script: Sequence[ScriptItem]):
        self.script = list(script)
        self.calls: list[list[Message]] = []  # 用来在测试里检查「模型看到了什么」

    def chat(self, messages: list[Message]) -> str:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            raise LLMError("剧本已经用完")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(messages)
        return item
