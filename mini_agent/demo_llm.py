"""离线演示用的「规则模型」。

没有 API key 时，CLI 用它代替真实模型，让整条链路（拼 context → 模型输出 →
解析 → 调工具 → 回答）都能跑起来看效果。它只认几种固定说法，
输出格式和真实模型一样，所以 parser / runtime 走的是同一套代码。
"""

from __future__ import annotations

import json
import re

from .llm import BaseLLM, Message
from .prompts import SUMMARY_SYSTEM_PROMPT

_OBS_RE = re.compile(r"<observation[^>]*>\n?(.*?)\n?</observation>", re.S)
_EXPR_RE = re.compile(r"[\d\.\s\+\-\*/\(\)%×÷\^]*\d[\d\.\s\+\-\*/\(\)%×÷\^]*")
_CITIES = ["广州", "深圳", "厦门", "北京", "上海"]


def _call(name: str, **arguments) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "</tool_call>"


class RuleBasedLLM(BaseLLM):
    def chat(self, messages: list[Message]) -> str:
        if messages[0]["content"] == SUMMARY_SYSTEM_PROMPT:
            return messages[-1]["content"][-300:]

        last = messages[-1]["content"]
        observations = _OBS_RE.findall(last)
        if observations:  # 刚拿到工具结果 → 整理成回答
            return "<thought>工具已返回结果，整理后回复</thought>\n<final_answer>" + "\n".join(observations) + "</final_answer>"
        return self._decide(last, messages)

    def _decide(self, text: str, messages: list[Message]) -> str:
        calls = []
        city = next((c for c in _CITIES if c in text), None)
        if "天气" in text:
            calls.append(_call("weather", city=city or "广州"))
        if "待办" in text or "todo" in text.lower():
            done = re.search(r"完成.*?(\d+)", text)
            if done:
                calls.append(_call("todo", action="done", id=int(done.group(1))))
            elif any(k in text for k in ("看", "列", "哪些", "有什么")):
                calls.append(_call("todo", action="list"))
            else:
                content = re.split(r"[：:]", text, maxsplit=1)[-1] if re.search(r"[：:]", text) else text
                calls.append(_call("todo", action="add", content=content.strip()))
        if "搜索" in text or "查一下" in text:
            query = re.sub(r".*(搜索|查一下)", "", text).strip(" ：:") or text
            calls.append(_call("search", query=query))
        if not calls:
            expr = max(_EXPR_RE.findall(text), key=len, default="").strip()
            if re.search(r"\d\s*[\+\-\*/%×÷\^]\s*[\d\(]", expr):
                calls.append(_call("calculator", expression=expr))
        if calls:
            return "<thought>需要调用工具</thought>\n" + "\n".join(calls)

        if "刚才" in text or "上一个" in text:  # 纯对话追问：从历史里找上一次的回答
            for m in reversed(messages[:-1]):
                found = re.search(r"<final_answer>(.*?)</final_answer>", m["content"], re.S)
                if m["role"] == "assistant" and found:
                    return f"<thought>用户在追问上一轮</thought>\n<final_answer>上一轮我的回答是：{found.group(1)}</final_answer>"
        return ("<thought>不需要工具</thought>\n<final_answer>（离线演示模式）我是规则模拟的模型，"
                "能演示：算式计算、查天气、记/看待办、搜索。配置 LLM_API_KEY 后会使用真实模型。</final_answer>")
