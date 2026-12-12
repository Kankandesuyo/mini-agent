"""工具注册机制。

每个工具 = 名称 + 描述 + 参数 JSON Schema + 执行函数。
- 注册：registry.register(Tool(...))，或用 @registry.tool(...) 装饰器。
- 给模型看：render_for_prompt() 把所有工具的 Schema 写进 system prompt，
  模型根据描述和 Schema 自己决定调不调、调哪个。
- 执行：execute() 先按 Schema 校验参数，再调用函数；任何异常都变成
  ToolResult(ok=False)，不会让整个 Agent 崩掉。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolContext:
    """工具执行时能拿到的上下文。todo 这种有状态的工具，靠它拿到当前 session。"""

    session_id: str
    state: dict  # 当前 session 的结构化状态（例如待办列表），工具可以读写


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema，type 必须是 object
    func: Callable[[dict, ToolContext], Any]


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: str
    duration_ms: int = 0


_JSON_TYPES: dict[str, tuple] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_args(schema: dict, args: dict) -> list[str]:
    """一个够用的 JSON Schema 子集校验：required、type、enum、多余字段。

    返回错误列表；空列表表示通过。没有引入 jsonschema 库，保持零依赖。
    """
    errors: list[str] = []
    props: dict = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            errors.append(f"缺少必填参数 '{key}'")
    for key, value in args.items():
        if key not in props:
            if schema.get("additionalProperties", True) is False:
                errors.append(f"未知参数 '{key}'")
            continue
        spec = props[key]
        expected = spec.get("type")
        if expected in _JSON_TYPES:
            # Python 里 True 也是 int，这里单独排除，避免把布尔值当数字
            is_bool = isinstance(value, bool)
            if not isinstance(value, _JSON_TYPES[expected]) or (is_bool and expected != "boolean"):
                errors.append(f"参数 '{key}' 应为 {expected}，实际是 {type(value).__name__}")
                continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"参数 '{key}' 只能是 {spec['enum']} 之一")
    return errors


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"工具 '{tool.name}' 已注册")
        if tool.parameters.get("type") != "object":
            raise ValueError(f"工具 '{tool.name}' 的参数 Schema 顶层 type 必须是 object")
        self._tools[tool.name] = tool
        return tool

    def tool(self, name: str, description: str, parameters: dict):
        """装饰器写法：@registry.tool("calculator", "...", {...})"""

        def deco(func: Callable[[dict, ToolContext], Any]):
            self.register(Tool(name, description, parameters, func))
            return func

        return deco

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    def render_for_prompt(self) -> str:
        return "\n".join(json.dumps(s, ensure_ascii=False) for s in self.schemas())

    def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        start = time.perf_counter()

        def done(ok: bool, content: str) -> ToolResult:
            ms = int((time.perf_counter() - start) * 1000)
            return ToolResult(name=name, ok=ok, content=content, duration_ms=ms)

        tool = self._tools.get(name)
        if tool is None:
            return done(False, f"错误：没有名为 '{name}' 的工具，可用工具：{self.names()}")
        errors = validate_args(tool.parameters, args)
        if errors:
            return done(False, "参数错误：" + "；".join(errors))
        try:
            result = tool.func(args, ctx)
        except Exception as e:  # 工具内部任何异常都兜住，反馈给模型
            return done(False, f"工具执行出错：{type(e).__name__}: {e}")
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        return done(True, result)
