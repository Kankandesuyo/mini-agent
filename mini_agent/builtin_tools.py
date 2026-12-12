"""内置工具：calculator、search（mock）、weather（mock）、todo。"""

from __future__ import annotations

import ast
import math
import operator

from .tools import Tool, ToolContext, ToolRegistry

# ---------------------------------------------------------------- calculator
# 不用 eval()：eval 能执行任意代码（比如 __import__('os').system(...)）。
# 这里把表达式解析成语法树，只允许数字、加减乘除、乘方、取模和少数数学函数。
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指数太大")  # 防止 9**9**9 这种把 CPU 卡死的输入
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError(f"不支持的表达式成分：{type(node).__name__}")


def calculator(args: dict, ctx: ToolContext) -> str:
    expr = args["expression"].replace("×", "*").replace("÷", "/").replace("^", "**")
    if len(expr) > 200:
        raise ValueError("表达式太长")
    tree = ast.parse(expr, mode="eval")  # 语法错误会抛 SyntaxError，由注册中心兜住
    value = _eval_node(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{args['expression']} = {value}"


# ---------------------------------------------------------------- search (mock)
# 真实场景会调搜索 API；这里用一个小的本地语料，按关键词命中个数排序。
_FAKE_CORPUS = [
    {"title": "Python 3.13 发布说明", "snippet": "Python 3.13 引入了实验性的自由线程模式和新的交互式解释器。"},
    {"title": "ReAct 论文简介", "snippet": "ReAct 让大模型交替输出 Thought 与 Action，并根据 Observation 继续推理。"},
    {"title": "广州天气概况", "snippet": "广州属亚热带季风气候，冬季温和少雨，12 月平均气温约 15-22℃。"},
    {"title": "周报写作模板", "snippet": "周报一般包含：本周完成、遇到的问题、下周计划、需要的支持。"},
    {"title": "OpenAI 兼容接口", "snippet": "DeepSeek、通义千问、GLM 等都提供与 OpenAI /chat/completions 兼容的接口。"},
]


def search(args: dict, ctx: ToolContext) -> str:
    query = args["query"].lower()
    top_k = args.get("top_k", 3)
    words = [w for w in query.replace("，", " ").split() if w] or [query]
    scored = []
    for doc in _FAKE_CORPUS:
        text = (doc["title"] + doc["snippet"]).lower()
        score = sum(1 for w in words if w in text)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return f"没有找到与「{args['query']}」相关的结果（mock 搜索）"
    lines = [f"{i + 1}. {d['title']}：{d['snippet']}" for i, (_, d) in enumerate(scored[:top_k])]
    return "\n".join(lines)


# ---------------------------------------------------------------- weather (mock)
_FAKE_WEATHER = {
    "广州": "多云，18~24℃，东北风 2 级",
    "深圳": "晴，19~25℃，东风 2 级",
    "厦门": "阴，15~20℃，有小雨",
    "北京": "晴，-6~3℃，北风 3 级",
}


def weather(args: dict, ctx: ToolContext) -> str:
    city = args["city"].strip().removesuffix("市")
    if city not in _FAKE_WEATHER:
        return f"暂时没有「{city}」的天气数据（mock 数据只有：{'、'.join(_FAKE_WEATHER)}）"
    return f"{city}今天：{_FAKE_WEATHER[city]}（mock 数据）"


# ---------------------------------------------------------------- todo
# 待办存在 session.state["todos"] 里，所以每个窗口（session）各有各的待办。
def todo(args: dict, ctx: ToolContext) -> str:
    todos: list[dict] = ctx.state.setdefault("todos", [])
    action = args["action"]

    if action == "add":
        content = (args.get("content") or "").strip()
        if not content:
            raise ValueError("add 需要 content")
        next_id = max((t["id"] for t in todos), default=0) + 1
        todos.append({"id": next_id, "content": content, "done": False})
        return f"已添加待办 #{next_id}：{content}"

    if action == "list":
        if not todos:
            return "当前没有待办"
        return "\n".join(f"#{t['id']} [{'x' if t['done'] else ' '}] {t['content']}" for t in todos)

    # done / remove 都需要 id
    if "id" not in args:
        raise ValueError(f"{action} 需要 id")
    item = next((t for t in todos if t["id"] == args["id"]), None)
    if item is None:
        raise ValueError(f"没有编号为 {args['id']} 的待办")
    if action == "done":
        item["done"] = True
        return f"已完成待办 #{item['id']}：{item['content']}"
    todos.remove(item)  # action == "remove"
    return f"已删除待办 #{item['id']}：{item['content']}"


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        name="calculator",
        description="计算数学表达式，支持 + - * / // % ** 和 sqrt/abs/round/log、pi、e。涉及计算时必须用它，不要心算。",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "数学表达式，如 (3+4)*2"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        func=calculator,
    ))
    registry.register(Tool(
        name="search",
        description="搜索资料（mock 实现，只有少量本地数据）。需要查事实时使用。",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词，多个词用空格分隔"},
                "top_k": {"type": "integer", "description": "返回条数，默认 3"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        func=search,
    ))
    registry.register(Tool(
        name="weather",
        description="查询城市今天的天气（mock 数据）。",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名，如 广州"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        func=weather,
    ))
    registry.register(Tool(
        name="todo",
        description="管理当前会话的待办：add 新增（需 content）、list 查看、done 完成（需 id）、remove 删除（需 id）。",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "done", "remove"]},
                "content": {"type": "string", "description": "待办内容，add 时必填"},
                "id": {"type": "integer", "description": "待办编号，done/remove 时必填"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        func=todo,
    ))
    return registry
