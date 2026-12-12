"""工具注册机制、参数校验、各个内置工具。"""

import unittest

from mini_agent import Tool, ToolContext, ToolRegistry, build_default_registry
from mini_agent.tools import validate_args


def ctx(state=None):
    return ToolContext(session_id="test", state=state if state is not None else {})


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.registry = build_default_registry()

    def test_default_tools_registered_with_schema(self):
        self.assertEqual(set(self.registry.names()), {"calculator", "search", "weather", "todo"})
        for schema in self.registry.schemas():
            self.assertTrue(schema["description"])
            self.assertEqual(schema["parameters"]["type"], "object")
        # Schema 会写进 prompt，给模型看
        self.assertIn('"name": "todo"', self.registry.render_for_prompt())

    def test_register_with_decorator(self):
        reg = ToolRegistry()

        @reg.tool("echo", "原样返回", {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
        def echo(args, ctx):
            return args["text"]

        result = reg.execute("echo", {"text": "hi"}, ctx())
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "hi")

    def test_duplicate_name_rejected(self):
        reg = ToolRegistry()
        tool = Tool("a", "d", {"type": "object", "properties": {}}, lambda a, c: "x")
        reg.register(tool)
        with self.assertRaises(ValueError):
            reg.register(tool)

    def test_non_object_schema_rejected(self):
        with self.assertRaises(ValueError):
            ToolRegistry().register(Tool("a", "d", {"type": "string"}, lambda a, c: "x"))

    def test_unknown_tool(self):
        result = self.registry.execute("nope", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("没有名为", result.content)

    def test_schema_validation(self):
        schema = self.registry.get("todo").parameters
        self.assertEqual(validate_args(schema, {"action": "list"}), [])
        self.assertTrue(validate_args(schema, {}))  # 缺 action
        self.assertTrue(validate_args(schema, {"action": "fly"}))  # 不在 enum 里
        self.assertTrue(validate_args(schema, {"action": "done", "id": "1"}))  # 类型错
        self.assertTrue(validate_args(schema, {"action": "done", "id": True}))  # bool 不算 integer
        self.assertTrue(validate_args(schema, {"action": "list", "extra": 1}))  # 多余参数

    def test_invalid_args_not_executed(self):
        result = self.registry.execute("calculator", {"expr": "1+1"}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("参数错误", result.content)

    def test_tool_exception_is_caught(self):
        reg = ToolRegistry()
        reg.register(Tool("boom", "总是报错", {"type": "object", "properties": {}}, lambda a, c: 1 / 0))
        result = reg.execute("boom", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("ZeroDivisionError", result.content)


class CalculatorTest(unittest.TestCase):
    def setUp(self):
        self.reg = build_default_registry()

    def calc(self, expr):
        return self.reg.execute("calculator", {"expression": expr}, ctx())

    def test_basic(self):
        self.assertEqual(self.calc("(3+4)*2").content, "(3+4)*2 = 14")
        self.assertEqual(self.calc("2^10").content, "2^10 = 1024")
        self.assertEqual(self.calc("sqrt(16) + pi*0").content, "sqrt(16) + pi*0 = 4")
        self.assertIn("2.5", self.calc("5/2").content)

    def test_division_by_zero(self):
        result = self.calc("1/0")
        self.assertFalse(result.ok)
        self.assertIn("ZeroDivisionError", result.content)

    def test_rejects_code_injection(self):
        for evil in ["__import__('os').system('ls')", "open('x')", "().__class__", "9**9**9"]:
            self.assertFalse(self.calc(evil).ok, evil)

    def test_syntax_error(self):
        self.assertFalse(self.calc("1+").ok)


class OtherToolsTest(unittest.TestCase):
    def setUp(self):
        self.reg = build_default_registry()

    def test_search_mock(self):
        result = self.reg.execute("search", {"query": "ReAct"}, ctx())
        self.assertTrue(result.ok)
        self.assertIn("ReAct", result.content)
        empty = self.reg.execute("search", {"query": "不存在的东西xyz"}, ctx())
        self.assertIn("没有找到", empty.content)

    def test_weather_mock(self):
        self.assertIn("多云", self.reg.execute("weather", {"city": "广州市"}, ctx()).content)
        self.assertIn("暂时没有", self.reg.execute("weather", {"city": "火星"}, ctx()).content)

    def test_todo_lifecycle(self):
        state = {}
        run = lambda **a: self.reg.execute("todo", a, ctx(state))
        self.assertIn("#1", run(action="add", content="写周报").content)
        self.assertIn("#2", run(action="add", content="查天气").content)
        self.assertTrue(run(action="done", id=1).ok)
        self.assertTrue(run(action="remove", id=2).ok)
        self.assertEqual(run(action="list").content, "#1 [x] 写周报")
        self.assertEqual(state["todos"], [{"id": 1, "content": "写周报", "done": True}])

    def test_todo_errors(self):
        state = {}
        self.assertFalse(self.reg.execute("todo", {"action": "add"}, ctx(state)).ok)
        self.assertFalse(self.reg.execute("todo", {"action": "done"}, ctx(state)).ok)
        self.assertFalse(self.reg.execute("todo", {"action": "done", "id": 99}, ctx(state)).ok)


if __name__ == "__main__":
    unittest.main()
