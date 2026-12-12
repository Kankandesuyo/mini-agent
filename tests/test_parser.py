"""LLM 输出解析：思考 / 工具调用 / 最终答案 / 各种不规范输出。"""

import unittest

from mini_agent.parser import parse_llm_output


class ParserTest(unittest.TestCase):
    def test_tool_call_with_thought(self):
        out = parse_llm_output('<thought>先算一下</thought>\n<tool_call>{"name": "calculator", "arguments": {"expression": "1+2"}}</tool_call>')
        self.assertEqual(out.thought, "先算一下")
        self.assertEqual(len(out.tool_calls), 1)
        self.assertEqual(out.tool_calls[0].name, "calculator")
        self.assertEqual(out.tool_calls[0].arguments, {"expression": "1+2"})
        self.assertIsNone(out.final_answer)
        self.assertIsNone(out.error)

    def test_final_answer(self):
        out = parse_llm_output("<thought>直接答</thought><final_answer>你好！</final_answer>")
        self.assertEqual(out.final_answer, "你好！")
        self.assertEqual(out.tool_calls, [])

    def test_multiple_tool_calls(self):
        raw = ('<tool_call>{"name": "weather", "arguments": {"city": "广州"}}</tool_call>'
               '<tool_call>{"name": "todo", "arguments": {"action": "add", "content": "带伞"}}</tool_call>')
        out = parse_llm_output(raw)
        self.assertEqual([c.name for c in out.tool_calls], ["weather", "todo"])

    def test_json_in_code_fence(self):
        out = parse_llm_output('<tool_call>\n```json\n{"name": "search", "arguments": {"query": "ReAct"}}\n```\n</tool_call>')
        self.assertEqual(out.tool_calls[0].arguments, {"query": "ReAct"})

    def test_missing_arguments_defaults_to_empty(self):
        out = parse_llm_output('<tool_call>{"name": "todo"}</tool_call>')
        self.assertEqual(out.tool_calls[0].arguments, {})

    def test_invalid_json_gives_error(self):
        out = parse_llm_output('<tool_call>{"name": "calculator", "arguments": {expression: 1}}</tool_call>')
        self.assertIsNotNone(out.error)
        self.assertEqual(out.tool_calls, [])

    def test_arguments_must_be_object(self):
        out = parse_llm_output('<tool_call>{"name": "calculator", "arguments": "1+2"}</tool_call>')
        self.assertIn("arguments", out.error)

    def test_unclosed_tool_call(self):
        out = parse_llm_output('<tool_call>{"name": "calculator"')
        self.assertIn("没有闭合", out.error)

    def test_plain_text_is_final_answer(self):
        # 纯聊天模型可能不加标签，直接当成回答
        out = parse_llm_output("今天心情不错！")
        self.assertEqual(out.final_answer, "今天心情不错！")

    def test_only_thought_is_error(self):
        out = parse_llm_output("<thought>我在想……</thought>")
        self.assertIsNotNone(out.error)

    def test_hallucinated_observation_is_dropped(self):
        raw = ('<tool_call>{"name": "calculator", "arguments": {"expression": "2*3"}}</tool_call>\n'
               '<observation>2*3 = 7</observation><final_answer>是 7</final_answer>')
        out = parse_llm_output(raw)
        self.assertEqual(len(out.tool_calls), 1)
        self.assertIsNone(out.final_answer)

    def test_unclosed_final_answer_still_works(self):
        out = parse_llm_output("<final_answer>答案是 42")
        self.assertEqual(out.final_answer, "答案是 42")


if __name__ == "__main__":
    unittest.main()
