"""Agent 主循环：直接回复、调工具、多工具、最大步数、异常处理、trace。"""

import unittest

from helpers import all_text, final, make_agent, tool_call

from mini_agent import LLMError


class AgentLoopTest(unittest.TestCase):
    def test_direct_reply_without_tools(self):
        agent, llm = make_agent([final("你好，我是助手")])
        sid = agent.new_session()
        resp = agent.chat(sid, "你好")
        self.assertEqual(resp.answer, "你好，我是助手")
        self.assertEqual(resp.stop_reason, "final")
        self.assertEqual(resp.steps, 1)
        self.assertEqual(resp.tool_calls, [])

    def test_tool_call_then_answer(self):
        agent, llm = make_agent([tool_call("calculator", expression="12*12"), final("结果是 144")])
        sid = agent.new_session()
        resp = agent.chat(sid, "12 乘 12 是多少")
        self.assertEqual(resp.answer, "结果是 144")
        self.assertEqual(resp.steps, 2)
        self.assertEqual(resp.tool_calls, [{"name": "calculator", "arguments": {"expression": "12*12"}, "ok": True}])
        # 第二次调用模型时，模型必须看到工具结果
        self.assertIn("12*12 = 144", all_text(llm.calls[1]))
        self.assertIn('status="ok"', all_text(llm.calls[1]))

    def test_multiple_tools_in_one_step(self):
        two_calls = tool_call("weather", city="广州") + "\n" + tool_call("todo", action="add", content="带伞")
        agent, llm = make_agent([two_calls, final("已查天气并记好待办")])
        sid = agent.new_session()
        resp = agent.chat(sid, "查广州天气，再记个待办：带伞")
        self.assertEqual([c["name"] for c in resp.tool_calls], ["weather", "todo"])
        self.assertEqual(agent.sessions.get(sid).state["todos"][0]["content"], "带伞")
        seen = all_text(llm.calls[1])
        self.assertIn("多云", seen)
        self.assertIn("已添加待办 #1", seen)

    def test_tool_error_is_fed_back_and_model_recovers(self):
        agent, llm = make_agent([
            tool_call("calculator", expression="1/0"),
            final("除数不能为 0"),
        ])
        resp = agent.chat(agent.new_session(), "1 除以 0")
        self.assertEqual(resp.answer, "除数不能为 0")
        self.assertFalse(resp.tool_calls[0]["ok"])
        self.assertIn('status="error"', all_text(llm.calls[1]))

    def test_unknown_tool_and_bad_args(self):
        agent, llm = make_agent([
            tool_call("translate", text="hi"),
            tool_call("todo", action="add"),  # 缺 content
            final("抱歉没办到"),
        ])
        resp = agent.chat(agent.new_session(), "随便")
        self.assertEqual(resp.answer, "抱歉没办到")
        self.assertIn("没有名为 'translate'", all_text(llm.calls[1]))
        self.assertIn("add 需要 content", all_text(llm.calls[2]))

    def test_format_error_self_correction(self):
        agent, llm = make_agent([
            '<tool_call>{"name": "calculator", "arguments": {bad json}}</tool_call>',
            tool_call("calculator", expression="2+2"),
            final("等于 4"),
        ])
        resp = agent.chat(agent.new_session(), "2+2")
        self.assertEqual(resp.answer, "等于 4")
        self.assertIn("输出格式错误", all_text(llm.calls[1]))

    def test_max_steps(self):
        agent, llm = make_agent([tool_call("todo", action="list")] * 10, max_steps=3)
        resp = agent.chat(agent.new_session(), "一直查")
        self.assertEqual(resp.stop_reason, "max_steps")
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("3 步", resp.answer)

    def test_llm_retry_then_success(self):
        agent, llm = make_agent([LLMError("超时"), final("好了")], llm_max_retries=2)
        resp = agent.chat(agent.new_session(), "在吗")
        self.assertEqual(resp.answer, "好了")
        self.assertEqual(len(llm.calls), 2)

    def test_llm_keeps_failing(self):
        agent, llm = make_agent([LLMError("挂了")] * 5, llm_max_retries=2)
        sid = agent.new_session()
        resp = agent.chat(sid, "在吗")
        self.assertEqual(resp.stop_reason, "llm_error")
        self.assertEqual(len(llm.calls), 3)  # 1 次 + 2 次重试
        # 出错也会写入 session，下一轮依然能继续聊
        llm.script = [final("恢复了")]
        self.assertEqual(agent.chat(sid, "现在呢").answer, "恢复了")

    def test_empty_input(self):
        agent, llm = make_agent([])
        resp = agent.chat(agent.new_session(), "   ")
        self.assertEqual(resp.stop_reason, "empty_input")
        self.assertEqual(llm.calls, [])

    def test_long_tool_output_is_truncated(self):
        agent, llm = make_agent([tool_call("search", query="Python"), final("ok")], max_tool_output_chars=10)
        agent.chat(agent.new_session(), "搜 Python")
        self.assertIn("已截断", all_text(llm.calls[1]))

    def test_trace_records_every_step(self):
        agent, llm = make_agent([tool_call("calculator", expression="1+1"), final("2")])
        sid = agent.new_session()
        agent.chat(sid, "1+1")
        events = [e["event"] for e in agent.tracer.for_session(sid)]
        self.assertEqual(events, [
            "user_input", "llm_call", "llm_output", "tool_call", "tool_result",
            "llm_call", "llm_output", "final_answer",
        ])
        tool_result = next(e for e in agent.tracer.events if e["event"] == "tool_result")
        self.assertTrue(tool_result["ok"])
        self.assertIn("duration_ms", tool_result)
        self.assertEqual(tool_result["turn"], 1)


if __name__ == "__main__":
    unittest.main()
