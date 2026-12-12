"""Context 管理：记住之前的状态、纯对话追问、带工具追问、思考裁剪、压缩。"""

import unittest

from helpers import all_text, final, make_agent, tool_call

from mini_agent.context import estimate_tokens


class FollowUpTest(unittest.TestCase):
    def test_pure_chat_follow_up(self):
        agent, llm = make_agent([
            final("我叫小 A，是你的助手"),
            final("我刚才说我叫小 A"),
        ])
        sid = agent.new_session()
        agent.chat(sid, "你叫什么名字？")
        agent.chat(sid, "你刚才说你叫什么？")
        seen = all_text(llm.calls[1])
        self.assertIn("你叫什么名字？", seen)  # 上一轮的用户输入
        self.assertIn("我叫小 A，是你的助手", seen)  # 上一轮的回答

    def test_follow_up_using_previous_tool_result(self):
        agent, llm = make_agent([
            tool_call("calculator", expression="15*4"),
            final("15*4 = 60"),
            # 追问：在上一次工具结果的基础上继续算
            tool_call("calculator", expression="60+5"),
            final("再加 5 是 65"),
        ])
        sid = agent.new_session()
        agent.chat(sid, "15 乘 4 是多少")
        resp = agent.chat(sid, "刚才的结果再加 5 呢？")
        self.assertEqual(resp.answer, "再加 5 是 65")
        seen = all_text(llm.calls[2])  # 第 2 轮第一次调用模型时的 context
        self.assertIn("15*4 = 60", seen)  # 上一轮的工具结果还在
        self.assertIn('"expression": "15*4"', seen)  # 上一轮的工具调用也在

    def test_old_thoughts_are_dropped_current_kept(self):
        agent, llm = make_agent([
            final("答案一", thought="第一轮的内心独白"),
            tool_call("todo", action="list"),
            final("答案二"),
        ])
        sid = agent.new_session()
        agent.chat(sid, "问题一")
        agent.chat(sid, "问题二")
        seen = all_text(llm.calls[2])
        self.assertNotIn("第一轮的内心独白", seen)  # 旧轮次的思考删掉
        self.assertIn("需要用 todo", seen)  # 本轮的思考保留，模型知道自己刚才在干什么

    def test_state_is_in_system_prompt(self):
        agent, llm = make_agent([tool_call("todo", action="add", content="写周报"), final("好"), final("嗯")])
        sid = agent.new_session()
        agent.chat(sid, "记待办：写周报")
        agent.chat(sid, "你好")
        system = llm.calls[-1][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("#1 [ ] 写周报", system["content"])

    def test_roles_alternate(self):
        agent, llm = make_agent([
            tool_call("weather", city="广州") + tool_call("weather", city="深圳"),
            final("都查到了"),
        ])
        agent.chat(agent.new_session(), "广州和深圳天气")
        roles = [m["role"] for m in llm.calls[1]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])  # 两个工具结果合并成一条


class CompressionTest(unittest.TestCase):
    def test_compress_when_too_many_turns(self):
        summaries = []

        def fake_summarizer(old, transcript):
            summaries.append(transcript)
            return "摘要：用户问过问题 1 到问题 3"

        script = [final(f"回答{i}") for i in range(1, 7)]
        agent, llm = make_agent(script, summarizer=fake_summarizer, max_history_turns=4, keep_recent_turns=2)
        sid = agent.new_session()
        for i in range(1, 6):
            agent.chat(sid, f"问题{i}")
        session = agent.sessions.get(sid)

        self.assertTrue(summaries)  # 触发过压缩
        self.assertIn("问题1", summaries[0])
        self.assertEqual(session.summary, "摘要：用户问过问题 1 到问题 3")
        # 只保留最近 2 轮原文
        self.assertEqual(sorted({m["turn"] for m in session.messages}), [4, 5])
        # 摘要放进了 system prompt
        last_system = llm.calls[-1][0]["content"]
        self.assertIn("更早对话的摘要", last_system)
        self.assertNotIn("问题1", all_text(llm.calls[-1][1:]))
        compress_events = [e for e in agent.tracer.events if e["event"] == "context_compressed"]
        self.assertTrue(compress_events)

    def test_compress_when_too_many_tokens(self):
        long_text = "很长的内容" * 200
        agent, llm = make_agent(
            [final(long_text), final("好的"), final("第三轮")],
            summarizer=lambda old, t: "压缩后的摘要",
            max_context_tokens=1500, keep_recent_turns=1,
        )
        sid = agent.new_session()
        agent.chat(sid, "说点长的")
        agent.chat(sid, "继续")
        agent.chat(sid, "再继续")
        seen = llm.calls[-1]
        self.assertNotIn(long_text, all_text(seen))
        self.assertIn("压缩后的摘要", seen[0]["content"])
        self.assertLess(sum(estimate_tokens(m["content"]) for m in seen), 1500)

    def test_state_survives_compression(self):
        agent, llm = make_agent(
            [tool_call("todo", action="add", content="交作业"), final("记好了")] + [final("闲聊")] * 5,
            summarizer=lambda old, t: "（摘要）",
            max_history_turns=2, keep_recent_turns=1,
        )
        sid = agent.new_session()
        agent.chat(sid, "记待办：交作业")
        for _ in range(4):
            agent.chat(sid, "随便聊聊")
        seen = all_text(llm.calls[-1])
        self.assertNotIn("记待办：交作业", seen)  # 原话已被压缩掉
        self.assertIn("#1 [ ] 交作业", seen)  # 但待办状态还在

    def test_summarizer_failure_falls_back(self):
        def broken(old, transcript):
            raise RuntimeError("摘要模型挂了")

        agent, llm = make_agent([final(f"回答{i}") for i in range(5)], summarizer=broken,
                                max_history_turns=2, keep_recent_turns=1)
        sid = agent.new_session()
        for i in range(4):
            resp = agent.chat(sid, f"问题{i}")
        self.assertEqual(resp.stop_reason, "final")  # 对话没有中断
        session = agent.sessions.get(sid)
        self.assertIn("问题", session.summary)  # 用了兜底的截断摘要
        event = next(e for e in agent.tracer.events if e["event"] == "context_compressed")
        self.assertIn("fallback", event["summarizer"])

    def test_current_turn_never_compressed(self):
        # 即使本轮自己就很长，也不能把本轮的工具调用和结果拆开压缩掉
        agent, llm = make_agent(
            [tool_call("search", query="Python")] * 3 + [final("完成")],
            summarizer=lambda old, t: "摘要", max_context_tokens=10, keep_recent_turns=1,
        )
        sid = agent.new_session()
        resp = agent.chat(sid, "搜三次")
        self.assertEqual(resp.answer, "完成")
        self.assertEqual(len(agent.sessions.get(sid).messages), 1 + 3 * 2 + 1)


if __name__ == "__main__":
    unittest.main()
