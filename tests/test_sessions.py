"""Session 管理：多窗口互相独立、可以随时续聊、进程重启后续聊、同一窗口忙时拒绝新消息。"""

import tempfile
import threading
import unittest

from helpers import all_text, final, make_agent, tool_call

from mini_agent import Agent, AgentConfig, ScriptedLLM, SessionBusyError, SessionManager, SessionNotFound


class SessionTest(unittest.TestCase):
    def test_two_windows_are_independent(self):
        """题目里的例子：窗口 1 查天气记待办，窗口 2 写周报记待办，互不影响。"""
        agent, llm = make_agent([
            # 窗口 1 第 1 轮
            tool_call("weather", city="广州") + tool_call("todo", action="add", content="带伞"),
            final("广州多云，已记待办：带伞"),
            # 窗口 2 第 1 轮
            tool_call("todo", action="add", content="周五前交周报"),
            final("周报写好了，已记待办"),
            # 回到窗口 1 第 2 轮
            tool_call("todo", action="list"),
            final("你有 1 条待办：带伞"),
        ])
        w1 = agent.new_session("窗口1")
        w2 = agent.new_session("窗口2")
        agent.chat(w1, "查一下广州天气，记个待办提醒我带伞")
        agent.chat(w2, "帮我写周报，记个待办周五前交")
        resp = agent.chat(w1, "我有哪些待办？")

        s1, s2 = agent.sessions.get(w1), agent.sessions.get(w2)
        self.assertEqual([t["content"] for t in s1.state["todos"]], ["带伞"])
        self.assertEqual([t["content"] for t in s2.state["todos"]], ["周五前交周报"])
        self.assertEqual(s1.turn_count, 2)
        self.assertEqual(s2.turn_count, 1)
        self.assertIn("#1 [ ] 带伞", resp.answer + all_text(llm.calls[-1]))
        # 窗口 1 续聊时，模型看到的 context 里不能出现窗口 2 的内容
        self.assertNotIn("周报", all_text(llm.calls[-1]))
        self.assertNotIn("周报", all_text(llm.calls[-2]))

    def test_resume_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = make_agent([tool_call("todo", action="add", content="买牛奶"), final("记好了")], storage_dir=tmp)
            sid = agent.new_session()
            agent.chat(sid, "记个待办：买牛奶")

            # 模拟进程重启：新建 SessionManager 和 Agent，只靠磁盘上的文件
            llm2 = ScriptedLLM([final("你之前让我记了买牛奶")])
            agent2 = Agent(llm2, sessions=SessionManager(tmp), config=AgentConfig())
            resp = agent2.chat(sid, "我之前让你记了什么？")
            self.assertEqual(resp.answer, "你之前让我记了买牛奶")
            seen = all_text(llm2.calls[0])
            self.assertIn("买牛奶", seen)  # 历史和待办状态都恢复了
            self.assertIn("#1 [ ] 买牛奶", seen)
            self.assertEqual(agent2.sessions.get(sid).turn_count, 2)

    def test_list_sessions_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            m1 = SessionManager(tmp)
            a, b = m1.create("a"), m1.create("b")
            ids = {s.id for s in SessionManager(tmp).list()}
            self.assertEqual(ids, {a.id, b.id})

    def test_unknown_session(self):
        agent, _ = make_agent([])
        with self.assertRaises(SessionNotFound):
            agent.chat("doesnotexist", "hi")
        with self.assertRaises(SessionNotFound):
            SessionManager(tempfile.gettempdir()).get("../etc")  # 不允许路径穿越

    def test_busy_session_rejects_new_message_but_other_sessions_work(self):
        entered, release = threading.Event(), threading.Event()

        def slow_llm(messages):
            entered.set()
            release.wait(timeout=5)
            return final("慢慢答完了")

        agent, llm = make_agent([slow_llm, final("窗口 2 正常")])
        w1, w2 = agent.new_session(), agent.new_session()
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("r", agent.chat(w1, "一个很慢的问题")))
        t.start()
        entered.wait(timeout=5)

        with self.assertRaises(SessionBusyError):
            agent.chat(w1, "插一句")  # 同一个窗口正忙
        self.assertEqual(agent.chat(w2, "你好").answer, "窗口 2 正常")  # 别的窗口不受影响

        release.set()
        t.join(timeout=5)
        self.assertEqual(result["r"].answer, "慢慢答完了")


if __name__ == "__main__":
    unittest.main()
