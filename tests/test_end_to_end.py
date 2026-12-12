"""端到端：用离线规则模型把整条链路跑一遍，并检查 trace 落盘、session 落盘。"""

import json
import tempfile
import unittest
from pathlib import Path

from mini_agent import Agent, AgentConfig, SessionManager, Tracer
from mini_agent.context import truncate_summarizer
from mini_agent.demo_llm import RuleBasedLLM


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.agent = Agent(
            RuleBasedLLM(),
            sessions=SessionManager(str(root / "sessions")),
            tracer=Tracer(str(root / "traces")),
            config=AgentConfig(),
            summarizer=truncate_summarizer,
        )
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_flow(self):
        sid = self.agent.new_session()
        r1 = self.agent.chat(sid, "帮我查广州天气，再记个待办：带伞")
        self.assertIn("多云", r1.answer)
        self.assertIn("已添加待办 #1：带伞", r1.answer)

        r2 = self.agent.chat(sid, "算一下 (3+4)*2 - 5")
        self.assertIn("= 9", r2.answer)

        r3 = self.agent.chat(sid, "刚才的结果是多少")  # 纯对话追问，不调工具
        self.assertEqual(r3.tool_calls, [])
        self.assertIn("= 9", r3.answer)

        r4 = self.agent.chat(sid, "看看我的待办")
        self.assertIn("带伞", r4.answer)

        # trace 按 session 写成 JSONL，每行都是合法 JSON
        lines = (self.root / "traces" / f"{sid}.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line)["event"] for line in lines]
        self.assertIn("tool_call", events)
        self.assertEqual(events.count("user_input"), 4)

        # session 落盘，包含待办状态
        saved = json.loads((self.root / "sessions" / f"{sid}.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["turn_count"], 4)
        self.assertEqual(saved["state"]["todos"][0]["content"], "带伞")


if __name__ == "__main__":
    unittest.main()
