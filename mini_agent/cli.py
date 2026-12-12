"""命令行交互。

    python -m mini_agent            # 有 LLM_API_KEY 用真实模型，没有就用离线规则模型
    python -m mini_agent --offline  # 强制离线演示

命令：
    /new [标题]     新开一个窗口（session）
    /list           列出所有窗口
    /switch <id>    切换到某个窗口继续聊
    /todos          查看当前窗口的待办
    /trace          查看当前窗口最近的执行日志
    /quit           退出
"""

from __future__ import annotations

import argparse
import json
import logging

from .agent import Agent
from .config import AgentConfig
from .context import truncate_summarizer
from .demo_llm import RuleBasedLLM
from .llm import OpenAICompatibleLLM
from .session import SessionBusyError, SessionManager, SessionNotFound
from .trace import Tracer


def build_agent(offline: bool = False) -> Agent:
    config = AgentConfig.from_env()
    sessions = SessionManager(config.session_dir)
    tracer = Tracer(config.trace_dir)
    if offline or not config.llm_api_key:
        print("[提示] 未设置 LLM_API_KEY（或指定了 --offline），使用离线规则模型演示。")
        return Agent(RuleBasedLLM(), sessions=sessions, config=config, tracer=tracer,
                     summarizer=truncate_summarizer)
    llm = OpenAICompatibleLLM(config.llm_base_url, config.llm_api_key, config.llm_model, config.llm_timeout)
    return Agent(llm, sessions=sessions, config=config, tracer=tracer)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="最小可用 Agent")
    parser.add_argument("--offline", action="store_true", help="不调真实模型，用规则模型演示")
    parser.add_argument("--session", help="接着某个已有的 session 聊")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印 debug 日志")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    agent = build_agent(args.offline)
    current = args.session or agent.new_session("窗口1")
    print(f"当前窗口：{current}（输入 /help 查看命令）")

    while True:
        try:
            line = input(f"[{current}] 你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd == "/quit":
                break
            elif cmd == "/help":
                print(__doc__)
            elif cmd == "/new":
                current = agent.new_session(arg or f"窗口{len(agent.sessions.list()) + 1}")
                print(f"已新开窗口：{current}")
            elif cmd == "/list":
                for s in agent.sessions.list():
                    print(f"{s.id}  {s.title}  共 {s.turn_count} 轮")
            elif cmd == "/switch":
                try:
                    agent.sessions.get(arg)
                    current = arg
                    print(f"已切换到：{current}")
                except (SessionNotFound, ValueError):
                    print(f"找不到窗口 {arg}")
            elif cmd == "/todos":
                print(json.dumps(agent.sessions.get(current).state.get("todos", []), ensure_ascii=False, indent=2))
            elif cmd == "/trace":
                for e in agent.tracer.for_session(current)[-15:]:
                    print(json.dumps(e, ensure_ascii=False))
            else:
                print("未知命令，输入 /help 查看")
            continue
        try:
            resp = agent.chat(current, line)
        except SessionBusyError as e:
            print(f"[忙] {e}")
            continue
        for call in resp.tool_calls:
            status = "成功" if call["ok"] else "失败"
            print(f"  · 调用工具 {call['name']} {json.dumps(call['arguments'], ensure_ascii=False)} → {status}")
        print(f"Agent> {resp.answer}")


if __name__ == "__main__":  # pragma: no cover
    main()
