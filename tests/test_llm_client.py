"""真实模型客户端：用本地假 HTTP 服务测试请求格式、响应解析和错误处理（不访问外网、不需要真密钥）。"""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from mini_agent import LLMError, OpenAICompatibleLLM


class _Handler(BaseHTTPRequestHandler):
    received = []
    mode = "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.received.append({"path": self.path, "auth": self.headers["Authorization"], "body": body})
        if _Handler.mode == "error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "server down"}')
            return
        payload = {"choices": [{"message": {"content": "<final_answer>pong</final_answer>"}}]}
        if _Handler.mode == "bad":
            payload = {"unexpected": True}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # 不往测试输出里打访问日志
        pass


class OpenAIClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _Handler.received.clear()
        _Handler.mode = "ok"
        self.llm = OpenAICompatibleLLM(self.base, "test-key", "test-model", timeout=5)

    def test_request_and_response(self):
        out = self.llm.chat([{"role": "user", "content": "ping"}])
        self.assertEqual(out, "<final_answer>pong</final_answer>")
        req = _Handler.received[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["auth"], "Bearer test-key")
        self.assertEqual(req["body"]["model"], "test-model")
        self.assertIn("<observation", req["body"]["stop"])

    def test_http_error(self):
        _Handler.mode = "error"
        with self.assertRaises(LLMError):
            self.llm.chat([{"role": "user", "content": "ping"}])

    def test_bad_response_shape(self):
        _Handler.mode = "bad"
        with self.assertRaises(LLMError):
            self.llm.chat([{"role": "user", "content": "ping"}])

    def test_missing_key_rejected(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleLLM(self.base, "", "m")


if __name__ == "__main__":
    unittest.main()
