"""A stand-in for llama-server, used to test the harness without a model.

It answers each final request by reading the planted value out of the history,
so a correct harness scores 100% against it. `error_rate` makes it corrupt one
character of the value for a deterministic share of services, and
`no_call_rate` makes it answer in text, so the miss labels can be tested too.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .sessions import ANSWER_TOOL, QUESTIONS

_QUESTION_MARKERS = {vt: QUESTIONS[vt].split("{service}")[0] for vt in QUESTIONS}


def _tokens(message: dict) -> int:
    size = len(message.get("content") or "")
    for call in message.get("tool_calls") or []:
        size += len(call["function"]["name"]) + len(call["function"]["arguments"])
    return size // 4 + 4


def _fraction(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class MockLlamaServer:
    def __init__(self, port: int = 0, error_rate: float = 0.0, no_call_rate: float = 0.0):
        self.error_rate = error_rate
        self.no_call_rate = no_call_rate
        self._last_messages: list[dict] = []
        self._lock = threading.Lock()
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def _send(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path in ("/health", "/v1/health"):
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/tokenize":
                    self._send(200, {"tokens": list(range(len(body.get("content", "")) // 4))})
                elif self.path == "/v1/chat/completions":
                    self._send(200, mock.complete(body))
                else:
                    self._send(404, {"error": {"message": "not found"}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ behaviour

    def complete(self, body: dict) -> dict:
        messages = body.get("messages", [])
        tool_tokens = 40 * len(body.get("tools") or [])
        with self._lock:
            shared = 0
            for old, new in zip(self._last_messages, messages):
                if old != new:
                    break
                shared += 1
            self._last_messages = messages
        cache_n = sum(_tokens(m) for m in messages[:shared]) + (tool_tokens if shared else 0)
        total = sum(_tokens(m) for m in messages) + tool_tokens
        message = self._answer(messages) if body.get("max_tokens", 0) > 1 else {"role": "assistant", "content": ""}
        predicted = 1 if body.get("max_tokens", 0) <= 1 else 24
        prompt_n = total - cache_n
        return {
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": total, "completion_tokens": predicted,
                      "total_tokens": total + predicted},
            "timings": {
                "cache_n": cache_n, "prompt_n": prompt_n,
                "prompt_ms": prompt_n * 10.0, "prompt_per_token_ms": 10.0, "prompt_per_second": 100.0,
                "predicted_n": predicted, "predicted_ms": predicted * 50.0,
                "predicted_per_token_ms": 50.0, "predicted_per_second": 20.0,
            },
        }

    def _answer(self, messages: list[dict]) -> dict:
        question = messages[-1].get("content") or ""
        value_type = next((vt for vt, marker in _QUESTION_MARKERS.items()
                           if question.startswith(marker)), None)
        record = None
        if value_type:
            for m in messages:
                if m.get("role") != "tool":
                    continue
                try:
                    data = json.loads(m.get("content") or "")
                except json.JSONDecodeError:
                    continue
                if not (isinstance(data, dict) and "instance_id" in data and data.get("service")):
                    continue
                name = data["service"]
                if f" {name}." in question or f" {name} " in question:
                    record = data
                    break
        if record is None or _fraction("call:" + question) < self.no_call_rate:
            return {"role": "assistant", "content": "I could not find that value."}
        value = record[value_type]
        if _fraction("err:" + question) < self.error_rate:
            last = value[-1]
            value = value[:-1] + ("7" if last != "7" else "3")
        tool, param = ANSWER_TOOL[value_type]
        args = {param: value}
        if tool == "set_price_alarm":
            args = {"service": record["service"], param: value}
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_answer", "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)}}]}

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "MockLlamaServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def serve_forever(self) -> None:
        self._httpd.serve_forever()
