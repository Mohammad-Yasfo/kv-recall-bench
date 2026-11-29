"""Minimal HTTP client for a llama.cpp server. Standard library only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class ServerError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str, timeout: float = 3600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None,
                 timeout: float | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data, method=method,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as err:
            text = err.read().decode("utf-8", errors="replace")
            try:
                return err.code, json.loads(text)
            except json.JSONDecodeError:
                return err.code, {"error": {"message": text}}

    def healthy(self) -> bool:
        try:
            status, body = self._request("GET", "/health", timeout=5)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            return False
        return status == 200 and body.get("status") == "ok"

    def chat(self, messages: list[dict], tools: list[dict], max_tokens: int,
             seed: int, extra: dict | None = None) -> dict:
        body = {
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
            "seed": seed,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "id_slot": 0,
            "stream": False,
        }
        body.update(extra or {})
        status, resp = self._request("POST", "/v1/chat/completions", body)
        if status != 200:
            raise ServerError(f"chat completion failed with HTTP {status}: {resp.get('error', resp)}")
        return resp


def prompt_tokens(resp: dict) -> int:
    """Tokens of the prompt, counting both freshly read and cache-reused ones."""
    t = resp.get("timings") or {}
    if "prompt_n" in t:
        return int(t.get("prompt_n", 0)) + int(t.get("cache_n", 0))
    return int((resp.get("usage") or {}).get("prompt_tokens", 0))
