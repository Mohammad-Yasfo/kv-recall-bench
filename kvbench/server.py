"""Start and stop a llama-server process for one cache setting."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from .client import Client

# setting label -> (cache type for K, cache type for V)
SETTINGS = {
    "f16": ("f16", "f16"),
    "q8_0": ("q8_0", "q8_0"),
    "q4_0": ("q4_0", "q4_0"),
    "k-q8_0": ("q8_0", "f16"),
    "v-q8_0": ("f16", "q8_0"),
    "k-q4_0": ("q4_0", "f16"),
    "v-q4_0": ("f16", "q4_0"),
}

# One history read can take more than an hour at 32k tokens on CPU. The server
# default is 3600 seconds, so both sides get a 12-hour limit.
REQUEST_TIMEOUT_S = 43200

# llama.cpp prints a line such as
#   "llama_kv_cache: size = 162.00 MiB (4096 cells, 36 layers, 1/1 seqs), K (q4_0): 81.00 MiB, V (q4_0): 81.00 MiB"
# The server README does not document it. The format was checked on build
# b12774; the pattern is kept loose in case other builds differ.
_KV_LINE = re.compile(
    r"K\s*\((?P<k_type>\w+)\):\s*(?P<k_mib>[\d.]+)\s*MiB,\s*"
    r"V\s*\((?P<v_type>\w+)\):\s*(?P<v_mib>[\d.]+)\s*MiB")


def parse_kv_log(text: str) -> dict | None:
    """Return the KV cache types and sizes from a server log, or None."""
    matches = list(_KV_LINE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return {
        "kv_k_type": m["k_type"], "kv_k_mib": float(m["k_mib"]),
        "kv_v_type": m["v_type"], "kv_v_mib": float(m["v_mib"]),
    }


class ServerProcess:
    def __init__(self, binary: str, model: str, setting: str, ctx: int, port: int,
                 log_path: Path, seed: int, batch: int = 2048, ubatch: int = 512,
                 threads: int | None = None, extra_args: list[str] | None = None):
        ctk, ctv = SETTINGS[setting]
        self.args = [
            binary, "-m", model, "-c", str(ctx),
            "-ctk", ctk, "-ctv", ctv,
            # A quantized V cache forces flash attention on. Turn it on for
            # every setting so the cache type is the only difference.
            "-fa", "on",
            "-np", "1", "-b", str(batch), "-ub", str(ubatch),
            "-s", str(seed),
            "--host", "127.0.0.1", "--port", str(port),
            "--jinja", "--no-webui",
            # Turn off the host-RAM prompt cache. It would keep copies of old
            # sessions (8 GB by default) and is a second cache layer that this
            # test does not want between the model and its KV cache.
            "--cache-ram", "0",
            # Verbosity 4 is the lowest level that prints the llama_kv_cache
            # line with the cache types and sizes (checked on build b12774).
            "-lv", "4",
            "-to", str(REQUEST_TIMEOUT_S),
        ]
        if threads:
            self.args += ["-t", str(threads)]
        self.args += list(extra_args or [])
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = Path(log_path)
        self.expected = (ctk, ctv)
        self._proc: subprocess.Popen | None = None
        self._log = None

    def start(self, ready_timeout: float = 900.0) -> Client:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(self.args, stdout=self._log, stderr=subprocess.STDOUT)
        client = Client(self.url, timeout=REQUEST_TIMEOUT_S)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode}. Log tail:\n{self.log_tail()}")
            if client.healthy():
                return client
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"llama-server not ready after {ready_timeout:.0f}s. Log tail:\n{self.log_tail()}")

    def log_text(self) -> str:
        if self._log:
            self._log.flush()
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return ""

    def log_tail(self, lines: int = 25) -> str:
        return "\n".join(self.log_text().splitlines()[-lines:])

    def kv_info(self) -> dict | None:
        return parse_kv_log(self.log_text())

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=30)
        if self._log:
            self._log.close()
            self._log = None
        self._proc = None

    def __enter__(self) -> "ServerProcess":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
