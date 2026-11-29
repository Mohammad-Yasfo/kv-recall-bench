"""Run sessions against a llama.cpp server and write one CSV row per question.

For each session the long history is read once (the priming request). Each of
the six questions is then sent as history + question, and the server reuses
the cached history through its prompt cache. `cache_n` in the reply shows how
many tokens were reused, and the runner records whether the reuse happened.

Runs are resumable: rows already in results.csv are skipped.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .client import Client, prompt_tokens
from .scoring import score
from .server import SETTINGS, ServerProcess
from .sessions import Session, build_session

RESULT_FIELDS = [
    "setting", "ctk", "ctv", "depth", "rep", "session", "q_index", "service",
    "value_type", "condition", "expected", "got_tool", "got_value",
    "called_tool", "arg_correct", "miss_label", "position_chars",
    "prefix_tokens", "prompt_n", "cache_n", "cache_reused", "predicted_n",
    "predicted_per_second", "kv_k_type", "kv_k_mib", "kv_v_type", "kv_v_mib",
    "ctx", "model", "timestamp", "reply_text",
]
PREFIX_FIELDS = [
    "setting", "depth", "rep", "session", "session_chars", "prefix_tokens",
    "prompt_n", "cache_n", "prompt_ms", "prompt_per_second", "ctx", "timestamp",
]

PRIME_MESSAGE = {"role": "user", "content": "Reply with OK."}
CALIBRATION_CTX = 8192
CALIBRATION_EXTRA_CHARS = 6000  # about 3,000 tokens on tool-result text


@dataclass
class Config:
    out: Path
    seed: int = 7
    n_lookalikes: int = 10
    max_tokens: int = 256
    ctx_margin: int = 2048
    extra_body: dict = field(default_factory=dict)


@dataclass
class Calibration:
    """Linear map between history size in characters and prompt tokens."""
    a: float            # tokens at zero characters (system prompt, tools, template)
    b: float            # tokens per character
    min_chars: int      # size of a session with no filler
    min_tokens: int     # tokens of a session with no filler

    def budget(self, depth: int) -> int:
        return max(self.min_chars, int((depth - self.a) / self.b))

    def expected_tokens(self, depth: int) -> int:
        return max(self.min_tokens, depth)


class CsvLog:
    def __init__(self, path: Path, fields: list[str]):
        self.path = path
        self.fields = fields
        new = not path.exists() or path.stat().st_size == 0
        self._fh = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=fields)
        if new:
            self._writer.writeheader()
            self._fh.flush()

    def write(self, row: dict) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self.fields})
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _key(setting: str, depth: int, rep: int, session: int, q: int) -> tuple:
    return (setting, int(depth), int(rep), int(session), int(q))


def load_done(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {_key(r["setting"], r["depth"], r["rep"], r["session"], r["q_index"])
                for r in csv.DictReader(fh)}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def prime(client: Client, session: Session, cfg: Config) -> dict:
    """Read the whole history into the KV cache and return the reply."""
    return client.chat(session.messages + [PRIME_MESSAGE], session.tools,
                       max_tokens=1, seed=cfg.seed, extra=cfg.extra_body)


def calibrate(client: Client, cfg: Config) -> Calibration:
    small = build_session(cfg.seed, 0, 0, 0, cfg.n_lookalikes)
    large = build_session(cfg.seed, 0, 0, small.chars + CALIBRATION_EXTRA_CHARS, cfg.n_lookalikes)
    t_small = prompt_tokens(prime(client, small, cfg))
    t_large = prompt_tokens(prime(client, large, cfg))
    if t_large <= t_small:
        raise RuntimeError(
            f"calibration failed: {t_small} tokens for the small probe, {t_large} for the large one")
    b = (t_large - t_small) / (large.chars - small.chars)
    return Calibration(a=t_small - b * small.chars, b=b, min_chars=small.chars, min_tokens=t_small)


def load_calibration(path: Path) -> Calibration | None:
    if not path.exists():
        return None
    return Calibration(**json.loads(path.read_text(encoding="utf-8")))


def run_cell(client: Client, cfg: Config, cal: Calibration, setting: str, depth: int,
             rep: int, n_sessions: int, ctx: int, kv: dict, model: str,
             results: CsvLog, prefixes: CsvLog, done: set[tuple]) -> int:
    """Run every missing question of one (setting, depth, rep) cell."""
    ctk, ctv = SETTINGS[setting]
    budget = cal.budget(depth)
    written = 0
    for idx in range(n_sessions):
        todo = [q for q in range(6) if _key(setting, depth, rep, idx, q) not in done]
        if not todo:
            continue
        session = build_session(cfg.seed, depth, idx, budget, cfg.n_lookalikes)
        reply = prime(client, session, cfg)
        prefix_tokens = prompt_tokens(reply)
        t = reply.get("timings") or {}
        prefixes.write({
            "setting": setting, "depth": depth, "rep": rep, "session": idx,
            "session_chars": session.chars, "prefix_tokens": prefix_tokens,
            "prompt_n": t.get("prompt_n", ""), "cache_n": t.get("cache_n", ""),
            "prompt_ms": t.get("prompt_ms", ""),
            "prompt_per_second": t.get("prompt_per_second", ""),
            "ctx": ctx, "timestamp": _now(),
        })
        correct = 0
        for q in todo:
            target = session.planted[q]
            reply = client.chat(session.messages + [session.question(q)], session.tools,
                                max_tokens=cfg.max_tokens, seed=cfg.seed, extra=cfg.extra_body)
            s = score(target, session.planted, reply, session.record_values)
            t = reply.get("timings") or {}
            cache_n = int(t.get("cache_n", 0) or 0)
            results.write({
                "setting": setting, "ctk": ctk, "ctv": ctv, "depth": depth, "rep": rep,
                "session": idx, "q_index": q, "service": target.service,
                "value_type": target.value_type, "condition": target.condition,
                "expected": target.value, "got_tool": s["got_tool"], "got_value": s["got_value"],
                "called_tool": int(s["called_tool"]), "arg_correct": int(s["arg_correct"]),
                "miss_label": s["miss_label"], "position_chars": target.position_chars,
                "prefix_tokens": prefix_tokens, "prompt_n": t.get("prompt_n", ""),
                "cache_n": cache_n, "cache_reused": int(cache_n >= 0.9 * prefix_tokens),
                "predicted_n": t.get("predicted_n", ""),
                "predicted_per_second": t.get("predicted_per_second", ""),
                **kv, "ctx": ctx, "model": model, "timestamp": _now(),
                "reply_text": s["reply_text"],
            })
            done.add(_key(setting, depth, rep, idx, q))
            correct += int(s["arg_correct"])
            written += 1
        print(f"  {setting} depth={depth} rep={rep} session={idx}: "
              f"{prefix_tokens} tokens, {correct}/{len(todo)} correct", flush=True)
    return written


def run_grid(cfg: Config, settings: list[str], depths: list[int], n_sessions: int, rep: int,
             llama_server: str | None = None, model: str | None = None, url: str | None = None,
             port: int = 8099, threads: int | None = None, batch: int = 2048, ubatch: int = 512,
             server_args: list[str] | None = None) -> int:
    """Run the grid. With `url`, an already running server is used for one setting."""
    for s in settings:
        if s not in SETTINGS:
            raise ValueError(f"unknown setting {s!r}; choose from {sorted(SETTINGS)}")
    if url and len(settings) != 1:
        raise ValueError("with --url the server is fixed, so pass exactly one setting")
    if not url and not (llama_server and model):
        raise ValueError("pass --llama-server and --model, or --url for a running server")

    cfg.out.mkdir(parents=True, exist_ok=True)
    model_name = Path(model).name if model else "external"

    def launch(setting: str, ctx: int, tag: str) -> ServerProcess:
        return ServerProcess(llama_server, model, setting, ctx, port,
                             cfg.out / "logs" / f"{tag}.log", cfg.seed, batch, ubatch,
                             threads, server_args)

    cal_path = cfg.out / "calibration.json"
    cal = load_calibration(cal_path)
    if cal is None:
        print("calibrating characters per token", flush=True)
        if url:
            cal = calibrate(Client(url), cfg)
        else:
            with launch("f16", CALIBRATION_CTX, "calibration") as srv:
                cal = calibrate(srv.start(), cfg)
        cal_path.write_text(json.dumps(asdict(cal), indent=2), encoding="utf-8")
    print(f"calibration: {cal.b:.4f} tokens per character, {cal.min_tokens} tokens with no filler", flush=True)

    (cfg.out / "run_meta.json").write_text(json.dumps({
        "seed": cfg.seed, "n_lookalikes": cfg.n_lookalikes, "max_tokens": cfg.max_tokens,
        "ctx_margin": cfg.ctx_margin, "extra_body": cfg.extra_body, "model": model_name,
        "batch": batch, "ubatch": ubatch, "threads": threads, "server_args": server_args or [],
        "updated": _now(),
    }, indent=2), encoding="utf-8")

    results_path = cfg.out / "results.csv"
    done = load_done(results_path)
    results = CsvLog(results_path, RESULT_FIELDS)
    prefixes = CsvLog(cfg.out / "prefix.csv", PREFIX_FIELDS)
    written = 0
    try:
        # Small depths first, so the cheap cells finish before the costly ones.
        for depth in sorted(depths):
            ctx = cal.expected_tokens(depth) + cfg.ctx_margin
            if depth < cal.min_tokens:
                print(f"note: depth {depth} is below the {cal.min_tokens} tokens of a session "
                      f"with no filler; sessions will be about {cal.min_tokens} tokens", flush=True)
            for setting in settings:
                missing = sum(1 for i in range(n_sessions) for q in range(6)
                              if _key(setting, depth, rep, i, q) not in done)
                if not missing:
                    print(f"{setting} depth={depth} rep={rep}: already complete", flush=True)
                    continue
                print(f"{setting} depth={depth} rep={rep}: {missing} questions to run", flush=True)
                if url:
                    written += run_cell(Client(url), cfg, cal, setting, depth, rep, n_sessions,
                                        ctx, {}, model_name, results, prefixes, done)
                    continue
                with launch(setting, ctx, f"{setting}_d{depth}_r{rep}") as srv:
                    client = srv.start()
                    kv = srv.kv_info()
                    if kv is None:
                        print("  warning: no KV cache line found in the server log; "
                              "cache type is unverified", flush=True)
                        kv = {}
                    elif (kv["kv_k_type"], kv["kv_v_type"]) != srv.expected:
                        raise RuntimeError(
                            f"server reports K={kv['kv_k_type']} V={kv['kv_v_type']} but "
                            f"{srv.expected} was requested; see {srv.log_path}")
                    written += run_cell(client, cfg, cal, setting, depth, rep, n_sessions,
                                        ctx, kv, model_name, results, prefixes, done)
    finally:
        results.close()
        prefixes.close()
    return written
