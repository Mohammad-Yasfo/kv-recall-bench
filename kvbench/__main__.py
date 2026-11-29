"""Command line: python -m kvbench {run,report,show-session,mock}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .report import build_report, read_csv
from .runner import Config, run_grid
from .server import SETTINGS
from .sessions import build_session


def _csv_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a grid of cache settings and depths")
    run.add_argument("--out", required=True, type=Path, help="directory for results and logs")
    run.add_argument("--settings", default="f16,q8_0,q4_0",
                     help=f"comma-separated cache settings from {sorted(SETTINGS)}")
    run.add_argument("--depths", default="2000,8000,32000", help="comma-separated token depths")
    run.add_argument("--sessions", type=int, default=40, help="sessions per cell")
    run.add_argument("--rep", type=int, default=1, help="repetition number; 2 gives the noise floor run")
    run.add_argument("--llama-server", help="path to the llama-server binary")
    run.add_argument("--model", help="path to the GGUF model")
    run.add_argument("--url", help="use an already running server (exactly one setting)")
    run.add_argument("--port", type=int, default=8099)
    run.add_argument("--threads", type=int)
    run.add_argument("--batch", type=int, default=2048)
    run.add_argument("--ubatch", type=int, default=512)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--lookalikes", type=int, default=10, help="look-alike values per target")
    run.add_argument("--max-tokens", type=int, default=256)
    run.add_argument("--ctx-margin", type=int, default=2048)
    run.add_argument("--extra-body", default="{}",
                     help="JSON merged into every chat request, for model-specific options")
    run.add_argument("--no-prompt-cache", action="store_true",
                     help="re-read the whole history for every question (equivalence check)")
    run.add_argument("--server-arg", action="append", default=[],
                     help="extra argument passed to llama-server; repeat for several")

    rep = sub.add_parser("report", help="print the tables for a results directory")
    rep.add_argument("--out", required=True, type=Path)
    rep.add_argument("--baseline", default="f16")
    rep.add_argument("--model-gb", type=float, help="RAM used by the model weights")
    rep.add_argument("--instance-ram-gb", type=float)
    rep.add_argument("--price-per-hour", type=float)
    rep.add_argument("--write", action="store_true", help="also write report.md in the directory")

    show = sub.add_parser("show-session", help="print one generated session as JSON")
    show.add_argument("--depth", type=int, default=2000)
    show.add_argument("--index", type=int, default=0)
    show.add_argument("--seed", type=int, default=7)
    show.add_argument("--chars", type=int, default=0, help="size budget in characters")
    show.add_argument("--lookalikes", type=int, default=10)

    mock = sub.add_parser("mock", help="serve the mock server for a dry run")
    mock.add_argument("--port", type=int, default=8099)
    mock.add_argument("--error-rate", type=float, default=0.0)
    mock.add_argument("--no-call-rate", type=float, default=0.0)

    args = parser.parse_args(argv)

    if args.command == "run":
        extra_body = json.loads(args.extra_body)
        if args.no_prompt_cache:
            extra_body["cache_prompt"] = False
        cfg = Config(out=args.out, seed=args.seed, n_lookalikes=args.lookalikes,
                     max_tokens=args.max_tokens, ctx_margin=args.ctx_margin,
                     extra_body=extra_body)
        written = run_grid(cfg, _csv_list(args.settings), [int(d) for d in _csv_list(args.depths)],
                           args.sessions, args.rep, llama_server=args.llama_server,
                           model=args.model, url=args.url, port=args.port, threads=args.threads,
                           batch=args.batch, ubatch=args.ubatch, server_args=args.server_arg)
        print(f"{written} rows written to {args.out / 'results.csv'}")
        return 0

    if args.command == "report":
        text = build_report(read_csv(args.out / "results.csv"), read_csv(args.out / "prefix.csv"),
                            args.baseline, args.model_gb, args.instance_ram_gb, args.price_per_hour)
        print(text)
        if args.write:
            (args.out / "report.md").write_text(text, encoding="utf-8")
        return 0

    if args.command == "show-session":
        s = build_session(args.seed, args.depth, args.index, args.chars, args.lookalikes)
        print(json.dumps({
            "chars": s.chars,
            "planted": [p.__dict__ for p in s.planted],
            "questions": [s.question(i)["content"] for i in range(len(s.planted))],
            "messages": s.messages,
        }, indent=2))
        return 0

    if args.command == "mock":
        from .mock_server import MockLlamaServer  # not needed on a benchmark host
        server = MockLlamaServer(args.port, args.error_rate, args.no_call_rate)
        print(f"mock server on {server.url}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
