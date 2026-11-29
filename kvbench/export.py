"""Print results in a compact form that fits an EC2 serial console.

A benchmark host with no SSH key, IAM role or bucket can still report through
its serial console, which keeps the last 64 KB. Two forms are printed:

- live rows: one `KVROW` line per answered question and one `KVPFX` line per
  history read, as soon as they exist;
- dumps: every row so far, gzipped and base64-encoded between `KVDUMP BEGIN`
  and `KVDUMP END`, with a SHA-256 so the reader can tell a complete dump from
  a damaged one.

Columns that can be rebuilt from the session generator (service, expected
value, condition) are left out. `kvbench.collect` restores them.
"""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import sys
import time
from pathlib import Path

RESULT_COLS = [
    "setting", "depth", "rep", "session", "q_index", "called_tool", "arg_correct",
    "miss_label", "got_tool", "got_value", "prefix_tokens", "prompt_n", "cache_n",
    "predicted_n", "predicted_per_second", "kv_k_mib", "kv_v_mib", "ctx", "timestamp",
]
PREFIX_COLS = [
    "setting", "depth", "rep", "session", "session_chars", "prefix_tokens",
    "prompt_n", "cache_n", "prompt_ms", "ctx", "timestamp",
]
CHUNK = 100


def _clean(value: object) -> str:
    return " ".join(str(value if value is not None else "").split())[:80]


def compact(path: Path, cols: list[str]) -> list[str]:
    """One CSV-encoded line per row of `path`, restricted to `cols`."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    lines = []
    for row in rows:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="").writerow([_clean(row.get(c)) for c in cols])
        lines.append(buf.getvalue())
    return lines


def dump_lines(out: Path, tag: str) -> list[str]:
    text = ("R\n" + "\n".join(compact(out / "results.csv", RESULT_COLS))
            + "\nP\n" + "\n".join(compact(out / "prefix.csv", PREFIX_COLS)) + "\n")
    raw = gzip.compress(text.encode("utf-8"), 9)
    b64 = base64.b64encode(raw).decode("ascii")
    chunks = [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)]
    return ([f"KVDUMP BEGIN {tag} {hashlib.sha256(raw).hexdigest()} {len(chunks)}"]
            + [f"KVD {tag} {i} {c}" for i, c in enumerate(chunks)]
            + [f"KVDUMP END {tag}"])


def watch(out: Path, console: Path, interval: float) -> None:
    """Forever: write rows that appeared since the last look to `console`."""
    seen = {"KVPFX": 0, "KVROW": 0}
    sources = (("KVPFX", "prefix.csv", PREFIX_COLS), ("KVROW", "results.csv", RESULT_COLS))
    while True:
        for prefix, name, cols in sources:
            lines = compact(out / name, cols)
            new = lines[seen[prefix]:]
            if new:
                with open(console, "a", encoding="utf-8") as fh:
                    fh.write("".join(f"{prefix} {line}\n" for line in new))
                seen[prefix] = len(lines)
        time.sleep(interval)


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "watch":
        watch(Path(argv[1]), Path(argv[2]), float(argv[3]) if len(argv) > 3 else 30.0)
        return 0
    if len(argv) == 3 and argv[0] == "dump":
        print("\n".join(dump_lines(Path(argv[1]), argv[2])))
        return 0
    print("usage: python -m kvbench.export watch OUT CONSOLE [SECONDS] | dump OUT TAG", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
