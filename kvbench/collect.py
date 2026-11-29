"""Rebuild results.csv and prefix.csv from lines read off a serial console.

Input is a text file of console lines (`KVROW`, `KVPFX`, `KVDUMP`, `KVD`).
Rows from a dump that passes its SHA-256 check replace live rows with the same
key. Columns the host left out are regenerated from the session generator, so
the calibration, seed and look-alike count must match the run.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import sys
from pathlib import Path

from .export import PREFIX_COLS, RESULT_COLS
from .runner import PREFIX_FIELDS, RESULT_FIELDS, Calibration, load_calibration
from .server import SETTINGS
from .sessions import build_session


def _parse(line: str, cols: list[str]) -> dict | None:
    try:
        values = next(csv.reader(io.StringIO(line)))
    except (csv.Error, StopIteration):
        return None
    if len(values) != len(cols):
        return None
    row = dict(zip(cols, values))
    try:
        int(row["depth"]), int(row["rep"]), int(row["session"])
    except ValueError:
        return None
    return row if row["setting"] in SETTINGS else None


def _round(value: object, digits: int = 3) -> object:
    """Shorten timing floats. Long digit runs in published data look like IDs to a scanner."""
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return value


def _rkey(row: dict) -> tuple:
    return (row["setting"], int(row["depth"]), int(row["rep"]), int(row["session"]), int(row["q_index"]))


def _pkey(row: dict) -> tuple:
    return (row["setting"], int(row["depth"]), int(row["rep"]), int(row["session"]))


def verified_dumps(lines: list[str]) -> dict[str, str]:
    """Return {tag: text} for every dump whose chunks are all present and match the hash."""
    headers: dict[str, tuple[str, int]] = {}
    chunks: dict[str, dict[int, str]] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 5 and parts[:2] == ["KVDUMP", "BEGIN"] and parts[4].isdigit():
            headers[parts[2]] = (parts[3], int(parts[4]))
        elif len(parts) == 4 and parts[0] == "KVD" and parts[2].isdigit():
            chunks.setdefault(parts[1], {})[int(parts[2])] = parts[3]
    good: dict[str, str] = {}
    for tag, (digest, count) in headers.items():
        got = chunks.get(tag, {})
        if any(i not in got for i in range(count)):
            continue
        try:
            raw = base64.b64decode("".join(got[i] for i in range(count)), validate=True)
            if hashlib.sha256(raw).hexdigest() != digest:
                continue
            good[tag] = gzip.decompress(raw).decode("utf-8")
        except (ValueError, OSError):
            continue
    return good


def parse_lines(lines: list[str]) -> tuple[dict, dict, list[str]]:
    """Return (result rows by key, prefix rows by key, tags of verified dumps)."""
    results: dict[tuple, dict] = {}
    prefixes: dict[tuple, dict] = {}
    for line in lines:
        if line.startswith("KVROW "):
            row = _parse(line[6:], RESULT_COLS)
            if row and row["q_index"].isdigit():
                results[_rkey(row)] = row
        elif line.startswith("KVPFX "):
            row = _parse(line[6:], PREFIX_COLS)
            if row:
                prefixes[_pkey(row)] = row
    dumps = verified_dumps(lines)
    for text in dumps.values():
        section = None
        for line in text.splitlines():
            if line in ("R", "P"):
                section = line
            elif section == "R" and line:
                row = _parse(line, RESULT_COLS)
                if row:
                    results[_rkey(row)] = row
            elif section == "P" and line:
                row = _parse(line, PREFIX_COLS)
                if row:
                    prefixes[_pkey(row)] = row
    return results, prefixes, sorted(dumps)


def restore(results: dict, prefixes: dict, cal: Calibration, out: Path, seed: int = 7,
            n_lookalikes: int = 10, model: str = "") -> tuple[int, int]:
    """Write full results.csv and prefix.csv into `out`. Returns the row counts."""
    out.mkdir(parents=True, exist_ok=True)
    sessions: dict[tuple, object] = {}

    def session(depth: int, index: int):
        key = (depth, index)
        if key not in sessions:
            sessions[key] = build_session(seed, depth, index, cal.budget(depth), n_lookalikes)
        return sessions[key]

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for key in sorted(results):
            row = results[key]
            target = session(int(row["depth"]), int(row["session"])).planted[int(row["q_index"])]
            ctk, ctv = SETTINGS[row["setting"]]
            prefix_tokens = int(float(row["prefix_tokens"] or 0))
            cache_n = int(float(row["cache_n"] or 0))
            full = dict(row)
            full.update({
                "ctk": ctk, "ctv": ctv, "service": target.service, "value_type": target.value_type,
                "condition": target.condition, "expected": target.value,
                "position_chars": target.position_chars,
                "cache_reused": int(cache_n >= 0.9 * prefix_tokens),
                "kv_k_type": ctk if row["kv_k_mib"] else "", "kv_v_type": ctv if row["kv_v_mib"] else "",
                "predicted_per_second": _round(row["predicted_per_second"]),
                "model": model,
            })
            writer.writerow({k: full.get(k, "") for k in RESULT_FIELDS})

    with open(out / "prefix.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=PREFIX_FIELDS)
        writer.writeheader()
        for key in sorted(prefixes):
            row = dict(prefixes[key])
            try:
                ms, n = float(row["prompt_ms"]), float(row["prompt_n"])
                row["prompt_per_second"] = _round(n / ms * 1000) if ms > 0 else ""
                row["prompt_ms"] = _round(ms)
            except ValueError:
                row["prompt_per_second"] = ""
            writer.writerow({k: row.get(k, "") for k in PREFIX_FIELDS})
    return len(results), len(prefixes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvbench.collect", description=__doc__.splitlines()[0])
    parser.add_argument("lines", type=Path, help="text file of console lines")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lookalikes", type=int, default=10)
    parser.add_argument("--model", default="")
    args = parser.parse_args(argv)

    lines = args.lines.read_text(encoding="utf-8", errors="replace").splitlines()
    results, prefixes, tags = parse_lines(lines)
    n_r, n_p = restore(results, prefixes, load_calibration(args.calibration), args.out,
                       args.seed, args.lookalikes, args.model)
    print(f"{n_r} result rows and {n_p} history reads written to {args.out}; "
          f"verified dumps: {', '.join(tags) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
