"""Read a benchmark host's serial console and keep every result line.

Polls `aws ec2 get-console-output`, appends lines it has not seen to
DIR/lines.txt, and stops when one of these happens:

- a milestone later than --after has a dump that passes its checksum,
- the final dump passes its checksum (with --terminate the instance is then
  terminated),
- the instance is no longer running,
- nothing new has arrived for --stale-hours, or --max-hours have passed.

Run it again with a higher --after to keep following the same instance.
lines.txt is the input of `python -m kvbench.collect`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvbench.collect import parse_lines, verified_dumps  # noqa: E402

MARK = re.compile(r"(KVPROBE|KVROW|KVPFX|KVDUMP|KVD) .*")
MILESTONE = re.compile(r"KVPROBE \S+ MILESTONE (\d+) dumped")
AWS = shutil.which("aws") or "aws"


def aws(*args: str) -> str:
    done = subprocess.run([AWS, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.stdout if done.returncode == 0 else ""


def summary(lines: list[str]) -> str:
    results, prefixes, tags = parse_lines(lines)
    cells = Counter((k[0], k[1], k[2]) for k in results)
    correct = Counter((k[0], k[1], k[2]) for k, r in results.items() if r["arg_correct"] == "1")
    out = [f"{len(results)} answers and {len(prefixes)} history reads collected; "
           f"verified dumps: {', '.join(tags) or 'none'}"]
    for cell in sorted(cells, key=lambda c: (c[1], c[2], c[0])):
        reads = [float(p["prompt_n"]) / float(p["prompt_ms"]) * 1000 for k, p in prefixes.items()
                 if (k[0], k[1], k[2]) == cell and float(p["prompt_ms"] or 0) > 0]
        speed = f"{sum(reads) / len(reads):.1f} tok/s read" if reads else "no read speed"
        out.append(f"  depth {cell[1]} rep {cell[2]} {cell[0]}: {correct[cell]} of {cells[cell]} correct, {speed}")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance_id")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--after", type=int, default=0, help="ignore milestones up to this number")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--max-hours", type=float, default=25.0)
    parser.add_argument("--stale-hours", type=float, default=3.0)
    parser.add_argument("--terminate", action="store_true", help="terminate the instance once the final dump is verified")
    args = parser.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    path = args.dir / "lines.txt"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    seen = set(lines)
    start = last_new = time.monotonic()
    reason = ""

    while not reason:
        state = aws("ec2", "describe-instances", "--instance-ids", args.instance_id,
                    "--query", "Reservations[0].Instances[0].State.Name", "--output", "text").strip()
        console = aws("ec2", "get-console-output", "--instance-id", args.instance_id, "--latest",
                      "--query", "Output", "--output", "text")
        fresh = []
        for raw in console.splitlines():
            match = MARK.search(raw)
            if match and match.group(0).rstrip() not in seen:
                fresh.append(match.group(0).rstrip())
                seen.add(fresh[-1])
        if fresh:
            lines.extend(fresh)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\n".join(fresh) + "\n")
            last_new = time.monotonic()

        dumps = verified_dumps(lines)
        reached = [int(m.group(1)) for m in map(MILESTONE.search, lines) if m]
        if "final" in dumps:
            reason = "final dump verified"
            if args.terminate:
                aws("ec2", "terminate-instances", "--instance-ids", args.instance_id)
                reason += "; terminate requested"
        elif any(n > args.after and str(n) in dumps for n in reached):
            reason = f"milestone {max(n for n in reached if str(n) in dumps)} verified"
        elif state and state not in ("running", "pending"):
            reason = f"instance is {state}"
        elif time.monotonic() - last_new > args.stale_hours * 3600:
            reason = f"no new line for {args.stale_hours:g} hours (instance {state or 'unknown'})"
        elif time.monotonic() - start > args.max_hours * 3600:
            reason = f"watched for {args.max_hours:g} hours (instance {state or 'unknown'})"
        else:
            time.sleep(args.interval)

    print(f"stopped: {reason}")
    print(summary(lines))
    probe = [line for line in lines if line.startswith("KVPROBE") and "session=" not in line]
    print("last host messages:")
    print("\n".join("  " + line[:200] for line in probe[-8:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
