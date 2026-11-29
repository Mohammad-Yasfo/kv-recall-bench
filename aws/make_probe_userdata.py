"""Build the EC2 user-data for a short probe on a Graviton instance.

The instance needs no SSH key, no IAM role and no S3 bucket:

- the harness is embedded in the boot script,
- results are printed to the serial console, which
  `aws ec2 get-console-output` can read,
- the script powers the instance off when it finishes, and a watchdog powers
  it off after a fixed number of minutes whatever happens. Launch with
  `--instance-initiated-shutdown-behavior terminate` so power-off deletes it.

Three scripts:

    speed   one llama.cpp build, several cache settings and depths
    builds  the same cells on several builds (default gcc, gcc 14, clang and
            the official release binary), to see how much the build matters
    sve     the native build against a build with SVE turned off
    full    the whole grid in five phases. Rows are printed as they are
            produced and again as a checked block after each phase. At the
            end the instance waits to be read and terminated by
            `aws/watch.py`; the watchdog terminates it otherwise.

Usage:
    python aws/make_probe_userdata.py OUT.gz --mode speed|builds|full [--minutes 50]
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_TAG = "b12774"
MODEL_URL = ("https://huggingface.co/ggml-org/Qwen3-4B-Instruct-2507-Q8_0-GGUF/"
             "resolve/main/qwen3-4b-instruct-2507-q8_0.gguf")
MODEL_SHA256 = "ae916ede1c010a26955ee8ae2e908bf8815a3f135ec860439ab924701c69d5f1"
PREBUILT_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/"
                f"{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-arm64.tar.gz")
PREBUILT_SHA256 = "068e15b27cfaf2733855c313baad26fbce84952cbb770500e806073c41aa4214"

HEAD = r"""#!/bin/bash
# kv-recall-bench probe. Prints results to the serial console and powers off.
exec >>/var/log/kvprobe.log 2>&1
say() { echo "KVPROBE $(date -u +%m-%dT%H:%M:%S) $*" | tee -a /dev/console; }
shutdown -h +@MINUTES@
finish() { say "exit code $?"; sleep 15; shutdown -h now; }
trap finish EXIT
say "start $(uname -m) $(nproc) cpus"

dnf install -y -q git cmake gcc-c++ make python3.11 tar gzip >/dev/null 2>&1 || { say "dnf failed"; exit 1; }
cd /opt
git clone -q --depth 1 --branch @LLAMA_TAG@ https://github.com/ggml-org/llama.cpp || { say "clone failed"; exit 1; }

mkdir -p /opt/models /opt/bench
MODEL=/opt/models/model.gguf
( curl -L --fail -sS --retry 5 -o $MODEL "@MODEL_URL@" \
  && echo "@MODEL_SHA256@  $MODEL" | sha256sum -c - ) >/var/log/model.log 2>&1 &
MODEL_PID=$!

cd /opt/bench
@BUNDLE@
cat > calibration.json <<'CAL_EOF'
@CALIBRATION@
CAL_EOF

# build LABEL [cmake options]: compile llama-server into /opt/build-LABEL
build() {
  local label=$1; shift
  local dir=/opt/build-$label log=/var/log/build-$label.log
  cmake -S /opt/llama.cpp -B $dir -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "$@" >$log 2>&1 \
    && cmake --build $dir --target llama-server -j "$(nproc)" >>$log 2>&1 \
    || { say "BUILD $label failed"; tail -6 $log | cut -c1-200; return 1; }
  say "BUILD $label ok: $($dir/bin/llama-server --version 2>&1 | tr '\n' ' ' | cut -c1-170)"
  say "FLAGS $label: $(grep -o -- '-m[a-z]*=[^ "]*' $dir/compile_commands.json | sort -u | tr '\n' ' ' | cut -c1-300)"
}

# cell LABEL SERVER SETTING DEPTH: one session, results printed at once
cell() {
  local out=runs/$1 log=runs/$1/logs/$3_d$4_r1.log
  mkdir -p $out; cp -n calibration.json $out/
  python3.11 -m kvbench run --out $out --llama-server "$2" --model $MODEL \
    --threads @THREADS@ --sessions 1 --settings "$3" --depths "$4" >/var/log/cell.log 2>&1 \
    || { say "CELL $1 $3 $4 failed"; tail -6 /var/log/cell.log | cut -c1-200; return 1; }
  [ -f $out/.sysinfo ] || { say "SYSINFO $1: $(grep -h -m1 system_info $log | sed 's/.*system_info: //' | cut -c1-420)"; touch $out/.sysinfo; }
  say "KV $1 $3 $4: $(grep -h -m1 'llama_kv_cache: size' $log | sed 's/.*size = //' | cut -c1-120)"
  say "CELL $1 $(tail -1 $out/prefix.csv)"
  say "ANSWERS $1 $3 $4 $(python3.11 -c "
import csv
rows = [r for r in csv.DictReader(open('$out/results.csv')) if r['setting'] == '$3' and r['depth'] == '$4']
speed = sum(float(r['predicted_per_second']) for r in rows) / len(rows)
print(sum(int(r['arg_correct']) for r in rows), 'of', len(rows), 'correct, decode', round(speed, 1), 'tok/s')
")"
}

wait_model() {
  wait $MODEL_PID || { say "model download failed"; tail -3 /var/log/model.log; exit 1; }
  say "model downloaded and verified"
}
"""

SPEED = r"""
build gcc11 || exit 1
wait_model
@CELLS@
say "done"
"""

BUILDS = r"""
build gcc11
wait_model
D=@DEPTH@
if [ -x /opt/build-gcc11/bin/llama-server ]; then
  for s in f16 q8_0 q4_0; do cell gcc11 /opt/build-gcc11/bin/llama-server $s $D; done
fi

dnf install -y -q gcc14 gcc14-c++ >/dev/null 2>&1
CC14=$(command -v gcc14-gcc || command -v gcc-14); CXX14=$(command -v gcc14-g++ || command -v g++-14)
if [ -n "$CC14" ] && build gcc14 -DCMAKE_C_COMPILER=$CC14 -DCMAKE_CXX_COMPILER=$CXX14; then
  for s in f16 q8_0; do cell gcc14 /opt/build-gcc14/bin/llama-server $s $D; done
else
  say "gcc14 variant skipped"
fi

dnf install -y -q clang >/dev/null 2>&1
if command -v clang >/dev/null && build clang -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++; then
  for s in f16 q8_0; do cell clang /opt/build-clang/bin/llama-server $s $D; done
else
  say "clang variant skipped"
fi

mkdir -p /opt/prebuilt
if curl -L --fail -sS --retry 3 -o /opt/prebuilt/llama.tar.gz "@PREBUILT_URL@" \
   && echo "@PREBUILT_SHA256@  /opt/prebuilt/llama.tar.gz" | sha256sum -c - >/dev/null \
   && tar xzf /opt/prebuilt/llama.tar.gz -C /opt/prebuilt; then
  P=$(find /opt/prebuilt -name llama-server -type f | head -1)
  export LD_LIBRARY_PATH=$(dirname "$P")
  if "$P" --version >/var/log/prebuilt.log 2>&1; then
    say "BUILD prebuilt ok: $(tr '\n' ' ' </var/log/prebuilt.log | cut -c1-170)"
    for s in f16 q8_0; do cell prebuilt "$P" $s $D; done
  else
    say "prebuilt variant does not run here: $(tail -2 /var/log/prebuilt.log | tr '\n' ' ' | cut -c1-200)"
  fi
  unset LD_LIBRARY_PATH
else
  say "prebuilt variant skipped: download or checksum failed"
fi
say "done"
"""


SVE = r"""
# Same llama.cpp version built twice: the usual native build (SVE on) and an
# explicit Armv8.4 target with SVE off, so the f16 attention GEMM uses NEON.
build sve -DGGML_NATIVE=ON || exit 1
build nosve -DGGML_NATIVE=OFF "-DGGML_CPU_ARM_ARCH=armv8.4-a+fp16+dotprod+i8mm+nosve" \
  || build nosve -DGGML_NATIVE=OFF "-DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod+i8mm+nosve" || exit 1
wait_model
for s in f16 q8_0 q4_0; do cell nosve /opt/build-nosve/bin/llama-server $s 4000; done
for s in f16 q8_0; do cell sve /opt/build-sve/bin/llama-server $s 4000; done
for s in f16 q8_0; do cell nosve /opt/build-nosve/bin/llama-server $s 8000; done
# Keep printing until the reader has seen it; the watchdog powers off otherwise.
while true; do say "ALLDONE"; sleep 60; done
"""

FULL = r"""
build gcc11 || exit 1
wait_model
OUT=runs/full
SERVER=/opt/build-gcc11/bin/llama-server
mkdir -p $OUT; cp calibration.json $OUT/
python3.11 -m kvbench.export watch $OUT /dev/console 30 &

# run SETTING DEPTH SESSIONS [REP]: sessions already done are skipped
run() {
  python3.11 -m kvbench run --out $OUT --llama-server $SERVER --model $MODEL \
    --threads @THREADS@ --settings "$1" --depths "$2" --sessions "$3" --rep "${4:-1}" 2>&1 \
  | while IFS= read -r line; do
      echo "$line"
      case "$line" in *session=*|*arning*|*rror*|*raceback*) say "$line";; esac
    done
}
# milestone N TEXT: print everything so far as one checked block
milestone() {
  sleep 40
  say "MILESTONE $1 $2"
  python3.11 -m kvbench.export dump $OUT "$1" >/dev/console
  say "MILESTONE $1 dumped"
}

say "PHASE 1 short depths"
for s in f16 q8_0 q4_0; do run $s 2000 10; done
for s in f16 q8_0 q4_0; do run $s 4000 2; done
milestone 1 "short depths done"

say "PHASE 2 recall at 8k"
for n in 5 10 15 20; do for s in f16 q8_0 q4_0; do run $s 8000 $n; done; done
milestone 2 "recall at 8k done"

say "PHASE 3 keys and values split, noise floor"
run k-q8_0 8000 2; run v-q8_0 8000 2; run k-q4_0 8000 1; run v-q4_0 8000 1
run f16 8000 10 2
milestone 3 "split and noise floor done"

say "PHASE 4 recall at 16k"
for n in 5 10; do for s in f16 q8_0 q4_0; do run $s 16000 $n; done; done
milestone 4 "recall at 16k done"

say "PHASE 5 single sessions at 32k"
for s in q8_0 q4_0 f16; do run $s 32000 1; done
milestone 5 "32k done"

# Stay up until the results have been read off the console. The reader
# terminates the instance; the watchdog does it if nobody comes.
while true; do
  say "ALLDONE waiting for collection"
  python3.11 -m kvbench.export dump $OUT final >/dev/console
  sleep 300
done
"""


def strip_source(source: str) -> str:
    """Drop docstrings, comment-only lines and blank lines; leave code lines untouched."""
    lines = source.splitlines()
    drop: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            continue
        first = node.body[0] if node.body else None
        if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str) and len(node.body) > 1):
            drop.update(range(first.lineno, first.end_lineno + 1))
    kept = [line for n, line in enumerate(lines, start=1)
            if n not in drop and line.strip() and not line.lstrip().startswith("#")]
    stripped = "\n".join(kept) + "\n"
    ast.parse(stripped)  # fail here, not on the instance
    return stripped


def bundle() -> str:
    """Shell commands that recreate the kvbench package from plain-text heredocs.

    Plain text compresses once with the whole script, which is smaller than a
    base64 archive. The mock server and the report are left out: the host runs
    the real server and prints raw rows.
    """
    parts = ["mkdir -p kvbench"]
    for path in sorted((ROOT / "kvbench").glob("*.py")):
        if path.name in ("mock_server.py", "report.py", "collect.py"):
            continue
        marker = "KVEOF_" + path.stem.strip("_").upper()
        source = strip_source(path.read_text(encoding="utf-8"))
        if path.name == "__main__.py":
            # report.py is not shipped; the probe only uses the run command
            source = source.replace("from .report import build_report, read_csv\n", "")
        assert marker not in source
        parts.append(f"cat > kvbench/{path.name} <<'{marker}'\n{source}{marker}")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("speed", "builds", "sve", "full"), required=True)
    parser.add_argument("--minutes", type=int, default=50, help="watchdog power-off, minutes after boot")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--calibration", type=Path, default=ROOT / "runs" / "pilot" / "calibration.json",
                        help="reuse a calibration so sessions match an earlier run")
    parser.add_argument("--cells", default="f16:2000,q8_0:2000,q4_0:2000,f16:8000,q8_0:8000,q4_0:8000",
                        help="speed mode: comma-separated setting:depth pairs, run in order")
    parser.add_argument("--depth", type=int, default=4000, help="builds mode: depth of every cell")
    args = parser.parse_args()

    body = {"speed": SPEED, "builds": BUILDS, "sve": SVE, "full": FULL}[args.mode]
    cells = "\n".join("cell gcc11 /opt/build-gcc11/bin/llama-server {} {}".format(*c.split(":"))
                      for c in args.cells.split(","))
    calibration = json.dumps(json.loads(args.calibration.read_text(encoding="utf-8")))
    script = ((HEAD + body)
              .replace("@MINUTES@", str(args.minutes))
              .replace("@LLAMA_TAG@", LLAMA_TAG)
              .replace("@MODEL_URL@", MODEL_URL)
              .replace("@MODEL_SHA256@", MODEL_SHA256)
              .replace("@PREBUILT_URL@", PREBUILT_URL)
              .replace("@PREBUILT_SHA256@", PREBUILT_SHA256)
              .replace("@THREADS@", str(args.threads))
              .replace("@DEPTH@", str(args.depth))
              .replace("@CALIBRATION@", calibration)
              .replace("@CELLS@", cells)
              .replace("@BUNDLE@", bundle()))
    data = gzip.compress(script.encode("utf-8"), compresslevel=9)
    args.out.write_bytes(data)
    limit = 16 * 1024
    print(f"script {len(script)} bytes, gzipped {len(data)} bytes (EC2 limit {limit})")
    if len(data) > limit:
        raise SystemExit("user-data is over the EC2 limit")


if __name__ == "__main__":
    main()
