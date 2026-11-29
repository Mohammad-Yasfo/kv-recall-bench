# kv-recall-bench

Does quantizing the llama.cpp KV cache make an agent misremember earlier tool
results?

llama.cpp can store the KV cache (the model's working memory of the
conversation) at lower precision than the default, with `--cache-type-k` and
`--cache-type-v`. This harness replays the same scripted agent sessions under
several cache settings and checks whether the model can still reuse an exact
value that a tool returned at the start of the session. It also records the
cache size and the prompt and decode speed of every setting.

Standard library only. Python 3.10 or newer. No packages to install.

## Results so far

One c7g.4xlarge (Graviton3, 16 vCPU), llama.cpp b12774, Qwen3-4B-Instruct-2507
with Q8_0 weights, 870 answers from 2.4k to 33.3k tokens:

| Cache | Correct answers | KV cache at 8.4k | Prompt read at 8.4k | Decode at 8.4k |
|---|---|---|---|---|
| f16 (default) | 257 of 258 | 1,440 MiB | 19.0 tokens/s | 12.8 tokens/s |
| q8_0 | 257 of 258 | 765 MiB | 39.3 tokens/s | 15.1 tokens/s |
| q4_0 | 257 of 258 | 405 MiB | 26.7 tokens/s | 11.3 tokens/s |

q8_0 matched the default on every paired question. On an x86 laptop the speed
ranking was the opposite. The full tables are in
[results/graviton3-c7g4xlarge/report.md](results/graviton3-c7g4xlarge/report.md)
and [results/README.md](results/README.md) describes every file.

The slow default on Graviton3 comes from llama.cpp b12774: prompt attention
with f16 K and V goes through `simd_gemm`, whose SIMD version is compiled out
when `__ARM_FEATURE_SVE` is defined (`ggml/src/ggml-cpu/simd-gemm.h`). Any
quantized K or V takes the vectorized path instead. A build with SVE turned
off (`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.4-a+fp16+dotprod+i8mm+nosve`)
confirmed it: the default cache read a 4.2k-token session at 142.9 tokens/s
instead of 35.3, and an 8.5k session at 100.9 instead of 19.5, while q8_0 and
q4_0 barely changed. One session per cell; see `results/graviton3-probes.csv`.

## What a session looks like

1. Six `lookup_service` calls return records with an instance ID, an hourly
   price and a volume name. One value from each record is a target.
2. Unrelated tool calls (metrics, logs) pad the context to the chosen depth.
   For three of the six targets, a `list_inventory` call somewhere in the
   padding lists ten values that differ from the target by one or two
   characters.
3. A final request needs one target value as a tool argument, for example
   "Stop the instance that belongs to checkout-proxy."

Every value is random and synthetic. Sessions are derived from
`(seed, depth, index)`, so each cache setting sees exactly the same sessions.

## Scoring

Each question gets two scores:

- `called_tool`: the model called the expected tool with usable arguments. A
  text reply, a second lookup or a wrong tool is a discipline failure.
- `arg_correct`: the argument matches the planted value exactly.

A wrong argument is labelled `lookalike`, `other_record` (a real value from
the session, taken from the wrong record or field), `one_char` or `invented`.
When the model answers in text, the reply is kept in `reply_text`.

## Dry run without a model

```
python -m unittest discover -s tests
python -m kvbench mock --port 8099
python -m kvbench run --out runs/dry --url http://127.0.0.1:8099 --settings f16 --depths 2000,8000 --sessions 3
python -m kvbench report --out runs/dry
```

The mock server reads the planted value out of the history, so a working
harness scores 100% against it.

## Real run

```
python -m kvbench run --out runs/pilot --llama-server PATH/llama-server --model PATH/model.gguf --settings f16,q4_0 --depths 2000,8000 --sessions 5
python -m kvbench report --out runs/pilot --write
```

The runner starts one `llama-server` per cache setting and depth, with one
slot, a fixed seed, temperature 0, flash attention on and the host-RAM prompt
cache off. For each session it reads the history once, then sends each of the
six questions as history plus question, so the server reuses the cached
history. The `cache_reused` column records whether that happened.

Useful options:

| Option | Purpose |
|---|---|
| `--settings` | Any of `f16`, `q8_0`, `q4_0`, `k-q8_0` and `k-q4_0` (keys only), `v-q8_0` and `v-q4_0` (values only) |
| `--rep 2` | Run a setting a second time; the report compares it with the first as the noise floor |
| `--no-prompt-cache` | Re-read the history for every question, to confirm cache reuse does not change answers |
| `--server-arg` | Pass an extra argument to `llama-server`, for example `--server-arg=-tb --server-arg=8` |
| `--extra-body` | JSON merged into every chat request, for model-specific options |

Runs are resumable. Rows already in `results.csv` are skipped, so an
interrupted run continues where it stopped.

## Running on EC2 without a key pair, role or bucket

`aws/make_probe_userdata.py` builds a user data script that compiles
llama.cpp, downloads and checks the model, runs the grid and prints results to
the serial console. `aws/watch.py` reads them back with
`aws ec2 get-console-output` and terminates the instance when the final block
checks out. `python -m kvbench.collect` turns the saved console lines into
`results.csv` and `prefix.csv`.

```
python aws/make_probe_userdata.py runs/full/userdata.gz --mode full --minutes 1440
aws ec2 run-instances --image-id <al2023-arm64-ami> --instance-type c7g.4xlarge \
  --instance-initiated-shutdown-behavior terminate --user-data fileb://runs/full/userdata.gz \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options HttpTokens=required
python aws/watch.py <instance-id> --dir runs/full --terminate
python -m kvbench.collect runs/full/lines.txt --calibration runs/pilot/calibration.json --out runs/full/restored
```

- Each answer is printed as one line as soon as it exists, and after every
  phase the whole result set is printed again, gzipped and base64-encoded,
  with a SHA-256. The console keeps only the last 64 KB, so a missed stretch
  of live rows is recovered from the next block.
- The script sets `shutdown -h +MINUTES`, and the instance is launched with
  terminate-on-shutdown, so it deletes itself and its disk if nobody comes
  back for it.
- `--mode speed`, `--mode builds` and `--mode sve` are the shorter probes: one
  build across settings and depths, the same cells built with several
  compilers, and the native build against a build with SVE turned off.

The phases of the full run are in the `FULL` script inside
`make_probe_userdata.py`. Edit them to change the grid.

## Output

| File | Content |
|---|---|
| `results.csv` | One row per question: setting, depth, expected and returned value, both scores, miss label, token counts, decode speed, KV cache size |
| `prefix.csv` | One row per session: history size in tokens and prompt read speed |
| `calibration.json` | Characters-to-tokens fit used to hit the depth targets |
| `logs/` | One `llama-server` log per setting and depth |
| `report.md` | Tables written by `report --write` |

The report gives recall with 95% Wilson intervals, a paired comparison with
the baseline (McNemar exact test, and a bootstrap that resamples whole
sessions when there are at least five), the noise floor, misses by type,
memory, speed and read time per session. With `--model-gb`,
`--instance-ram-gb` and `--price-per-hour` it also estimates how many sessions
fit on an instance by memory.

## Limits

- The history is scripted. This is a recall test that ends in a real tool
  call, not a live agent run.
- Depth targets are approximate. The actual token count of every session is
  recorded and reported.
- The fixed part of a session (system prompt, tool definitions, six lookups,
  three look-alike listings) is about 2,000 tokens with Qwen3's tokenizer. A
  smaller depth gives sessions of that minimum size.
- KV cache size is parsed from the `llama-server` startup log, whose format is
  not documented. It was checked on build b12774. If the line is missing the
  runner warns and leaves the columns empty.

## Licence

Apache 2.0. See [LICENSE](LICENSE).
