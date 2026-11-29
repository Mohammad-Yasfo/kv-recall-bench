# Results

All runs use Qwen3-4B-Instruct-2507 with Q8_0 weights
(`ggml-org/Qwen3-4B-Instruct-2507-Q8_0-GGUF`, SHA-256 `ae916ede...69d5f1`),
llama.cpp build b12774 (release v1.1.0), seed 7, temperature 0, ten
look-alikes per target, and the calibration in each folder. Timing values are
rounded to three decimals.

## graviton3-c7g4xlarge

The full run, 28 to 29 November 2026. One c7g.4xlarge in us-east-1
(Graviton3, 16 vCPU, 32 GB), Amazon Linux 2023, llama.cpp built on the
instance with gcc 11.5, 16 threads. 22 hours 20 minutes, about $12.95 on
demand.

| Phase | Settings | Depths and sessions |
|---|---|---|
| 1 | f16, q8_0, q4_0 | 2k target (2.4k actual), 10 sessions; 4k (4.3k), 2 sessions |
| 2 | f16, q8_0, q4_0 | 8k (8.4k), 20 sessions |
| 3 | k-q8_0, v-q8_0, k-q4_0, v-q4_0; f16 again as the noise floor (`rep` 2) | 8k; 2 sessions for the 8-bit splits, 1 for the 4-bit splits, 10 for the noise floor |
| 4 | f16, q8_0, q4_0 | 16k (16.5k), 10 sessions |
| 5 | q8_0, q4_0, f16 | 32k (33.3k), 1 session |

The rows were rebuilt from the serial console with `kvbench.collect`. Every
row is covered by a checksum-verified block. `reply_text` is empty because
that column was added after the run.

## laptop-x86-pilot

The pilot, 27 November 2026, on a laptop with an Intel Core i7-13700H and
15.5 GB of RAM, Windows 11, the official `llama-b12774-bin-win-cpu-x64` build,
6 threads. f16 and q4_0 at 2k (2.4k actual) and 8k (8.2k), 5 sessions each.

## graviton3-probes.csv

Single-session speed probes on c7g.4xlarge, 28 and 29 November 2026.

- `speed`: the gcc 11.5 build at 2k, 8k and 16k, before the full run. The
  q4_0 cell at 16k was cut off by the probe's 70-minute timer. Answers and
  decode speed were not printed by that version of the script.
- `builds`: the same llama.cpp version built with gcc 11.5, gcc 14.2 and
  clang 15.0.7, at 4k. The clang q8_0 cell and the official release binary
  were not captured: the script finished and the instance powered off
  between two console reads, so whether they ran is unknown.
- `sve`, 29 November: the gcc 11.5 native build (SVE on) against the same
  version built with `-DGGML_NATIVE=OFF
  -DGGML_CPU_ARM_ARCH=armv8.4-a+fp16+dotprod+i8mm+nosve`, whose log showed
  NEON, FP16_VA, DOTPROD and MATMUL_INT8 and no SVE. f16, q8_0 and q4_0 at 4k;
  f16 and q8_0 at 8k with SVE off. 19 minutes, about $0.18.
