## Recall by cache setting and depth

Depth is the target size of a session. Mean prompt tokens is the size measured by the server.

| Depth | Cache | Points | Called the tool | Argument correct | 95% interval | Unique | Look-alike | Mean prompt tokens |
|---|---|---|---|---|---|---|---|---|
| 2000 | f16 | 30 | 100.0% | 100.0% | 88.6% to 100.0% | 100.0% | 100.0% | 2363 |
| 2000 | q4_0 | 30 | 100.0% | 96.7% | 83.3% to 99.4% | 93.3% | 100.0% | 2363 |
| 8000 | f16 | 30 | 100.0% | 100.0% | 88.6% to 100.0% | 100.0% | 100.0% | 8198 |
| 8000 | q4_0 | 30 | 100.0% | 100.0% | 88.6% to 100.0% | 100.0% | 100.0% | 8198 |

## Paired comparison with f16

Lost means correct under the baseline and wrong under the setting. The interval resamples whole sessions and is left out below 5 sessions.

| Depth | Cache | Sessions | Pairs | Lost | Gained | Change in recall | 95% interval | McNemar p |
|---|---|---|---|---|---|---|---|---|
| 2000 | q4_0 | 5 | 30 | 1 | 0 | -3.3 pts | -10.0 to +0.0 pts | 1.000 |
| 8000 | q4_0 | 5 | 30 | 0 | 0 | +0.0 pts | +0.0 to +0.0 pts | 1.000 |

## Misses by type

Discipline failures (not recall failures): bad_args, no_call, relookup, wrong_tool.

| Depth | Cache | invented |
|---|---|---|
| 2000 | q4_0 | 1 |

## Memory and speed

Prompt tokens/s and read minutes are for reading a whole session history once. Decode is the speed of writing the answer.

| Depth | Cache | Context size | KV cache MiB | Prompt tokens/s | Read minutes per session | Decode tokens/s | Questions that reused the cache |
|---|---|---|---|---|---|---|---|
| 2000 | f16 | 4048 | 576 | 24.4 | 1.3 | 5.1 | 100.0% |
| 2000 | q4_0 | 4048 | 162 | 14.5 | 2.1 | 5.2 | 100.0% |
| 8000 | f16 | 10048 | 1440 | 20.9 | 6.1 | 2.8 | 100.0% |
| 8000 | q4_0 | 10048 | 405 | 7.7 | 16.6 | 3.1 | 100.0% |
