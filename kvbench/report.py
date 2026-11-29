"""Turn results.csv and prefix.csv into the tables for the article."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .scoring import DISCIPLINE_LABELS

MIN_SESSIONS_FOR_INTERVAL = 5


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes in n trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - half) / denom), min(1.0, (centre + half) / denom))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cluster_bootstrap(base: dict, other: dict, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for recall(other) - recall(base), resampling whole sessions.

    `base` and `other` map (session, q_index) -> 0/1. The six questions of a
    session share one history, so sessions are resampled, not questions.
    """
    keys = sorted(set(base) & set(other))
    by_session: dict[int, list[tuple]] = defaultdict(list)
    for key in keys:
        by_session[key[0]].append(key)
    sessions = sorted(by_session)
    if not sessions:
        return (0.0, 0.0)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        d = n = 0
        for s in rng.choices(sessions, k=len(sessions)):
            for key in by_session[s]:
                d += other[key] - base[key]
                n += 1
        diffs.append(d / n)
    diffs.sort()
    return (diffs[int(0.025 * n_boot)], diffs[min(n_boot - 1, int(0.975 * n_boot))])


def read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _num(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _setting_order(settings: set[str], baseline: str) -> list[str]:
    preferred = [baseline, "q8_0", "q4_0", "k-q4_0", "v-q4_0"]
    return [s for s in preferred if s in settings] + sorted(settings - set(preferred))


def build_report(results: list[dict], prefixes: list[dict], baseline: str = "f16",
                 model_gb: float | None = None, instance_ram_gb: float | None = None,
                 price_per_hour: float | None = None) -> str:
    if not results:
        return "No results yet."
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        cells[(r["setting"], int(r["depth"]), int(r["rep"]))].append(r)
    depths = sorted({k[1] for k in cells})
    settings = _setting_order({k[0] for k in cells}, baseline)
    out: list[str] = []

    # ---- recall
    rows = []
    for depth in depths:
        for setting in settings:
            cell = cells.get((setting, depth, 1))
            if not cell:
                continue
            n = len(cell)
            called = sum(int(r["called_tool"]) for r in cell)
            correct = sum(int(r["arg_correct"]) for r in cell)
            lo, hi = wilson(correct, n)
            row = [str(depth), setting, str(n), _pct(called / n), _pct(correct / n),
                   f"{_pct(lo)} to {_pct(hi)}"]
            for cond in ("unique", "lookalike"):
                sub = [r for r in cell if r["condition"] == cond]
                row.append(_pct(sum(int(r["arg_correct"]) for r in sub) / len(sub)) if sub else "n/a")
            tokens = _mean([v for v in (_f(r["prefix_tokens"]) for r in cell) if v is not None])
            row.append(_num(tokens, 0))
            rows.append(row)
    out.append("## Recall by cache setting and depth\n")
    out.append("Depth is the target size of a session. Mean prompt tokens is the size measured by the server.\n")
    out.append(_table(["Depth", "Cache", "Points", "Called the tool", "Argument correct",
                       "95% interval", "Unique", "Look-alike", "Mean prompt tokens"], rows))

    # ---- paired comparison with the baseline
    rows = []
    for depth in depths:
        base_cell = cells.get((baseline, depth, 1))
        if not base_cell:
            continue
        base = {(int(r["session"]), int(r["q_index"])): int(r["arg_correct"]) for r in base_cell}
        for setting in settings:
            if setting == baseline or (setting, depth, 1) not in cells:
                continue
            other = {(int(r["session"]), int(r["q_index"])): int(r["arg_correct"])
                     for r in cells[(setting, depth, 1)]}
            keys = set(base) & set(other)
            n_sessions = len({k[0] for k in keys})
            lost = sum(1 for k in keys if base[k] and not other[k])
            gained = sum(1 for k in keys if not base[k] and other[k])
            diff = (sum(other[k] for k in keys) - sum(base[k] for k in keys)) / len(keys) if keys else 0.0
            if n_sessions >= MIN_SESSIONS_FOR_INTERVAL:
                lo, hi = cluster_bootstrap(base, other)
                interval = f"{100 * lo:+.1f} to {100 * hi:+.1f} pts"
            else:
                interval = "too few sessions"
            rows.append([str(depth), setting, str(n_sessions), str(len(keys)), str(lost), str(gained),
                         f"{100 * diff:+.1f} pts", interval, f"{mcnemar_exact(lost, gained):.3f}"])
    if rows:
        out.append(f"\n## Paired comparison with {baseline}\n")
        out.append("Lost means correct under the baseline and wrong under the setting. "
                   "The interval resamples whole sessions and is left out below "
                   f"{MIN_SESSIONS_FOR_INTERVAL} sessions.\n")
        out.append(_table(["Depth", "Cache", "Sessions", "Pairs", "Lost", "Gained", "Change in recall",
                           "95% interval", "McNemar p"], rows))

    # ---- noise floor
    rows = []
    for (setting, depth, rep), cell in sorted(cells.items()):
        if rep == 1 or (setting, depth, 1) not in cells:
            continue
        first = {(int(r["session"]), int(r["q_index"])): r for r in cells[(setting, depth, 1)]}
        pairs = [(first[k], r) for r in cell
                 if (k := (int(r["session"]), int(r["q_index"]))) in first]
        if not pairs:
            continue
        flipped = sum(1 for a, b in pairs if a["arg_correct"] != b["arg_correct"])
        changed = sum(1 for a, b in pairs if a["got_value"] != b["got_value"] or a["got_tool"] != b["got_tool"])
        rows.append([str(depth), setting, f"1 vs {rep}", str(len(pairs)), str(flipped), str(changed)])
    if rows:
        out.append("\n## Noise floor: the same setting run twice\n")
        out.append(_table(["Depth", "Cache", "Runs", "Pairs", "Correctness flipped", "Answer changed"], rows))

    # ---- miss labels
    labels = Counter()
    per_cell: dict[tuple, Counter] = defaultdict(Counter)
    for (setting, depth, rep), cell in cells.items():
        if rep != 1:
            continue
        for r in cell:
            if r["miss_label"]:
                labels[r["miss_label"]] += 1
                per_cell[(depth, setting)][r["miss_label"]] += 1
    if labels:
        names = [name for name, _ in labels.most_common()]
        rows = [[str(depth), setting] + [str(per_cell[(depth, setting)][n]) for n in names]
                for depth in depths for setting in settings if (depth, setting) in per_cell]
        out.append("\n## Misses by type\n")
        out.append("Discipline failures (not recall failures): "
                   + ", ".join(sorted(DISCIPLINE_LABELS)) + ".\n")
        out.append(_table(["Depth", "Cache"] + names, rows))

    # ---- memory and speed
    prefix_speed: dict[tuple, list[float]] = defaultdict(list)
    prefix_minutes: dict[tuple, list[float]] = defaultdict(list)
    for r in prefixes:
        v = _f(r.get("prompt_per_second"))
        # A session that was mostly served from cache says nothing about read speed.
        if int(r.get("rep") or 1) == 1 and v and (_f(r.get("prompt_n")) or 0) > 0.5 * (_f(r.get("prefix_tokens")) or 0):
            prefix_speed[(r["setting"], int(r["depth"]))].append(v)
            ms = _f(r.get("prompt_ms"))
            if ms:
                prefix_minutes[(r["setting"], int(r["depth"]))].append(ms / 60000)
    rows = []
    kv_gb: dict[tuple, float] = {}
    for depth in depths:
        for setting in settings:
            cell = cells.get((setting, depth, 1))
            if not cell:
                continue
            k = _f(cell[0].get("kv_k_mib"))
            v = _f(cell[0].get("kv_v_mib"))
            total = (k + v) if k is not None and v is not None else None
            if total is not None:
                kv_gb[(setting, depth)] = total / 1024
            decode = _mean([x for x in (_f(r["predicted_per_second"]) for r in cell) if x])
            reused = sum(int(r["cache_reused"] or 0) for r in cell) / len(cell)
            rows.append([str(depth), setting, cell[0].get("ctx", ""), _num(total, 0),
                         _num(_mean(prefix_speed.get((setting, depth), [])), 1),
                         _num(_mean(prefix_minutes.get((setting, depth), [])), 1),
                         _num(decode, 1), _pct(reused)])
    out.append("\n## Memory and speed\n")
    out.append("Prompt tokens/s and read minutes are for reading a whole session history once. "
               "Decode is the speed of writing the answer.\n")
    out.append(_table(["Depth", "Cache", "Context size", "KV cache MiB", "Prompt tokens/s",
                       "Read minutes per session", "Decode tokens/s", "Questions that reused the cache"], rows))

    # ---- sessions per instance
    if kv_gb and model_gb is not None and instance_ram_gb is not None:
        rows = []
        for depth in depths:
            for setting in settings:
                if (setting, depth) not in kv_gb:
                    continue
                free = instance_ram_gb - model_gb - 1.0  # 1 GB kept for the OS and the server
                n = int(free // kv_gb[(setting, depth)]) if kv_gb[(setting, depth)] > 0 else 0
                row = [str(depth), setting, f"{kv_gb[(setting, depth)]:.2f}", str(max(n, 0))]
                if price_per_hour is not None:
                    row.append(f"${price_per_hour / n:.4f}" if n > 0 else "n/a")
                rows.append(row)
        header = ["Depth", "Cache", "KV cache GB per session", "Sessions that fit"]
        if price_per_hour is not None:
            header.append("Cost per session-hour")
        out.append(f"\n## Sessions per instance ({instance_ram_gb:g} GB RAM, {model_gb:g} GB model)\n")
        out.append("Memory bound only. It does not account for CPU contention between sessions.\n")
        out.append(_table(header, rows))

    return "\n".join(out) + "\n"
