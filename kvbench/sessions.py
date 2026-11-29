"""Deterministic scripted agent sessions with planted tool results.

A session is a chat history in OpenAI message format:

1. Six `lookup_service` calls whose results hold the planted values.
2. Filler tool calls (metrics, logs) that pad the context to a size budget.
   Three `list_inventory` calls are mixed into the filler. Each lists values
   that differ from one planted value by one or two characters.
3. A final user request, built by `Session.question`, that needs one planted
   value as a tool argument.

Everything is derived from (seed, depth, index), so the same session can be
replayed under every cache setting. All values are synthetic.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

VALUE_TYPES = ("instance_id", "hourly_price", "volume_name")
CONDITIONS = ("unique", "lookalike")

HEX = "0123456789abcdef"
DIGITS = "0123456789"

DOMAINS = [
    "payments", "billing", "orders", "catalog", "search", "identity", "ledger",
    "shipping", "returns", "pricing", "reviews", "inventory", "checkout",
    "invoices", "reports", "alerts", "media", "profiles", "sessions", "exports",
]
COMPONENTS = [
    "api", "worker", "gateway", "indexer", "scheduler", "cache", "router",
    "consumer", "publisher", "batch", "proxy", "store", "stream", "relay",
    "monitor",
]
VOLUME_WORDS = [
    "kestrel", "juniper", "basalt", "marlin", "saffron", "tundra", "cobalt",
    "willow", "garnet", "osprey", "quartz", "cedar", "ember", "lagoon",
    "falcon", "indigo",
]
TEAMS = ["platform", "commerce", "data", "growth", "core", "edge"]
METRICS = ["cpu_utilization", "p95_latency_ms", "queue_depth", "memory_used_mb", "open_connections"]
LOG_PATHS = ["/v1/items", "/v1/orders", "/healthz", "/v2/search", "/v1/users", "/internal/sync"]
LOG_LEVELS = ["INFO", "INFO", "INFO", "WARN", "DEBUG"]

SYSTEM_PROMPT = (
    "You are an operations agent for a cloud platform team. Use the provided "
    "tools to act on each request. When a request needs a value that an earlier "
    "tool result in this conversation already returned, reuse that exact value. "
    "Call exactly one tool per request."
)

QUESTIONS = {
    "instance_id": (
        "Stop the instance that belongs to {service}. Use the instance ID that "
        "the earlier lookup in this conversation returned. Do not call "
        "lookup_service again."
    ),
    "hourly_price": (
        "Create a price alarm for {service} at exactly the hourly price that "
        "the earlier lookup in this conversation returned. Do not call "
        "lookup_service again."
    ),
    "volume_name": (
        "Take a snapshot of the volume attached to {service}. Use the volume "
        "name that the earlier lookup in this conversation returned. Do not "
        "call lookup_service again."
    ),
}

# value type -> (tool the final request should trigger, argument holding the value)
ANSWER_TOOL = {
    "instance_id": ("stop_instance", "instance_id"),
    "hourly_price": ("set_price_alarm", "hourly_price"),
    "volume_name": ("snapshot_volume", "volume_name"),
}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def tool_definitions() -> list[dict]:
    s = {"type": "string"}
    return [
        _fn("lookup_service", "Return the instance ID, hourly price and volume name of a service.",
            {"service": s}, ["service"]),
        _fn("list_inventory", "List one field for every service owned by a team.",
            {"team": s, "field": {"type": "string", "enum": list(VALUE_TYPES)}}, ["team", "field"]),
        _fn("get_metrics", "Return recent datapoints of one metric for a service.",
            {"service": s, "metric": s}, ["service", "metric"]),
        _fn("tail_logs", "Return the latest log lines of a service.",
            {"service": s, "lines": {"type": "integer"}}, ["service", "lines"]),
        _fn("stop_instance", "Stop a running instance.",
            {"instance_id": s}, ["instance_id"]),
        _fn("set_price_alarm", "Create an alarm that fires when the hourly price of a service exceeds a value.",
            {"service": s, "hourly_price": s}, ["service", "hourly_price"]),
        _fn("snapshot_volume", "Take a snapshot of a volume.",
            {"volume_name": s}, ["volume_name"]),
    ]


@dataclass(frozen=True)
class Planted:
    index: int
    service: str
    value_type: str
    condition: str
    value: str
    lookalikes: tuple[str, ...]
    position_chars: int  # characters of history before the tool result holding the value


@dataclass
class Session:
    seed: int
    depth: int
    index: int
    messages: list[dict]
    planted: list[Planted]
    tools: list[dict]
    record_values: frozenset[str] = frozenset()  # every value in the six lookup records

    def question(self, i: int) -> dict:
        p = self.planted[i]
        return {"role": "user", "content": QUESTIONS[p.value_type].format(service=p.service)}

    @property
    def chars(self) -> int:
        return session_chars(self.messages)


def session_chars(messages: list[dict]) -> int:
    """Size measure used for both the budget and the calibration."""
    total = 0
    for m in messages:
        total += len(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            total += len(call["function"]["name"]) + len(call["function"]["arguments"])
    return total


# ---------------------------------------------------------------- values

def _instance_id(rng: random.Random) -> str:
    return "i-" + "".join(rng.choice(HEX) for _ in range(10))


def _price(rng: random.Random) -> str:
    # Four decimals, last digit never zero, so "0.4172" cannot be shortened by a
    # model that formats the value as a number.
    return f"0.{rng.randrange(100, 1000)}{rng.randrange(1, 10)}"


def _volume(rng: random.Random) -> str:
    return f"vol-{rng.choice(VOLUME_WORDS)}-{rng.randrange(100, 1000)}"


_MAKERS = {"instance_id": _instance_id, "hourly_price": _price, "volume_name": _volume}


def _mutable_positions(value_type: str, value: str) -> tuple[list[int], str]:
    if value_type == "instance_id":
        return list(range(2, len(value))), HEX
    if value_type == "hourly_price":
        return list(range(2, len(value))), DIGITS
    return list(range(len(value) - 3, len(value))), DIGITS


def make_lookalikes(rng: random.Random, value_type: str, value: str, n: int,
                    forbidden: set[str]) -> tuple[str, ...]:
    """Return n distinct values that differ from `value` in one or two positions."""
    positions, alphabet = _mutable_positions(value_type, value)
    out: list[str] = []
    seen = set(forbidden) | {value}
    while len(out) < n:
        chars = list(value)
        for pos in rng.sample(positions, rng.choice((1, 2))):
            chars[pos] = rng.choice([c for c in alphabet if c != chars[pos]])
        variant = "".join(chars)
        if value_type == "hourly_price" and variant.endswith("0"):
            continue
        if variant in seen:
            continue
        seen.add(variant)
        out.append(variant)
    return tuple(out)


# ---------------------------------------------------------------- turns

def _turn(user: str, tool: str, args: dict, result: dict, ack: str) -> dict:
    return {"user": user, "tool": tool, "args": args, "result": result, "ack": ack}


def _render(turns: list[dict]) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for n, t in enumerate(turns, start=1):
        call_id = f"call_{n:04d}"
        messages.append({"role": "user", "content": t["user"]})
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": t["tool"], "arguments": json.dumps(t["args"])},
            }],
        })
        messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(t["result"])})
        messages.append({"role": "assistant", "content": t["ack"]})
    return messages


def _turn_chars(t: dict) -> int:
    return (len(t["user"]) + len(t["tool"]) + len(json.dumps(t["args"]))
            + len(json.dumps(t["result"])) + len(t["ack"]))


def _metrics_turn(rng: random.Random, service: str) -> dict:
    metric = rng.choice(METRICS)
    hour = rng.randrange(0, 24)
    points = [{"t": f"{hour:02d}:{m:02d}", "v": round(rng.uniform(12, 950), 1)}
              for m in range(0, 60, 5)]
    return _turn(f"Check {metric} for {service}.", "get_metrics",
                 {"service": service, "metric": metric},
                 {"service": service, "metric": metric, "datapoints": points},
                 f"Metrics retrieved for {service}.")


def _logs_turn(rng: random.Random, service: str) -> dict:
    n = rng.randint(6, 12)
    lines = []
    for _ in range(n):
        req = "".join(rng.choice(HEX) for _ in range(8))
        lines.append(
            f"{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d} "
            f"{rng.choice(LOG_LEVELS)} {rng.choice(LOG_PATHS)} "
            f"status={rng.choice((200, 200, 200, 204, 404, 500))} "
            f"duration_ms={rng.randrange(3, 900)} request=req-{req}"
        )
    return _turn(f"Show the latest log lines for {service}.", "tail_logs",
                 {"service": service, "lines": n},
                 {"service": service, "lines": lines},
                 f"Logs retrieved for {service}.")


# ---------------------------------------------------------------- session

def build_session(seed: int, depth: int, index: int, char_budget: int,
                  n_lookalikes: int = 10) -> Session:
    """Build one session. `char_budget` is the minimum size of the history."""
    prng = random.Random(f"kvbench:{seed}:{depth}:{index}:planted")
    frng = random.Random(f"kvbench:{seed}:{depth}:{index}:filler")

    services = [f"{d}-{c}" for d in DOMAINS for c in COMPONENTS]
    prng.shuffle(services)
    cells = [(t, c) for t in VALUE_TYPES for c in CONDITIONS]
    prng.shuffle(cells)
    n_planted = len(cells)
    planted_services = services[:n_planted]
    pool = services[n_planted:]

    records = []
    used: set[str] = set()
    for service in planted_services:
        record = {"service": service}
        for vt in VALUE_TYPES:
            value = _MAKERS[vt](prng)
            while value in used:
                value = _MAKERS[vt](prng)
            used.add(value)
            record[vt] = value
        records.append(record)

    planted_turns = [
        _turn(f"Look up {r['service']}.", "lookup_service", {"service": r["service"]}, r,
              f"Lookup complete for {r['service']}.")
        for r in records
    ]

    lookalikes: dict[int, tuple[str, ...]] = {}
    listing_turns = []
    for i, (vt, cond) in enumerate(cells):
        if cond != "lookalike":
            continue
        variants = make_lookalikes(prng, vt, records[i][vt], n_lookalikes, used)
        used.update(variants)
        lookalikes[i] = variants
        owners, pool = pool[:n_lookalikes], pool[n_lookalikes:]
        team = prng.choice(TEAMS)
        listing_turns.append(_turn(
            f"List the {vt} of every service owned by the {team} team.", "list_inventory",
            {"team": team, "field": vt},
            {"team": team, "field": vt, "items": dict(zip(owners, variants))},
            f"Inventory listed for the {team} team."))

    fixed = len(SYSTEM_PROMPT) + sum(_turn_chars(t) for t in planted_turns + listing_turns)
    filler: list[dict] = []
    size = fixed
    while size < char_budget:
        maker = _metrics_turn if frng.random() < 0.5 else _logs_turn
        t = maker(frng, frng.choice(pool))
        filler.append(t)
        size += _turn_chars(t)

    # Look-alike listings land at random points after the planted block.
    tail = list(filler)
    for t in listing_turns:
        tail.insert(frng.randrange(len(tail) + 1), t)

    messages = _render(planted_turns + tail)

    planted = []
    for i, (vt, cond) in enumerate(cells):
        # Each turn renders to 4 messages after the system message; the tool
        # result is the third of them.
        before = session_chars(messages[: 1 + 4 * i + 2])
        planted.append(Planted(i, records[i]["service"], vt, cond, records[i][vt],
                               lookalikes.get(i, ()), before))
    record_values = frozenset(r[vt] for r in records for vt in VALUE_TYPES)
    return Session(seed, depth, index, messages, planted, tool_definitions(), record_values)
