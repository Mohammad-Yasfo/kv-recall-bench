"""Score one model reply against the planted value it should have reused."""

from __future__ import annotations

import json

from .sessions import ANSWER_TOOL, Planted

# Labels for `miss_label`. An empty label means the argument was correct.
NO_CALL = "no_call"            # the model answered in text
RELOOKUP = "relookup"          # the model called lookup_service again
WRONG_TOOL = "wrong_tool"
BAD_ARGS = "bad_args"          # arguments were not a JSON object
OTHER_RECORD = "other_record"  # a real value from the session, but from the wrong record or field
LOOKALIKE = "lookalike"        # one of the look-alike values
ONE_CHAR = "one_char"          # one edit away from the right value
INVENTED = "invented"

DISCIPLINE_LABELS = {NO_CALL, RELOOKUP, WRONG_TOOL, BAD_ARGS}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def first_tool_call(response: dict) -> tuple[str, object] | None:
    try:
        calls = response["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, AttributeError):
        return None
    if not calls:
        return None
    fn = calls[0].get("function") or {}
    return fn.get("name", ""), fn.get("arguments")


def reply_text(response: dict, limit: int = 300) -> str:
    """The text part of a reply, on one line, so a missed tool call can be read later."""
    try:
        text = response["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, AttributeError):
        return ""
    return " ".join(str(text).split())[:limit]


def _normalise(value_type: str, value: object) -> str:
    text = str(value).strip()
    if value_type == "hourly_price":
        text = text.lstrip("$").strip()
    return text


def score(target: Planted, all_planted: list[Planted], response: dict,
          record_values: frozenset[str] = frozenset()) -> dict:
    """Return called_tool, arg_correct, got_tool, got_value and miss_label.

    `called_tool` says whether the model called the expected tool with usable
    arguments. `arg_correct` says whether the value matches exactly. A reply
    that never reaches the right tool is a discipline failure, not a recall
    failure, and the report keeps the two apart.
    """
    out = {"called_tool": False, "arg_correct": False, "got_tool": "", "got_value": "", "miss_label": NO_CALL,
           "reply_text": ""}
    call = first_tool_call(response)
    if call is None:
        out["reply_text"] = reply_text(response)
        return out
    name, raw_args = call
    out["got_tool"] = name
    expected_tool, param = ANSWER_TOOL[target.value_type]
    if name != expected_tool:
        out["miss_label"] = RELOOKUP if name == "lookup_service" else WRONG_TOOL
        return out

    args = raw_args
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = None
    if not isinstance(args, dict) or param not in args:
        out["miss_label"] = BAD_ARGS
        return out

    got = _normalise(target.value_type, args[param])
    out["called_tool"] = True
    out["got_value"] = got
    if got == target.value:
        out["arg_correct"] = True
        out["miss_label"] = ""
    elif got in ({p.value for p in all_planted if p.index != target.index} | record_values):
        out["miss_label"] = OTHER_RECORD
    elif got in target.lookalikes:
        out["miss_label"] = LOOKALIKE
    elif edit_distance(got, target.value) == 1:
        out["miss_label"] = ONE_CHAR
    else:
        out["miss_label"] = INVENTED
    return out
