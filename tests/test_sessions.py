import json
import unittest
from collections import Counter

from kvbench.scoring import edit_distance
from kvbench.sessions import (ANSWER_TOOL, CONDITIONS, VALUE_TYPES, build_session,
                              session_chars, tool_definitions)


class SessionTests(unittest.TestCase):
    def test_same_inputs_give_the_same_session(self):
        a = build_session(7, 8000, 3, 20000)
        b = build_session(7, 8000, 3, 20000)
        self.assertEqual(a.messages, b.messages)
        self.assertEqual(a.planted, b.planted)

    def test_different_index_gives_a_different_session(self):
        a = build_session(7, 8000, 3, 20000)
        b = build_session(7, 8000, 4, 20000)
        self.assertNotEqual([p.value for p in a.planted], [p.value for p in b.planted])

    def test_planted_values_are_balanced(self):
        s = build_session(7, 2000, 0, 0)
        self.assertEqual(len(s.planted), 6)
        cells = Counter((p.value_type, p.condition) for p in s.planted)
        self.assertEqual(set(cells), {(t, c) for t in VALUE_TYPES for c in CONDITIONS})
        self.assertTrue(all(n == 1 for n in cells.values()))

    def test_lookalikes_are_close_distinct_and_never_the_target(self):
        for index in range(20):
            s = build_session(7, 2000, index, 0)
            for p in s.planted:
                if p.condition == "unique":
                    self.assertEqual(p.lookalikes, ())
                    continue
                self.assertEqual(len(p.lookalikes), 10)
                self.assertEqual(len(set(p.lookalikes)), 10)
                self.assertNotIn(p.value, p.lookalikes)
                for v in p.lookalikes:
                    self.assertEqual(len(v), len(p.value))
                    self.assertIn(edit_distance(v, p.value), (1, 2))

    def test_prices_never_end_in_zero(self):
        for index in range(30):
            s = build_session(7, 2000, index, 0)
            for p in s.planted:
                if p.value_type == "hourly_price":
                    for v in (p.value,) + p.lookalikes:
                        self.assertRegex(v, r"^0\.\d{3}[1-9]$")

    def test_budget_is_reached_without_a_large_overshoot(self):
        base = build_session(7, 8000, 1, 0)
        s = build_session(7, 8000, 1, 30000)
        self.assertGreaterEqual(s.chars, 30000)
        self.assertLess(s.chars, 30000 + 2500)
        self.assertGreater(s.chars, base.chars)

    def test_planted_values_do_not_depend_on_the_budget(self):
        small = build_session(7, 8000, 1, 0)
        large = build_session(7, 8000, 1, 30000)
        self.assertEqual([p.value for p in small.planted], [p.value for p in large.planted])

    def test_each_planted_value_appears_once_and_early(self):
        s = build_session(7, 8000, 2, 30000)
        text = json.dumps(s.messages)
        for p in s.planted:
            self.assertEqual(text.count(p.value), 1, p)
            self.assertLess(p.position_chars, 2500)
        # the planted lookups are the first six tool calls
        calls = [m["tool_calls"][0]["function"]["name"] for m in s.messages if m.get("tool_calls")]
        self.assertEqual(calls[:6], ["lookup_service"] * 6)
        self.assertNotIn("lookup_service", calls[6:])

    def test_lookalike_listings_are_in_the_history(self):
        s = build_session(7, 8000, 2, 30000)
        text = json.dumps(s.messages)
        for p in s.planted:
            for v in p.lookalikes:
                self.assertEqual(text.count(v), 1)

    def test_messages_are_well_formed(self):
        s = build_session(7, 8000, 5, 12000)
        self.assertEqual(s.messages[0]["role"], "system")
        names = {t["function"]["name"] for t in tool_definitions()}
        open_call = None
        for m in s.messages[1:]:
            if m.get("tool_calls"):
                call = m["tool_calls"][0]
                self.assertIn(call["function"]["name"], names)
                json.loads(call["function"]["arguments"])
                open_call = call["id"]
            elif m["role"] == "tool":
                self.assertEqual(m["tool_call_id"], open_call)
                json.loads(m["content"])
        self.assertEqual(s.messages[-1]["role"], "assistant")
        self.assertEqual(session_chars(s.messages), s.chars)

    def test_questions_name_the_service_but_not_the_value(self):
        s = build_session(7, 2000, 0, 0)
        for i, p in enumerate(s.planted):
            q = s.question(i)["content"]
            self.assertIn(p.service, q)
            self.assertNotIn(p.value, q)
            self.assertIn(p.value_type, ANSWER_TOOL)


if __name__ == "__main__":
    unittest.main()
