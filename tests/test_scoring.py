import json
import unittest

from kvbench import scoring
from kvbench.sessions import ANSWER_TOOL, build_session


def reply(tool=None, args=None, raw=None):
    if tool is None:
        return {"choices": [{"message": {"role": "assistant", "content": "It is done."}}]}
    arguments = raw if raw is not None else json.dumps(args)
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": tool, "arguments": arguments}}]}}]}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.session = build_session(7, 2000, 0, 0)
        self.planted = self.session.planted
        self.lookalike = next(p for p in self.planted if p.condition == "lookalike")
        self.unique = next(p for p in self.planted if p.condition == "unique")

    def call(self, target, value, **kw):
        tool, param = ANSWER_TOOL[target.value_type]
        return scoring.score(target, self.planted, reply(tool, {param: value}, **kw))

    def test_exact_value_is_correct(self):
        s = self.call(self.unique, self.unique.value)
        self.assertTrue(s["called_tool"])
        self.assertTrue(s["arg_correct"])
        self.assertEqual(s["miss_label"], "")

    def test_arguments_given_as_an_object_are_accepted(self):
        tool, param = ANSWER_TOOL[self.unique.value_type]
        r = reply(tool, None, raw={param: self.unique.value})
        self.assertTrue(scoring.score(self.unique, self.planted, r)["arg_correct"])

    def test_text_reply_is_no_call(self):
        s = scoring.score(self.unique, self.planted, reply())
        self.assertFalse(s["called_tool"])
        self.assertEqual(s["miss_label"], scoring.NO_CALL)
        self.assertEqual(s["reply_text"], "It is done.")

    def test_second_lookup_is_relookup(self):
        s = scoring.score(self.unique, self.planted, reply("lookup_service", {"service": "x"}))
        self.assertFalse(s["called_tool"])
        self.assertEqual(s["miss_label"], scoring.RELOOKUP)

    def test_other_tool_is_wrong_tool(self):
        s = scoring.score(self.unique, self.planted, reply("tail_logs", {"service": "x", "lines": 5}))
        self.assertEqual(s["miss_label"], scoring.WRONG_TOOL)

    def test_broken_arguments_are_bad_args(self):
        tool, _ = ANSWER_TOOL[self.unique.value_type]
        s = scoring.score(self.unique, self.planted, reply(tool, None, raw="{not json"))
        self.assertEqual(s["miss_label"], scoring.BAD_ARGS)
        s = scoring.score(self.unique, self.planted, reply(tool, {"other": "x"}))
        self.assertEqual(s["miss_label"], scoring.BAD_ARGS)

    def test_lookalike_value_is_labelled(self):
        s = self.call(self.lookalike, self.lookalike.lookalikes[0])
        self.assertTrue(s["called_tool"])
        self.assertFalse(s["arg_correct"])
        self.assertEqual(s["miss_label"], scoring.LOOKALIKE)

    def test_value_of_another_planted_record_is_labelled(self):
        other = next(p for p in self.planted
                     if p.value_type == self.unique.value_type and p.index != self.unique.index)
        s = self.call(self.unique, other.value)
        self.assertEqual(s["miss_label"], scoring.OTHER_RECORD)

    def test_non_target_field_of_another_record_is_labelled(self):
        targets = {p.value for p in self.planted}
        stray = next(v for v in sorted(self.session.record_values) if v not in targets)
        tool, param = ANSWER_TOOL[self.unique.value_type]
        s = scoring.score(self.unique, self.planted, reply(tool, {param: stray}),
                          self.session.record_values)
        self.assertEqual(s["miss_label"], scoring.OTHER_RECORD)

    def test_one_wrong_character_is_labelled(self):
        v = self.unique.value
        wrong = v[:-1] + ("x" if v[-1] != "x" else "y")
        self.assertEqual(self.call(self.unique, wrong)["miss_label"], scoring.ONE_CHAR)

    def test_unrelated_value_is_invented(self):
        self.assertEqual(self.call(self.unique, "something-else")["miss_label"], scoring.INVENTED)

    def test_price_tolerates_a_dollar_sign_and_number_type(self):
        price = next(p for p in self.planted if p.value_type == "hourly_price")
        self.assertTrue(self.call(price, "$" + price.value)["arg_correct"])
        self.assertTrue(self.call(price, float(price.value))["arg_correct"])

    def test_edit_distance(self):
        self.assertEqual(scoring.edit_distance("abc", "abc"), 0)
        self.assertEqual(scoring.edit_distance("abc", "abd"), 1)
        self.assertEqual(scoring.edit_distance("abc", "ab"), 1)
        self.assertEqual(scoring.edit_distance("kitten", "sitting"), 3)


if __name__ == "__main__":
    unittest.main()
