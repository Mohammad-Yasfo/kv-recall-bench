import csv
import tempfile
import unittest
from pathlib import Path

from kvbench.mock_server import MockLlamaServer
from kvbench.report import build_report, read_csv
from kvbench.runner import Config, load_calibration, run_grid


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class EndToEndTests(unittest.TestCase):
    def run_mock(self, out: Path, setting="f16", depths=(2000, 4000), sessions=3, rep=1, **mock_kw):
        server = MockLlamaServer(**mock_kw).start()
        try:
            return run_grid(Config(out=out), [setting], list(depths), sessions, rep, url=server.url)
        finally:
            server.stop()

    def test_perfect_server_scores_full_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = self.run_mock(out)
            self.assertEqual(written, 2 * 3 * 6)
            data = rows(out / "results.csv")
            self.assertEqual(len(data), 36)
            self.assertTrue(all(r["arg_correct"] == "1" and r["called_tool"] == "1" for r in data))
            self.assertTrue(all(r["miss_label"] == "" for r in data))
            self.assertTrue(all(r["cache_reused"] == "1" for r in data))
            self.assertEqual(len(rows(out / "prefix.csv")), 6)
            self.assertTrue((out / "run_meta.json").exists())

    def test_depth_targets_are_met(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_mock(out, depths=(4000, 12000), sessions=2)
            cal = load_calibration(out / "calibration.json")
            self.assertGreater(cal.b, 0)
            for r in rows(out / "prefix.csv"):
                depth, tokens = int(r["depth"]), int(r["prefix_tokens"])
                self.assertLess(abs(tokens - depth) / depth, 0.08, r)

    def test_a_second_run_resumes_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_mock(out)
            self.assertEqual(self.run_mock(out), 0)
            self.assertEqual(len(rows(out / "results.csv")), 36)
            # more sessions only adds the missing ones
            self.assertEqual(self.run_mock(out, sessions=4), 2 * 1 * 6)

    def test_sessions_are_identical_across_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_mock(out, setting="f16", depths=(2000,))
            self.run_mock(out, setting="q4_0", depths=(2000,))
            data = rows(out / "results.csv")
            f16 = {(r["session"], r["q_index"]): r["expected"] for r in data if r["setting"] == "f16"}
            q4 = {(r["session"], r["q_index"]): r["expected"] for r in data if r["setting"] == "q4_0"}
            self.assertEqual(f16, q4)
            self.assertEqual(len(f16), 18)

    def test_faulty_server_produces_labelled_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_mock(out, setting="f16", depths=(2000,), sessions=10)
            self.run_mock(out, setting="q4_0", depths=(2000,), sessions=10,
                          error_rate=0.3, no_call_rate=0.1)
            data = [r for r in rows(out / "results.csv") if r["setting"] == "q4_0"]
            labels = {r["miss_label"] for r in data}
            self.assertIn("no_call", labels)
            self.assertTrue(labels & {"one_char", "lookalike"})
            self.assertTrue(labels <= {"", "no_call", "one_char", "lookalike"})
            wrong = sum(1 for r in data if r["arg_correct"] == "0")
            self.assertTrue(5 <= wrong <= 40, wrong)
            text = build_report(read_csv(out / "results.csv"), read_csv(out / "prefix.csv"))
            self.assertIn("Paired comparison with f16", text)
            self.assertIn("Misses by type", text)

    def test_url_mode_rejects_several_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_grid(Config(out=Path(tmp)), ["f16", "q4_0"], [2000], 1, 1, url="http://127.0.0.1:1")


if __name__ == "__main__":
    unittest.main()
