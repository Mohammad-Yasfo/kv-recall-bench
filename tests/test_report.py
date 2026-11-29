import unittest

from kvbench.report import build_report, cluster_bootstrap, mcnemar_exact, wilson
from kvbench.server import parse_kv_log


def row(setting, depth, session, q, correct, rep=1, called=1, label="", condition="unique"):
    return {
        "setting": setting, "depth": str(depth), "rep": str(rep), "session": str(session),
        "q_index": str(q), "condition": condition, "called_tool": str(called),
        "arg_correct": str(correct), "miss_label": label, "got_tool": "stop_instance",
        "got_value": "v" if correct else "w", "prefix_tokens": "2000",
        "predicted_per_second": "20.0", "cache_reused": "1",
        "kv_k_mib": "100.0" if setting == "f16" else "30.0",
        "kv_v_mib": "100.0" if setting == "f16" else "30.0", "ctx": "4048",
    }


class StatsTests(unittest.TestCase):
    def test_wilson_matches_a_known_value(self):
        lo, hi = wilson(45, 50)
        self.assertAlmostEqual(lo, 0.7864, places=3)
        self.assertAlmostEqual(hi, 0.9565, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(mcnemar_exact(0, 5), 0.0625)
        self.assertEqual(mcnemar_exact(3, 3), 1.0)

    def test_bootstrap_interval_contains_the_point_estimate(self):
        base = {(s, q): 1 for s in range(20) for q in range(6)}
        other = {(s, q): 0 if (s < 4 and q < 3) else 1 for s in range(20) for q in range(6)}
        lo, hi = cluster_bootstrap(base, other, seed=1)
        self.assertLessEqual(lo, -0.1)
        self.assertGreaterEqual(hi, -0.1)
        self.assertLess(hi, 0.0)

    def test_bootstrap_of_identical_runs_is_zero(self):
        base = {(s, q): (s + q) % 2 for s in range(10) for q in range(6)}
        self.assertEqual(cluster_bootstrap(base, dict(base)), (0.0, 0.0))


class KvLogTests(unittest.TestCase):
    def test_parses_types_and_sizes(self):
        log = ("llama_kv_cache: size = 864.00 MiB (16384 cells, 36 layers, 1/1 seqs), "
               "K (q4_0): 432.00 MiB, V (q4_0): 432.00 MiB\n")
        self.assertEqual(parse_kv_log(log), {"kv_k_type": "q4_0", "kv_k_mib": 432.0,
                                             "kv_v_type": "q4_0", "kv_v_mib": 432.0})

    def test_returns_none_without_the_line(self):
        self.assertIsNone(parse_kv_log("server listening\n"))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for s in range(10):
            for q in range(6):
                cond = "unique" if q < 3 else "lookalike"
                self.rows.append(row("f16", 2000, s, q, 1, condition=cond))
                wrong = s < 2 and q >= 3
                self.rows.append(row("q4_0", 2000, s, q, 0 if wrong else 1,
                                     label="lookalike" if wrong else "", condition=cond))
                self.rows.append(row("f16", 2000, s, q, 1, rep=2, condition=cond))
        self.prefix = [{"setting": st, "depth": "2000", "rep": "1", "session": str(s),
                        "prefix_tokens": "2000", "prompt_n": "1990", "prompt_ms": "24875.0",
                        "prompt_per_second": "80.0"}
                       for st in ("f16", "q4_0") for s in range(10)]

    def test_empty_results(self):
        self.assertEqual(build_report([], []), "No results yet.")

    def test_recall_and_paired_tables(self):
        text = build_report(self.rows, self.prefix)
        self.assertIn("| 2000 | f16 | 60 | 100.0% | 100.0% |", text)
        self.assertIn("| 2000 | q4_0 | 60 | 100.0% | 90.0% |", text)
        # look-alike recall for q4_0: 24 of 30
        self.assertIn("| 100.0% | 80.0% | 2000 |", text)
        self.assertIn("| 2000 | q4_0 | 10 | 60 | 6 | 0 | -10.0 pts |", text)
        self.assertIn("| 0.031 |", text)

    def test_noise_floor_and_miss_tables(self):
        text = build_report(self.rows, self.prefix)
        self.assertIn("| 2000 | f16 | 1 vs 2 | 60 | 0 | 0 |", text)
        self.assertIn("| 2000 | q4_0 | 6 |", text)

    def test_memory_speed_and_sessions_tables(self):
        text = build_report(self.rows, self.prefix, model_gb=4.0, instance_ram_gb=32.0,
                            price_per_hour=0.58)
        self.assertIn("| 2000 | f16 | 4048 | 200 | 80.0 | 0.4 | 20.0 | 100.0% |", text)
        self.assertIn("| 2000 | q4_0 | 4048 | 60 | 80.0 | 0.4 | 20.0 | 100.0% |", text)
        # 27 GB free: 138 sessions at 200 MiB, 460 at 60 MiB
        self.assertIn("| 2000 | f16 | 0.20 | 138 | $0.0042 |", text)
        self.assertIn("| 2000 | q4_0 | 0.06 | 460 | $0.0013 |", text)

    def test_interval_is_left_out_for_few_sessions(self):
        few = [r for r in self.rows if int(r["session"]) < 3]
        text = build_report(few, self.prefix)
        self.assertIn("| 2000 | q4_0 | 3 | 18 | 6 | 0 | -33.3 pts | too few sessions |", text)


if __name__ == "__main__":
    unittest.main()
