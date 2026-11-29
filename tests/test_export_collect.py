import csv
import tempfile
import unittest
from pathlib import Path

from kvbench.collect import parse_lines, restore, verified_dumps
from kvbench.export import PREFIX_COLS, RESULT_COLS, compact, dump_lines
from kvbench.mock_server import MockLlamaServer
from kvbench.runner import Config, load_calibration, run_grid


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class ExportCollectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "run"
        for setting, err in (("f16", 0.0), ("q4_0", 0.3)):
            server = MockLlamaServer(error_rate=err, no_call_rate=0.1 if err else 0.0).start()
            try:
                run_grid(Config(out=cls.out), [setting], [2000, 4000], 3, 1, url=server.url)
            finally:
                server.stop()
        cls.cal = load_calibration(cls.out / "calibration.json")
        cls.original = read(cls.out / "results.csv")
        cls.original_prefix = read(cls.out / "prefix.csv")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_restored(self, results, prefixes):
        with tempfile.TemporaryDirectory() as tmp:
            n_r, n_p = restore(results, prefixes, self.cal, Path(tmp), model="external")
            self.assertEqual((n_r, n_p), (len(self.original), len(self.original_prefix)))
            restored = {(r["setting"], r["depth"], r["session"], r["q_index"]): r
                        for r in read(Path(tmp) / "results.csv")}
            for row in self.original:
                got = restored[(row["setting"], row["depth"], row["session"], row["q_index"])]
                for col in ("service", "value_type", "condition", "expected", "got_tool", "got_value",
                            "called_tool", "arg_correct", "miss_label", "position_chars",
                            "prefix_tokens", "cache_n", "cache_reused", "ctk", "ctv", "ctx"):
                    self.assertEqual(got[col], row[col], (col, row))
            restored_prefix = {(r["setting"], r["depth"], r["session"]): r
                               for r in read(Path(tmp) / "prefix.csv")}
            for row in self.original_prefix:
                got = restored_prefix[(row["setting"], row["depth"], row["session"])]
                self.assertEqual(got["prefix_tokens"], row["prefix_tokens"])
                self.assertAlmostEqual(float(got["prompt_per_second"]), float(row["prompt_per_second"]), places=3)

    def test_live_rows_round_trip(self):
        lines = (["KVROW " + line for line in compact(self.out / "results.csv", RESULT_COLS)]
                 + ["KVPFX " + line for line in compact(self.out / "prefix.csv", PREFIX_COLS)])
        results, prefixes, tags = parse_lines(lines)
        self.assertEqual(tags, [])
        self.check_restored(results, prefixes)

    def test_dump_round_trip_with_console_noise(self):
        dump = dump_lines(self.out, "3")
        noisy = ["[  12.3] systemd[1]: something", "KVPROBE 00:00:01 hello"]
        for i, line in enumerate(dump):
            noisy.append(line)
            if i % 7 == 0:
                noisy.append("[  99.9] audit: unrelated kernel line")
        results, prefixes, tags = parse_lines(noisy + dump)  # a repeated dump is harmless
        self.assertEqual(tags, ["3"])
        self.check_restored(results, prefixes)

    def test_incomplete_or_damaged_dump_is_rejected(self):
        dump = dump_lines(self.out, "9")
        self.assertEqual(verified_dumps(dump[:-3] + dump[-1:]), {})
        damaged = list(dump)
        parts = damaged[2].split()
        parts[3] = ("A" if parts[3][0] != "A" else "B") + parts[3][1:]
        damaged[2] = " ".join(parts)
        self.assertEqual(verified_dumps(damaged), {})
        self.assertEqual(list(verified_dumps(dump)), ["9"])

    def test_dump_overrides_a_stale_live_row(self):
        live = ["KVROW " + line for line in compact(self.out / "results.csv", RESULT_COLS)]
        fields = live[0][6:].split(",")
        fields[6] = "0" if fields[6] == "1" else "1"   # flip arg_correct in the live copy
        stale = ["KVROW " + ",".join(fields)] + live[1:]
        results, prefixes, _ = parse_lines(stale + dump_lines(self.out, "1")
                                           + ["KVPFX " + l for l in compact(self.out / "prefix.csv", PREFIX_COLS)])
        self.check_restored(results, prefixes)

    def test_garbled_lines_are_ignored(self):
        lines = ["KVROW f16,2000,1,0", "KVROW not,a,row", "KVPFX ", "KVROW " + "x," * 18 + "y"]
        results, prefixes, _ = parse_lines(lines)
        self.assertEqual((results, prefixes), ({}, {}))


if __name__ == "__main__":
    unittest.main()
