import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class GsqWalltimeLauncherTests(unittest.TestCase):
    def test_walltime_launcher_measures_complete_gsq_process(self):
        source = (ROOT / "scripts" / "measure_gsq_walltime.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('TIME_BIN="/usr/bin/time"', source)
        self.assertIn('"$TIME_BIN" -v -o "$TIME_REPORT" bash "$ROOT/scripts/run_gsq.sh"', source)
        self.assertIn("START_NS=", source)
        self.assertIn("END_NS=", source)
        self.assertIn("wall_seconds=", source)
        self.assertIn("exit_status=", source)
        self.assertIn("Maximum resident set size", source)
        self.assertIn("GSQ_WALLTIME_DIR", source)


if __name__ == "__main__":
    unittest.main()
