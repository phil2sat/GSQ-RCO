"""Regression tests for the RCO single-worker IPv4 distributed launch."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_PATTERN = re.compile(r"\btorchrun\b|python\s+-m\s+torch\.distributed\.run")


class RcoLauncherNetworkTests(unittest.TestCase):
    def test_resume_mode_preserves_existing_artifacts(self) -> None:
        source = (ROOT / "scripts" / "run_rco_quantize.sh").read_text(encoding="utf-8")
        self.assertIn('RCO_RESUME="${RCO_RESUME:-0}"', source)
        self.assertIn('export RCO_RESUME', source)
        self.assertIn('if [[ "${FORCE:-0}" == "1" && "$RCO_RESUME" == "1" ]]; then', source)
        self.assertIn('Set RCO_RESUME=1 to continue or FORCE=1 to rebuild it.', source)
        self.assertIn('--calibration_data "$RCO_CALIBRATION_DATA"', source)

    def test_rco_launchers_refresh_the_vendored_adapter(self) -> None:
        for relative_path in (
            "scripts/run_rco_quantize.sh",
            "scripts/run_rco_search.sh",
        ):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertIn('integration/install_rco.py', source)
                self.assertIn('--adapter "$ROOT/integration/rco_gemma4.py"', source)

    def test_every_distributed_launcher_is_ipv4_loopback_only(self) -> None:
        launchers = []
        for directory in (ROOT / "scripts", ROOT / "integration"):
            for path in sorted(directory.rglob("*")):
                if path.suffix not in {".sh", ".py"} or not path.is_file():
                    continue
                source = path.read_text(encoding="utf-8")
                if LAUNCH_PATTERN.search(source):
                    launchers.append((path.relative_to(ROOT).as_posix(), source))

        self.assertEqual(
            [path for path, _ in launchers],
            ["scripts/run_rco_quantize.sh"],
            "Update this regression test when adding another distributed launcher.",
        )

        for path, source in launchers:
            with self.subTest(path=path):
                self.assertNotIn("--standalone", source)
        self.assertNotIn("torch.distributed.run", source)
        self.assertIn("export RANK=0", source)
        self.assertIn("export WORLD_SIZE=1", source)
        self.assertIn('exec python "$ROOT/integration/run_rco.py"', source)
                self.assertIn('export MASTER_ADDR="127.0.0.1"', source)
                self.assertIn('export GLOO_SOCKET_IFNAME="lo"', source)
                self.assertIn('export NCCL_SOCKET_IFNAME="=lo"', source)
                self.assertIn('export NCCL_SOCKET_FAMILY="AF_INET"', source)
                self.assertNotIn("--rdzv-backend", source)
                self.assertNotIn("--master-addr", source)
                self.assertNotIn("--master-port", source)
                self.assertIn('RCO_MASTER_PORT="${RCO_MASTER_PORT:-29500}"', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
