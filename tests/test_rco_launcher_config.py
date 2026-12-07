"""Regression tests for the RCO distributed launcher network binding."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_PATTERN = re.compile(r"\btorchrun\b|python\s+-m\s+torch\.distributed\.run")


class RcoLauncherNetworkTests(unittest.TestCase):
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
                self.assertIn('export MASTER_ADDR="127.0.0.1"', source)
                self.assertIn('export GLOO_SOCKET_IFNAME="lo"', source)
                self.assertIn('export NCCL_SOCKET_IFNAME="=lo"', source)
                self.assertIn('export NCCL_SOCKET_FAMILY="AF_INET"', source)
                self.assertIn("--rdzv-backend=static", source)
                self.assertIn('--master-addr="$MASTER_ADDR"', source)
                self.assertIn('--master-port="$MASTER_PORT"', source)
                self.assertIn('RCO_MASTER_PORT="${RCO_MASTER_PORT:-29500}"', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
