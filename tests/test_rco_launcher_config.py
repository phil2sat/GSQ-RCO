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
        self.assertIn("export RCO_RESUME", source)
        self.assertIn('if [[ "${FORCE:-0}" == "1" && "$RCO_RESUME" == "1" ]]; then', source)
        self.assertIn("Set RCO_RESUME=1 to continue or FORCE=1 to rebuild it.", source)
        self.assertIn('--calibration_data "$RCO_CALIBRATION_DATA"', source)

    def test_rco_launchers_refresh_the_vendored_adapter(self) -> None:
        for relative_path in (
            "scripts/run_rco_quantize.sh",
            "scripts/run_rco_search.sh",
        ):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertIn("integration/install_rco.py", source)
                self.assertIn('--adapter "$ROOT/integration/rco_gemma4.py"', source)

    def test_scratch_writes_default_to_local_models_storage(self) -> None:
        gsq = (ROOT / "scripts" / "run_gsq.sh").read_text(encoding="utf-8")
        self.assertIn(
            'GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/models/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"',
            gsq,
        )
        launcher_paths = (
            "scripts/run_gsq.sh",
            "scripts/run_rco_quantize.sh",
            "scripts/run_rco_search.sh",
            "scripts/run_rco_pipeline.sh",
            "scripts/run_gguf_export.sh",
        )
        for relative_path in launcher_paths:
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertNotRegex(
                    source,
                    r"(?m)^\\s*export (?:HF_HOME|HF_DATASETS_CACHE|TRANSFORMERS_CACHE)=",
                )

        for relative_path in (
            "scripts/run_rco_search.sh",
            "scripts/run_rco_pipeline.sh",
        ):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertIn(
                    "/models/gemma4-gsq-rco/rco-search-offload",
                    source,
                )
                self.assertNotIn("/daten/gemma4-gsq-rco/rco-search-offload", source)

        self.assertNotIn("/daten/gemma4-gsq-rco/gsq/", gsq)

    def test_quantization_uses_direct_single_worker_launch(self) -> None:
        source = (ROOT / "scripts" / "run_rco_quantize.sh").read_text(encoding="utf-8")
        self.assertNotRegex(source, LAUNCH_PATTERN)
        self.assertIn('export MASTER_ADDR="127.0.0.1"', source)
        self.assertIn('export MASTER_PORT="$RCO_MASTER_PORT"', source)
        self.assertIn('export RANK=0', source)
        self.assertIn('export WORLD_SIZE=1', source)
        self.assertIn('export LOCAL_RANK=0', source)
        self.assertIn('export LOCAL_WORLD_SIZE=1', source)
        self.assertIn('exec python "$ROOT/integration/run_rco.py"', source)
        self.assertNotIn("--rdzv-backend", source)
        self.assertNotIn("--master-addr", source)
        self.assertNotIn("--master-port", source)

    def test_no_other_distributed_launcher_is_declared(self) -> None:
        launchers = []
        for directory in (ROOT / "scripts", ROOT / "integration"):
            for path in sorted(directory.rglob("*")):
                if path.suffix not in {".sh", ".py"} or not path.is_file():
                    continue
                source = path.read_text(encoding="utf-8")
                if LAUNCH_PATTERN.search(source):
                    launchers.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(launchers, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
