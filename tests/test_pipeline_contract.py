"""Regression tests for the one-model GSQ-to-RCO production pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PipelineContractTests(unittest.TestCase):
    def read(self, relative_path: str) -> str:
        return (ROOT / relative_path).read_text(encoding="utf-8")

    def test_top_level_pipeline_connects_every_weight_stage(self) -> None:
        source = self.read("run.sh")
        stages = (
            'run_stage "GSQ quantization"',
            'run_stage "GSQ source audit"',
            'run_stage "Full-model GSQ to RCO checkpoint"',
            'run_stage "RCO FastOBQ candidate generation"',
            'run_stage "RCO exact-budget search"',
            'run_stage "RCO checkpoint materialization"',
            'run_stage "Final GGUF conversion and size-target quantization"',
        )
        positions = [source.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('RCO_GSQ_INPUT=1', source)
        self.assertIn('RCO_INPUT_MODEL=', source)
        self.assertIn('GGUF_MODEL_DIR="$RCO_BUILD_DIR"', source)
        self.assertIn('[[ -s "$GGUF_OUTPUT" ]]', source)
        self.assertIn('ONE MODEL / ONE GGUF', source)
        self.assertNotIn('GSQ_GGUF_OUTPUT', source)
        self.assertNotIn('export MODE=', source)

    def test_top_level_runner_resolves_repository_root_from_its_own_directory(self) -> None:
        source = self.read("run.sh")
        self.assertIn('ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"', source)
        self.assertNotIn('dirname "${BASH_SOURCE[0]}")/..', source)

    def test_gsq_launcher_only_runs_gsq_quantization(self) -> None:
        source = self.read("scripts/run_gsq.sh")
        self.assertIn('export GSQ_MODEL_NAME="$MODEL"', source)
        self.assertNotIn('export GSQ_MODEL_NAME="$MODEL_NAME"', source)
        self.assertIn('python main.py "${ARGS[@]}"', source)
        self.assertIn('config["training"]["checkpoint_dir"] = checkpoints', source)
        self.assertIn('This launcher runs GSQ only.', source)
        self.assertNotIn('audit_gsq_layer.py', source)
        self.assertNotIn('run_rco_quantize.sh', source)
        self.assertNotIn('GSQ_RCO=', source)

    def test_gsq_eta_uses_actual_gemma_layer_and_expert_structure(self) -> None:
        adapter = self.read("integration/gsq_gemma4_a4b.py")
        estimator = self.read("integration/gsq_eta.py")
        installer = self.read("integration/install_gsq.py")
        self.assertIn("enable_moe_block", adapter)
        self.assertIn("GSQArchitectureETA", adapter)
        self.assertIn("expert_work_units", adapter)
        self.assertIn("record_expert", adapter)
        self.assertIn("[GSQ MODEL-WIDE ETA] scope=all-decoder-layers", adapter)
        self.assertIn("decoder_layers=", adapter)
        self.assertIn("completed (", adapter)
        self.assertIn("remaining)", adapter)
        self.assertIn("format_model_eta", adapter)
        self.assertIn("remaining_expert_units", estimator)
        self.assertIn("gsq_eta_begin_layer", installer)
        self.assertIn("gsq_eta_finish_layer", installer)
        self.assertIn('with_name("gsq_eta.py")', installer)
        expert_initializer = adapter[
            adapter.index("def _initialize_one_expert_gptq"):
            adapter.index("def get_layer_initialization")
        ]
        self.assertNotIn("torch.cuda.empty_cache()", expert_initializer)
        self.assertIn("cleanup_due = (expert_id + 1) % 8 == 0", adapter)
        self.assertIn("group cleanup=", adapter)
        self.assertIn("torch.cuda.empty_cache()", adapter)

    def test_rco_fastobq_consumes_the_full_gsq_derived_input(self) -> None:
        source = self.read("scripts/run_rco_quantize.sh")
        self.assertIn('MODEL_FOR_RCO="${RCO_INPUT_MODEL:-$BASE_MODEL}"', source)
        self.assertIn('RCO_GSQ_INPUT="${RCO_GSQ_INPUT:-0}"', source)
        self.assertIn('export RCO_GSQ_INPUT', source)
        self.assertIn('gsq-rco-input.json', source)
        self.assertIn('--model_name_or_path "$MODEL_FOR_RCO"', source)
        self.assertIn('RCO_GSQ_RUN_ID', source)
        self.assertNotIn('audit_gsq_layer.py', source)
        self.assertNotIn('audit_rco_layer.py', source)

    def test_search_and_build_use_the_same_rco_input_model(self) -> None:
        search = self.read("scripts/run_rco_search.sh")
        build = self.read("scripts/run_rco_build.sh")
        self.assertIn('MODEL_FOR_SEARCH="${RCO_INPUT_MODEL:-$MODEL}"', search)
        self.assertIn('--model "$MODEL_FOR_SEARCH"', search)
        self.assertIn('MODEL_FOR_BUILD="${RCO_INPUT_MODEL:-$MODEL}"', build)
        self.assertIn('--model "$MODEL_FOR_BUILD"', build)

    def test_bridge_requires_and_processes_every_layer(self) -> None:
        source = self.read("integration/gsq_rco_bridge.py")
        self.assertIn('def build_full_overlay(', source)
        self.assertIn('for layer in range(num_layers):', source)
        self.assertIn('"schema_version": 2', source)
        self.assertIn('"decoder_layers": num_layers', source)
        self.assertIn('--num-layers', source)
        self.assertIn('--audit-dir', source)
        self.assertNotIn('args.layer', source[source.index('def main() -> int:'):])

    def test_rco_captures_quality_metrics_for_all_layers_and_reports_eta(self) -> None:
        source = self.read("integration/rco_gemma4.py")
        self.assertNotIn('if block_id != 0:', source)
        self.assertIn('"quality_comparison_by_layer"', source)
        self.assertIn('_gsq_rco_quality_records.append', source)
        self.assertIn('ETA_expert_quantization=', source)
        self.assertIn('expected_quality_layers', source)

    def test_audit_is_read_only_and_defaults_to_combined_scope(self) -> None:
        source = self.read("audit.sh")
        self.assertIn('MODE="${MODE:-GSQ_RCO}"', source)
        self.assertIn('GSQ_RCO|GSQ|RCO', source)
        self.assertIn('audit_gsq', source)
        self.assertIn('audit_rco', source)
        self.assertIn('quality_comparison_by_layer', source)
        for stage in (
            'scripts/run_gsq.sh',
            'scripts/run_rco_quantize.sh',
            'scripts/run_rco_search.sh',
            'scripts/run_rco_build.sh',
            'scripts/run_gguf_export.sh',
        ):
            self.assertNotIn(stage, source)

    def test_legacy_orchestrators_delegate_to_run_sh(self) -> None:
        for path in ("scripts/run_all.sh", "scripts/run_rco_pipeline.sh"):
            source = self.read(path)
            self.assertIn('exec bash "$ROOT/run.sh" "$@"', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
