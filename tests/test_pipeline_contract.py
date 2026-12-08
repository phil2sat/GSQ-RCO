"""Regression tests for the integrated layerwise GSQ-to-RCO production pipeline."""

from __future__ import annotations

import runpy
import shlex
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class PipelineContractTests(unittest.TestCase):
    def read(self, relative_path: str) -> str:
        return (ROOT / relative_path).read_text(encoding="utf-8")

    def test_top_level_pipeline_runs_inline_rco_then_global_search_and_final_gguf(self) -> None:
        source = self.read("run.sh")
        stages = (
            'run_stage "GSQ plus layerwise inline RCO FastOBQ"',
            'run_stage "GSQ source audit"',
            'run_stage "Build temporary GSQ reference model for global RCO Search"',
            'run_stage "Global RCO exact-budget Search"',
            'run_stage "RCO Build from the GSQ reference model"',
            'run_stage "Final GGUF conversion and size-target quantization"',
        )
        positions = [source.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("export RCO_INLINE_GSQ=1", source)
        self.assertIn("export RCO_EXPERTS_ONLY=1", source)
        self.assertIn('export RCO_INPUT_MODEL=', source)
        self.assertIn('GGUF_MODEL_DIR="$RCO_BUILD_DIR"', source)
        self.assertIn('[[ -s "$GGUF_OUTPUT" ]]', source)
        self.assertIn("ONE GGUF", source)
        self.assertIn("--bits 4", source)
        self.assertNotIn("run_rco_quantize.sh", source)
        self.assertNotIn("RCO_GSQ_INPUT=1", source)
        self.assertNotIn("GSQ_GGUF_OUTPUT", source)
        self.assertNotIn("export MODE=", source)

    def test_top_level_runner_resolves_repository_root_from_its_own_directory(self) -> None:
        source = self.read("run.sh")
        self.assertIn('ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"', source)
        self.assertNotIn('dirname "${BASH_SOURCE[0]}")/..', source)

    def test_gsq_launcher_installs_inline_rco_hooks_without_running_a_second_rco_process(self) -> None:
        source = self.read("scripts/run_gsq.sh")
        self.assertIn('export GSQ_MODEL_NAME="$MODEL"', source)
        self.assertNotIn('export GSQ_MODEL_NAME="$MODEL_NAME"', source)
        self.assertIn('python main.py "${ARGS[@]}"', source)
        self.assertIn('config["training"]["checkpoint_dir"] = checkpoints', source)
        self.assertIn('config["model"]["dtype"] = {"bf16": "bfloat16", "fp32": "float32"}[dtype]', source)
        self.assertIn('python "$ROOT/integration/install_rco.py"', source)
        self.assertIn('python "$ROOT/integration/install_gsq.py"', source)
        self.assertNotIn("run_rco_quantize.sh", source)
        self.assertNotIn("audit_gsq_layer.py", source)
        self.assertNotIn("GSQ_RCO=", source)

    def test_rco_fastobq_is_run_inside_the_gsq_layer_lifecycle(self) -> None:
        runner = self.read("integration/rco_inline.py")
        adapter = self.read("integration/gsq_gemma4_a4b.py")
        installer = self.read("integration/install_gsq.py")
        rco_adapter = self.read("integration/rco_gemma4.py")

        for marker in (
            "class _RCOModelBody(nn.Module)",
            "class _RCOModelView(nn.Module)",
            "self.gsq_model = wrapper.model",
            "self.model = _RCOModelView(self.gsq_model)",
            "self.language_model = language_model",
            "self.gsq_model(",
            "self.model.get_submodule(block_name)",
            "class RCOInlineRunner",
            "def prepare(self)",
            "def process_layer(self, layer_id: int)",
            "self._get_data(",
            "self._unfuse_block(block)",
            "self.quantizer._capture_expert_activations(",
            "self.quantizer._quantize_cached_experts(",
            "self.quantizer._replay_quantized_block(",
            "block.experts = original_experts",
            "self.quantizer._write_rtn_fallback_report(",
        ):
            self.assertIn(marker, runner)
        self.assertIn("def rco_prepare_inline(self, run_id):", adapter)
        self.assertIn("def rco_process_layer(self, layer_idx):", adapter)
        self.assertIn("def rco_finalize_inline(self, success=True):", adapter)
        self.assertIn("model.rco_prepare_inline(run_id)", installer)
        self.assertIn("model.rco_process_layer(layer_idx)", installer)
        self.assertIn("model.rco_finalize_inline(success=(exit_code == 0))", installer)
        self.assertIn('"GSQ-inline"', rco_adapter)
        self.assertIn('"expert_layers": sorted(', rco_adapter)

    def test_gsq_checkpoint_is_durable_before_inline_rco_processes_the_layer(self) -> None:
        installer = self.read("integration/install_gsq.py")
        start = installer.index("    progress_after_gpt =")
        end = installer.index("    if progress_after_gpt not in source:", start)
        patch = installer[start:end]
        self.assertLess(
            patch.index("model.get_layer_activations(gpt_all)"),
            patch.index("model.flush_pending_saves()"),
        )
        self.assertLess(
            patch.index("model.flush_pending_saves()"),
            patch.index("save_progress(config.training.checkpoint_dir, layer_idx"),
        )
        self.assertLess(
            patch.index("save_progress(config.training.checkpoint_dir, layer_idx"),
            patch.index("model.rco_process_layer(layer_idx)"),
        )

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

    def test_standalone_rco_quantize_runner_remains_supported(self) -> None:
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
        self.assertIn('CALIBRATION_BITWIDTH="${RCO_CALIBRATION_BITWIDTH:-4}"', search)
        self.assertIn('CALIBRATION_BITWIDTH="${RCO_CALIBRATION_BITWIDTH:-4}"', build)


    def test_run_sh_bridge_arguments_are_accepted_by_actual_bridge_cli(self) -> None:
        run_script = self.read("run.sh")
        marker = 'run_stage "Build temporary GSQ reference model for global RCO Search" \\\n'
        self.assertIn(marker, run_script)
        command_start = run_script.index(marker) + len(marker)
        command_end = run_script.index("\n\n", command_start)
        command_lines = run_script[command_start:command_end].splitlines()

        command_tokens = []
        for line in command_lines:
            line = line.strip()
            if line.endswith("\\"):
                line = line[:-1].rstrip()
            if line:
                command_tokens.extend(shlex.split(line))

        self.assertGreaterEqual(len(command_tokens), 3)
        self.assertEqual(command_tokens[0], "python")
        self.assertEqual(command_tokens[1], '$ROOT/integration/gsq_rco_bridge.py')

        substitutions = {
            "$MODEL": "/models/source",
            "$GSQ_RUN_DIR": "/checkpoints/gsq/run",
            "$GSQ_RUN_DIR/audit": "/checkpoints/gsq/run/audit",
            "$RCO_INPUT_MODEL": "/models/gsq-rco-overlay",
            "$NUM_LAYERS": "30",
            "$RCO_GROUP_SIZE": "64",
        }
        cli_args = [substitutions.get(item, item) for item in command_tokens[2:]]

        torch_stub = types.ModuleType("torch")
        compressed_stub = types.ModuleType("compressed_tensors")
        compressed_stub.PackedQuantizationCompressor = object
        safetensors_stub = types.ModuleType("safetensors")
        safetensors_stub.__path__ = []
        safetensors_torch_stub = types.ModuleType("safetensors.torch")
        safetensors_stub.safe_open = object()
        safetensors_stub.torch = safetensors_torch_stub
        safetensors_torch_stub.save_file = object()

        with patch.dict(
            sys.modules,
            {
                "torch": torch_stub,
                "compressed_tensors": compressed_stub,
                "safetensors": safetensors_stub,
                "safetensors.torch": safetensors_torch_stub,
            },
        ):
            namespace = runpy.run_path(
                str(ROOT / "integration/gsq_rco_bridge.py"),
                run_name="bridge_cli_test",
            )

        captured = {}

        def fake_build_full_overlay(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return {"decoder_layers": kwargs["num_layers"], "gsq_run_id": "test-run"}

        namespace["main"].__globals__["build_full_overlay"] = fake_build_full_overlay
        with patch.object(sys, "argv", ["gsq_rco_bridge.py", *cli_args]):
            self.assertEqual(namespace["main"](), 0)

        self.assertEqual(
            captured["kwargs"],
            {
                "num_layers": 30,
                "experts": 128,
                "group_size": 64,
                "bits": 4,
            },
        )
        self.assertEqual(
            [str(value) for value in captured["args"]],
            [
                "/models/source",
                "/checkpoints/gsq/run",
                "/checkpoints/gsq/run/audit",
                "/models/gsq-rco-overlay",
            ],
        )

    def test_bridge_requires_and_processes_every_layer(self) -> None:
        source = self.read("integration/gsq_rco_bridge.py")
        self.assertIn('def build_full_overlay(', source)
        self.assertIn('for layer in range(num_layers):', source)
        self.assertIn('"schema_version": 2', source)
        self.assertIn('"decoder_layers": num_layers', source)
        self.assertIn('--num-layers', source)
        self.assertIn('--audit-dir', source)
        self.assertNotIn('args.layer', source[source.index('def main() -> int:'):])

    def test_rco_retains_standalone_gsq_quality_comparison_and_reports_eta(self) -> None:
        source = self.read("integration/rco_gemma4.py")
        self.assertNotIn('if block_id != 0:', source)
        self.assertIn('"quality_comparison_by_layer"', source)
        self.assertIn('_gsq_rco_quality_records.append', source)
        self.assertIn('ETA_expert_quantization=', source)
        self.assertIn('expected_quality_layers', source)
        self.assertIn('"GSQ-inline"', source)

    def test_audit_is_read_only_and_validates_inline_rco_provenance(self) -> None:
        source = self.read("audit.sh")
        self.assertIn('MODE="${MODE:-GSQ_RCO}"', source)
        self.assertIn('GSQ_RCO|GSQ|RCO', source)
        self.assertIn('audit_gsq', source)
        self.assertIn('audit_rco', source)
        self.assertIn('"GSQ-inline"', source)
        self.assertIn('"expert_layers"', source)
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
