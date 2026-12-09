"""Layerwise native-GGUF candidate generation inside the GSQ lifecycle."""

from __future__ import annotations

import os
from pathlib import Path


class RCOInlineRunner:
    """Write GGUF candidate tensors while the corresponding GSQ layer is resident."""

    def __init__(self, gsq_model, run_id: str) -> None:
        from integration.gguf_candidates import GGUFCandidateDatabase

        self.gsq_model = gsq_model
        self.run_id = str(run_id)
        model_path = os.environ.get("RCO_GSQ_BASE_MODEL") or os.environ.get("MODEL")
        output_dir = os.environ.get("GGUF_CANDIDATE_DIR")
        llama_cpp_root = os.environ.get("LLAMA_CPP_ROOT", "/models/llama.cpp")
        if not model_path:
            raise RuntimeError("MODEL or RCO_GSQ_BASE_MODEL is required for GGUF candidates.")
        if not output_dir:
            raise RuntimeError("GGUF_CANDIDATE_DIR is required for GGUF candidate generation.")

        self.database = GGUFCandidateDatabase(
            model_path=Path(model_path),
            output_dir=Path(output_dir),
            llama_cpp_root=Path(llama_cpp_root),
            num_layers=int(gsq_model.num_layers),
            run_id=self.run_id,
        )
        self.completed_layers: list[int] = []

    def prepare(self) -> None:
        print(
            "[GSQ/RCO GGUF] Candidate database initialized. "
            "No second calibration pass, FastOBQ pass or expert replay is required.",
            flush=True,
        )

    def process_layer(self, layer_id: int) -> None:
        layer_id = int(layer_id)
        expected = len(self.completed_layers)
        if layer_id != expected:
            raise RuntimeError(
                f"GGUF candidate layers must be sequential: got {layer_id}, expected {expected}."
            )
        block = self.gsq_model.get_layer_module(layer_id)
        self.database.process_layer(layer_id, block)
        self.completed_layers.append(layer_id)

    def finalize(self, success: bool = True) -> None:
        if not success:
            self.database.manifest["status"] = "FAILED"
            self.database._save_manifest()
            return
        self.database.finalize()
