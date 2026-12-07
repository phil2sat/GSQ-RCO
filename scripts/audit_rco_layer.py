#!/usr/bin/env python3
"""Audit a real RCO Gemma 4 layer database and its RTN/replay report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bitwidths", type=int, nargs="+", default=[3, 4, 5, 8])
    parser.add_argument("--expected-replay-samples", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.experts < 1 or args.group_size < 1:
        raise SystemExit("experts and group-size must be positive.")
    if not args.database.is_dir():
        raise SystemExit(f"RCO database directory does not exist: {args.database}")
    if not args.report.is_file():
        raise SystemExit(f"RTN fallback report does not exist: {args.report}")

    from quant.qparams import dequantize_from_qparams, load_qparams

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise SystemExit(f"RTN report status is not PASS: {report.get('status')!r}")
    if args.layer not in report.get("run_scope", {}).get("decoder_layers_replayed", []):
        raise SystemExit("The requested decoder layer is absent from the replay validation report.")
    if len(report.get("replay_validation", [])) < args.expected_replay_samples:
        raise SystemExit(
            f"Expected at least {args.expected_replay_samples} replay records, "
            f"found {len(report.get('replay_validation', []))}."
        )
    for replay in report["replay_validation"]:
        if replay.get("decoder_layer") == args.layer and replay.get("finite") is not True:
            raise SystemExit(f"Non-finite replay record: {replay}")

    projections = {
        "gate_proj": (704, 2816),
        "up_proj": (704, 2816),
        "down_proj": (2816, 704),
    }
    checked = 0
    fallback_modules = {
        item["module_name"]: item
        for item in report.get("fallbacks", [])
    }
    for expert_id in range(args.experts):
        for projection, shape in projections.items():
            module_name = (
                f"model.language_model.layers.{args.layer}.experts."
                f"{expert_id}.{projection}"
            )
            layer_dir = args.database / module_name
            if not layer_dir.is_dir():
                raise SystemExit(f"Missing expert projection directory: {layer_dir}")
            if shape[1] % args.group_size:
                raise SystemExit(f"Group size does not divide {module_name} input width.")

            for bits in args.bitwidths:
                candidate_path = layer_dir / f"{bits}.pth"
                qparams_path = layer_dir / f"{bits}_qparams.pt"
                if not candidate_path.is_file() or not qparams_path.is_file():
                    raise SystemExit(
                        f"Missing candidate or qparams for {module_name} at {bits} bits."
                    )
                candidate = torch.load(
                    candidate_path, map_location="cpu", weights_only=True
                )
                bundle = load_qparams(layer_dir, bits)
                reconstructed = dequantize_from_qparams(bundle)

                if tuple(candidate.shape) != shape:
                    raise SystemExit(
                        f"Candidate shape mismatch for {module_name} {bits}-bit: "
                        f"{tuple(candidate.shape)} != {shape}"
                    )
                if tuple(bundle["qweight"].shape) != shape:
                    raise SystemExit(f"QParams weight shape mismatch: {module_name} {bits}-bit")
                if tuple(bundle["scales"].shape) != (shape[0], shape[1] // args.group_size):
                    raise SystemExit(f"QParams scale shape mismatch: {module_name} {bits}-bit")
                if bundle.get("bits") != bits or bundle.get("group_size") != args.group_size:
                    raise SystemExit(f"QParams metadata mismatch: {module_name} {bits}-bit")
                if bundle.get("sym") is not True or bundle.get("perchannel") is not True:
                    raise SystemExit(f"Quantization mode mismatch: {module_name} {bits}-bit")
                if bundle.get("act_order") is not False:
                    raise SystemExit(f"Unexpected activation ordering: {module_name} {bits}-bit")
                if not torch.isfinite(candidate).all():
                    raise SystemExit(f"Candidate contains NaN/Inf: {candidate_path}")
                if not torch.isfinite(bundle["scales"]).all() or torch.any(bundle["scales"] <= 0):
                    raise SystemExit(f"Invalid scales: {qparams_path}")
                if not torch.isfinite(bundle["zeros"]).all():
                    raise SystemExit(f"Invalid zero points: {qparams_path}")
                max_code = int(bundle["qweight"].max().item())
                if max_code > (1 << bits) - 1:
                    raise SystemExit(f"Quantized code exceeds {bits}-bit range: {qparams_path}")
                torch.testing.assert_close(candidate, reconstructed, rtol=1e-5, atol=1e-6)
                checked += 1

    expected_modules = args.experts * len(projections)
    fallback_count = len(fallback_modules)
    if fallback_count != report.get("summary", {}).get("fallback_modules"):
        raise SystemExit("RTN report fallback module count does not match its entries.")
    expected_names = {
        f"model.language_model.layers.{args.layer}.experts.{expert_id}.{projection}"
        for expert_id in range(args.experts)
        for projection in projections
    }
    unexpected = set(fallback_modules) - expected_names
    if unexpected:
        raise SystemExit(f"RTN report contains modules outside the audited layer: {sorted(unexpected)[:5]}")

    summary = {
        "status": "PASS",
        "decoder_layer": args.layer,
        "experts": args.experts,
        "projections_per_expert": len(projections),
        "expected_modules": expected_modules,
        "candidate_and_qparams_pairs_verified": checked,
        "bitwidths": args.bitwidths,
        "group_size": args.group_size,
        "rtn_fallback_modules": fallback_count,
        "replay_records": len(report["replay_validation"]),
        "report": str(args.report),
        "database": str(args.database),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
