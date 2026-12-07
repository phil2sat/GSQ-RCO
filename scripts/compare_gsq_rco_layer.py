#!/usr/bin/env python3
"""Compare the layer-0 GSQ checkpoint with its GSQ-seeded RCO refinement."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path


def _load_pass_report(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{label} report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError(f"{label} audit did not pass: {report.get('status')!r}")
    return report


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def compare(gsq_audit: dict, rco_audit: dict) -> dict:
    if gsq_audit.get("algorithm") != "GSQ":
        raise RuntimeError("The first audit report is not a GSQ audit.")
    quality = rco_audit.get("quality_comparison")
    if not isinstance(quality, dict) or quality.get("status") != "PASS":
        raise RuntimeError(
            "RCO audit has no successful GSQ-to-RCO layer quality comparison. "
            "Run RCO with RCO_INPUT_GSQ=1."
        )

    gsq_layer = int(gsq_audit.get("decoder_layer", -1))
    rco_layer = int(rco_audit.get("decoder_layer", -1))
    quality_layer = int(quality.get("decoder_layer", -1))
    if gsq_layer != rco_layer or gsq_layer != quality_layer:
        raise RuntimeError(
            "GSQ audit, RCO audit, and quality report refer to different decoder layers."
        )
    if rco_audit.get("input_mode") != "GSQ-seeded":
        raise RuntimeError("The RCO audit does not identify a GSQ-seeded input checkpoint.")
    gsq_audit_run_id = gsq_audit.get("run_id")
    quality_run_id = quality.get("gsq_run_id")
    rco_audit_run_id = rco_audit.get("gsq_run_id")
    for source_run_id in (quality_run_id, rco_audit_run_id):
        if gsq_audit_run_id and source_run_id and gsq_audit_run_id != source_run_id:
            raise RuntimeError(
                f"GSQ run ID mismatch: audit={gsq_audit_run_id}, "
                f"RCO report={source_run_id}"
            )

    required_metrics = (
        "gsq_vs_fp32",
        "gsq_rco_vs_gsq",
        "gsq_rco_vs_fp32",
    )
    for name in required_metrics:
        metric = quality.get(name)
        if not isinstance(metric, dict):
            raise RuntimeError(f"Missing quality metric: {name}")
        for field in ("mse", "rmse", "relative_l2", "cosine_similarity", "max_abs_error"):
            value = metric.get(field)
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RuntimeError(f"Invalid quality metric {name}.{field}: {value!r}")

    calibration_bits = int(quality.get("rco_calibration_bitwidth", -1))
    candidate_bits = [
        int(bits) for bits in quality.get("rco_candidate_bitwidths", [])
    ]
    if calibration_bits < 1 or calibration_bits not in candidate_bits:
        raise RuntimeError(
            "RCO quality report is missing a valid calibration bitwidth/candidate list."
        )

    gsq_relative = float(quality["gsq_vs_fp32"]["relative_l2"])
    hybrid_relative = float(quality["gsq_rco_vs_fp32"]["relative_l2"])
    improvement_percent = (
        100.0 * (gsq_relative - hybrid_relative) / gsq_relative
        if gsq_relative > 0 else None
    )

    return {
        "schema_version": 1,
        "status": "PASS",
        "comparison": "GSQ vs GSQ->RCO",
        "decoder_layer": quality_layer,
        "gsq_run_id": quality_run_id or gsq_audit_run_id,
        "samples": int(quality["samples"]),
        "rco_calibration_bitwidth": calibration_bits,
        "rco_candidate_bitwidths": candidate_bits,
        "evaluation_protocol": quality["evaluation_protocol"],
        "metrics": {
            "gsq_vs_fp32": quality["gsq_vs_fp32"],
            "gsq_rco_vs_gsq": quality["gsq_rco_vs_gsq"],
            "gsq_rco_vs_fp32": quality["gsq_rco_vs_fp32"],
        },
        "relative_l2_improvement_percent": improvement_percent,
        "gsq_rco_closer_to_fp32": hybrid_relative < gsq_relative,
        "lower_relative_l2_is_better": True,
        "audit_status": {
            "gsq": gsq_audit["status"],
            "rco": rco_audit["status"],
            "rco_candidate_pairs": rco_audit.get(
                "candidate_and_qparams_pairs_verified"
            ),
        },
        "sources": {
            "gsq_audit_report": gsq_audit.get("report"),
            "rco_audit_database": rco_audit.get("database"),
            "rco_quantization_report": rco_audit.get("report"),
        },
        "quality_scope_warning": (
            "This is a layer-0 reconstruction comparison on the RCO C4 calibration "
            "sequences. It is not a held-out perplexity benchmark or a full-model quality result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsq-audit", type=Path, required=True)
    parser.add_argument("--rco-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gsq_audit_path = args.gsq_audit.expanduser().resolve()
    rco_audit_path = args.rco_audit.expanduser().resolve()
    gsq_audit = _load_pass_report(gsq_audit_path, "GSQ")
    rco_audit = _load_pass_report(rco_audit_path, "RCO")
    result = compare(gsq_audit, rco_audit)
    result["sources"]["gsq_audit_report"] = str(gsq_audit_path)
    result["sources"]["rco_audit_report"] = str(rco_audit_path)

    output = args.output.expanduser().resolve()
    _atomic_write(output, result)
    print(
        "[GSQ/RCO QUALITY] PASS "
        f"layer={result['decoder_layer']} "
        f"GSQ_relative_L2={result['metrics']['gsq_vs_fp32']['relative_l2']:.6g} "
        f"GSQ_RCO_relative_L2={result['metrics']['gsq_rco_vs_fp32']['relative_l2']:.6g} "
        f"improvement={result['relative_l2_improvement_percent']}",
        flush=True,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
