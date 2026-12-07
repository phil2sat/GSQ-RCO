#!/usr/bin/env python3
"""Audit the generated Gemma 4 RCO database for one decoder layer."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import tempfile
import sys
import threading
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RCO_SOURCE = PROJECT_ROOT / "vendor" / "RCO" / "src"
RUNTIME_MARKER = "GSQ_RCO_AUDIT_RUNTIME"


def _ensure_isolated_runtime() -> None:
    """Re-enter this script under the project's runtime without touching the caller shell."""
    if os.environ.get(RUNTIME_MARKER) == "1":
        return

    child_env = os.environ.copy()
    # runtime.sh sources current_run_log.sh; this prevents log truncation/redirection.
    child_env["GSQ_RCO_LOGGING_ACTIVE"] = "1"

    bootstrap = r'''
set -Eeuo pipefail
cd "$1"
source scripts/runtime.sh
export GSQ_RCO_AUDIT_RUNTIME=1
export PYTHONPATH="$PWD/vendor/RCO/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$AXOLOTL_PYTHON" scripts/audit_rco_layer.py --_runtime-ready "${@:2}"
'''
    command = [
        "bash",
        "--noprofile",
        "--norc",
        "-c",
        bootstrap,
        "gsq-rco-audit",
        str(PROJECT_ROOT),
        *sys.argv[1:],
    ]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=child_env, check=False)
    raise SystemExit(completed.returncode)


def parse_args() -> argparse.Namespace:
    model_path = Path(
        os.environ.get("MODEL", "/models/gemma-4-26B-A4B-it-SOMPOA-heresy")
    )
    save_dir = Path(
        os.environ.get("RCO_SAVE_DIR", "/server/models/gemma4-gsq-rco/rco")
    )
    default_database = save_dir / model_path.name / "4bit"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=default_database)
    parser.add_argument(
        "--report",
        type=Path,
        default=default_database / "rtn-fallback-report.json",
    )
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--audit-output", type=Path, default=None)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bitwidths", type=int, nargs="+", default=[3, 4, 5, 8])
    parser.add_argument("--expected-replay-samples", type=int, default=1)
    parser.add_argument(
        "--_runtime-ready",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()



class AuditProgress:
    """Render a compact progress bar without flooding the run log."""

    def __init__(self, total: int, interval_seconds: float = 5.0):
        self.total = total
        self.interval_seconds = interval_seconds
        self.started = time.monotonic()
        self.completed = 0
        self.current = "preparing"
        self.last_reported = 0
        self.lock = threading.Lock()
        self.output_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.finished = False
        self.owns_stream = False
        self.stream = self._open_progress_stream()
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.report_step = max(1, total // (64 if self.interactive else 20))
        self.terminal_width = self._terminal_width()

    def _open_progress_stream(self):
        """Prefer the controlling terminal so transient updates stay out of log files."""
        if sys.stdout.isatty():
            return sys.stdout
        try:
            stream = open("/dev/tty", "w", encoding="utf-8", buffering=1)
            if os.isatty(stream.fileno()):
                self.owns_stream = True
                return stream
            stream.close()
        except OSError:
            pass
        return sys.stdout

    def _terminal_width(self) -> int:
        try:
            return max(60, os.get_terminal_size(self.stream.fileno()).columns)
        except (AttributeError, OSError):
            return 120

    @staticmethod
    def _format_duration(seconds: float) -> str:
        value = max(0, int(seconds))
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def start(self) -> None:
        atexit.register(self._cleanup)
        self._emit()
        if self.interactive:
            self.thread.start()

    def set_current(self, description: str) -> None:
        with self.lock:
            self.current = description

    def advance(self) -> None:
        should_report = False
        with self.lock:
            self.completed += 1
            if (
                self.completed == self.total
                or self.completed - self.last_reported >= self.report_step
            ):
                self.last_reported = self.completed
                should_report = True
        if should_report:
            self._emit()

    def _render(self, completed: int, current: str) -> str:
        percentage = 100.0 * completed / self.total if self.total else 100.0
        elapsed_seconds = max(time.monotonic() - self.started, 0.001)
        rate = completed / elapsed_seconds
        remaining = (
            (self.total - completed) / rate
            if completed and rate > 0
            else 0.0
        )
        eta = self._format_duration(remaining) if completed else "--:--"
        elapsed = self._format_duration(elapsed_seconds)

        bar_width = 20
        filled = min(bar_width, int(bar_width * percentage / 100.0))
        bar = "█" * filled + "░" * (bar_width - filled)
        count = f"{completed:,}/{self.total:,}"
        timing = f"[{elapsed}<{eta}, {rate:.1f} pairs/s]"
        prefix = f"RCO audit: {percentage:5.1f}%|{bar}| {count} {timing} "
        available = max(0, self.terminal_width - len(prefix) - 1)
        if len(current) > available:
            current = current[: max(0, available - 1)] + "…"
        return prefix + current

    def _emit(self, final: bool = False) -> None:
        with self.lock:
            completed = self.completed
            current = self.current
        line = self._render(completed, current)

        with self.output_lock:
            if self.interactive:
                # Erase the entire previous line before drawing the next frame.
                self.stream.write("\r\x1b[2K" + line)
                if final:
                    self.stream.write("\n")
                self.stream.flush()
            else:
                # Non-interactive runs keep clean, readable, rate-limited log entries.
                print(f"[RCO AUDIT] {line}", file=self.stream, flush=True)

    def _heartbeat(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            self._emit()

    def finish(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join()
        with self.lock:
            self.current = "PASS"
        self._emit(final=True)
        self.finished = True

    def _cleanup(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join()
        if self.interactive and not self.finished:
            with self.output_lock:
                self.stream.write("\r\x1b[2K\n")
                self.stream.flush()
        if self.owns_stream:
            self.stream.close()


def main() -> int:
    _ensure_isolated_runtime()

    if not RCO_SOURCE.is_dir():
        raise SystemExit(
            f"RCO source checkout not found: {RCO_SOURCE}. Run the repository bootstrap first."
        )
    if str(RCO_SOURCE) not in sys.path:
        sys.path.insert(0, str(RCO_SOURCE))

    import torch

    args = parse_args()
    if args.experts < 1 or args.group_size < 1:
        raise SystemExit("experts and group-size must be positive.")
    if args.expected_replay_samples < 1:
        raise SystemExit("expected-replay-samples must be positive.")
    if not args.bitwidths or any(bits < 1 for bits in args.bitwidths):
        raise SystemExit("bitwidths must contain positive integers.")
    if not args.database.is_dir():
        raise SystemExit(f"RCO database directory does not exist: {args.database}")
    if not args.report.is_file():
        raise SystemExit(f"RTN fallback report does not exist: {args.report}")

    from quant.qparams import dequantize_from_qparams, load_qparams

    requested_device = os.environ.get("RCO_AUDIT_DEVICE", "auto").lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise SystemExit("RCO_AUDIT_DEVICE must be one of: auto, cpu, cuda.")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("RCO_AUDIT_DEVICE=cuda was requested, but no HIP/CUDA device is available.")
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda":
        print(
            f"[RCO AUDIT] compute_device=GPU name={torch.cuda.get_device_name(0)} "
            f"runtime={'HIP' if torch.version.hip else 'CUDA'}",
            flush=True,
        )
    else:
        print("[RCO AUDIT] compute_device=CPU", flush=True)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise SystemExit(f"RTN report status is not PASS: {report.get('status')!r}")
    if args.layer not in report.get("run_scope", {}).get("decoder_layers_replayed", []):
        raise SystemExit("The requested decoder layer is absent from the replay validation report.")

    replay_records = report.get("replay_validation", [])
    if len(replay_records) < args.expected_replay_samples:
        raise SystemExit(
            f"Expected at least {args.expected_replay_samples} replay records, "
            f"found {len(replay_records)}."
        )
    layer_replays = [item for item in replay_records if item.get("decoder_layer") == args.layer]
    if len(layer_replays) < args.expected_replay_samples:
        raise SystemExit(
            f"Expected at least {args.expected_replay_samples} replay records for layer "
            f"{args.layer}, found {len(layer_replays)}."
        )
    for replay in layer_replays:
        if replay.get("finite") is not True:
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

    total_pairs = args.experts * len(projections) * len(args.bitwidths)
    print(
        f"[RCO AUDIT] Starting read-only artifact validation: "
        f"layer={args.layer}, experts={args.experts}, "
        f"projections={len(projections)}, bitwidths={args.bitwidths}, "
        f"pairs={total_pairs}, database={args.database}",
        flush=True,
    )
    progress = AuditProgress(total_pairs)
    stage_seconds = {
        "candidate_load": 0.0,
        "qparams_load": 0.0,
        "device_transfer_and_validation": 0.0,
    }
    candidate_bytes = 0
    qparams_bytes = 0
    progress.start()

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
                progress.set_current(
                    f"L{args.layer} E{expert_id + 1:03d}/{args.experts} {projection} {bits}b"
                )
                candidate_path = layer_dir / f"{bits}.pth"
                qparams_path = layer_dir / f"{bits}_qparams.pt"
                if not candidate_path.is_file() or not qparams_path.is_file():
                    raise SystemExit(
                        f"Missing candidate or qparams for {module_name} at {bits} bits."
                    )

                progress.set_current(
                    f"CAND E{expert_id + 1:03d}/{args.experts} {projection} {bits}b"
                )
                candidate_bytes += candidate_path.stat().st_size
                stage_started = time.perf_counter()
                candidate = torch.load(
                    candidate_path, map_location="cpu", weights_only=True
                )
                stage_seconds["candidate_load"] += time.perf_counter() - stage_started

                progress.set_current(
                    f"QPARAM E{expert_id + 1:03d}/{args.experts} {projection} {bits}b"
                )
                qparams_bytes += qparams_path.stat().st_size
                stage_started = time.perf_counter()
                bundle = load_qparams(layer_dir, bits)
                stage_seconds["qparams_load"] += time.perf_counter() - stage_started

                if tuple(candidate.shape) != shape:
                    raise SystemExit(
                        f"Candidate shape mismatch for {module_name} {bits}-bit: "
                        f"{tuple(candidate.shape)} != {shape}"
                    )
                if tuple(bundle["qweight"].shape) != shape:
                    raise SystemExit(f"QParams weight shape mismatch: {module_name} {bits}-bit")
                expected_scales = (shape[0], shape[1] // args.group_size)
                if tuple(bundle["scales"].shape) != expected_scales:
                    raise SystemExit(
                        f"QParams scale shape mismatch: {module_name} {bits}-bit"
                    )
                if bundle.get("bits") != bits or bundle.get("group_size") != args.group_size:
                    raise SystemExit(f"QParams metadata mismatch: {module_name} {bits}-bit")
                if bundle.get("sym") is not True or bundle.get("perchannel") is not True:
                    raise SystemExit(f"Quantization mode mismatch: {module_name} {bits}-bit")
                if bundle.get("act_order") is not False:
                    raise SystemExit(f"Unexpected activation ordering: {module_name} {bits}-bit")

                progress.set_current(
                    f"CHECK E{expert_id + 1:03d}/{args.experts} {projection} {bits}b"
                )
                stage_started = time.perf_counter()
                candidate_check = candidate.to(device)
                bundle_check = dict(bundle)
                for tensor_name in ("qweight", "scales", "zeros"):
                    bundle_check[tensor_name] = bundle[tensor_name].to(device)
                reconstructed = dequantize_from_qparams(bundle_check)

                if not torch.isfinite(candidate_check).all():
                    raise SystemExit(f"Candidate contains NaN/Inf: {candidate_path}")
                if (
                    not torch.isfinite(bundle_check["scales"]).all()
                    or torch.any(bundle_check["scales"] <= 0)
                ):
                    raise SystemExit(f"Invalid scales: {qparams_path}")
                if not torch.isfinite(bundle_check["zeros"]).all():
                    raise SystemExit(f"Invalid zero points: {qparams_path}")
                min_code = int(bundle_check["qweight"].min().item())
                max_code = int(bundle_check["qweight"].max().item())
                if min_code < 0 or max_code > (1 << bits) - 1:
                    raise SystemExit(f"Quantized code outside {bits}-bit range: {qparams_path}")
                torch.testing.assert_close(
                    candidate_check, reconstructed, rtol=1e-5, atol=1e-6
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stage_seconds["device_transfer_and_validation"] += (
                    time.perf_counter() - stage_started
                )
                checked += 1
                progress.advance()

    progress.finish()

    total_elapsed = max(time.monotonic() - progress.started, 0.001)
    total_bytes = candidate_bytes + qparams_bytes
    load_seconds = stage_seconds["candidate_load"] + stage_seconds["qparams_load"]
    apparent_load_rate = (
        total_bytes / load_seconds / (1024 ** 2) if load_seconds > 0 else 0.0
    )
    print(
        f"[RCO AUDIT] storage: candidate={candidate_bytes / (1024 ** 3):.2f} GiB, "
        f"qparams={qparams_bytes / (1024 ** 3):.2f} GiB, "
        f"total={total_bytes / (1024 ** 3):.2f} GiB, "
        f"load+deserialize={load_seconds:.1f}s, "
        f"apparent_rate={apparent_load_rate:.1f} MiB/s",
        flush=True,
    )
    print(
        f"[RCO AUDIT] timing: candidate_load={stage_seconds['candidate_load']:.1f}s, "
        f"qparams_load={stage_seconds['qparams_load']:.1f}s, "
        f"{device.type}_transfer+reconstruction+checks="
        f"{stage_seconds['device_transfer_and_validation']:.1f}s, "
        f"total={total_elapsed:.1f}s",
        flush=True,
    )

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
        raise SystemExit(
            f"RTN report contains modules outside the audited layer: {sorted(unexpected)[:5]}"
        )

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
        "replay_records": len(replay_records),
        "database": str(args.database),
        "report": str(args.report),
        "algorithm": report.get("algorithm", "RCO FastOBQ"),
        "input_mode": report.get("input_mode", "original-model"),
        "gsq_run_id": report.get("gsq_run_id"),
        "quality_comparison": report.get("quality_comparison"),
    }
    audit_output = args.audit_output or (
        args.database / "audit" / f"layer-{args.layer:03d}.json"
    )
    audit_output = audit_output.expanduser().resolve()
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{audit_output.name}.",
        suffix=".tmp",
        dir=str(audit_output.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, audit_output)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

    print(f"[RCO AUDIT] PASS report={audit_output}", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
