#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL")}"
MODE="${MODE:-GSQ_RCO}"

usage() {
  cat <<'EOF'
Usage: MODE=GSQ_RCO|GSQ|RCO ./audit.sh

Read-only artifact verification. No quantization, search, build, or export is run.
EOF
}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
if (($#)); then echo "audit.sh takes MODE through the environment only." >&2; usage >&2; exit 2; fi
case "$MODE" in
  GSQ_RCO|GSQ|RCO) ;;
  *) echo "MODE must be GSQ_RCO, GSQ, or RCO; got: $MODE" >&2; exit 2 ;;
esac
[[ -d "$MODEL" && -s "$MODEL/config.json" ]] || {
  echo "Model directory or config.json not found: $MODEL" >&2
  exit 2
}

export MODEL MODEL_NAME MODE
export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export RCO_SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco}"

source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

NUM_LAYERS="$(python - "$MODEL/config.json" <<'PY'
import json
import sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
text_config = config.get("text_config") or config
layers = text_config.get("num_hidden_layers")
if not isinstance(layers, int) or layers < 1:
    raise SystemExit("Cannot determine num_hidden_layers from model config.")
print(layers)
PY
)"

GSQ_RUN_ID="${GSQ_RUN_ID:-}"
GSQ_RUN_DIR="${GSQ_RUN_DIR:-}"
if [[ "$MODE" == "GSQ" || "$MODE" == "GSQ_RCO" ]]; then
  if [[ -z "$GSQ_RUN_DIR" ]]; then
    if [[ -n "$GSQ_RUN_ID" ]]; then
      GSQ_RUN_DIR="$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID"
    else
      GSQ_RUN_DIR="$(python - "$GSQ_CHECKPOINT_DIR" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
expected = int(sys.argv[2]) - 1
runs = []
for path in root.glob("*/progress.json") if root.is_dir() else []:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if int(data.get("last_completed_layer", -1)) == expected:
        runs.append((path.stat().st_mtime, path.parent))
if not runs:
    raise SystemExit(f"No complete GSQ run found under {root}")
print(max(runs, key=lambda value: value[0])[1])
PY
)"
      GSQ_RUN_ID="$(basename "$GSQ_RUN_DIR")"
    fi
  fi
  [[ -s "$GSQ_RUN_DIR/progress.json" ]] || {
    echo "Missing GSQ progress file: $GSQ_RUN_DIR/progress.json" >&2
    exit 2
  }
  python - "$GSQ_RUN_DIR/progress.json" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2]) - 1
actual = int(data.get("last_completed_layer", -1))
if actual != expected:
    raise SystemExit(f"GSQ is incomplete: last_completed_layer={actual}, expected={expected}.")
PY
  export GSQ_RUN_ID GSQ_RUN_DIR
fi

if [[ "$RCO_SAVE_DIR" == "/server/models/gemma4-gsq-rco/rco" && -n "$GSQ_RUN_ID" ]]; then
  candidate="$RCO_SAVE_DIR/$GSQ_RUN_ID"
  if [[ -s "$candidate/$MODEL_NAME/${RCO_CALIBRATION_BITWIDTH:-4}bit/rtn-fallback-report.json" ]]; then
    RCO_SAVE_DIR="$candidate"
    export RCO_SAVE_DIR
  fi
fi

AUDIT_REPORT="${AUDIT_REPORT:-$GSQ_RUNTIME/audit/$MODEL_NAME/summary-${MODE}.json}"
mkdir -p "$(dirname "$AUDIT_REPORT")"

audit_gsq() {
  echo "[AUDIT GSQ] run=$GSQ_RUN_ID layers=$NUM_LAYERS"
  local started=$SECONDS
  local layer report
  for ((layer=0; layer<NUM_LAYERS; layer++)); do
    report="$GSQ_RUN_DIR/audit/layer-$(printf '%03d' "$layer").json"
    local reuse=0
    if [[ -s "$report" ]] && python - "$report" "$GSQ_RUN_DIR" "$layer" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
run_dir = Path(sys.argv[2]).resolve()
layer = int(sys.argv[3])
try:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    valid = (
        report.get("status") == "PASS"
        and report.get("algorithm") == "GSQ"
        and Path(report.get("run_dir", "")).resolve() == run_dir
        and int(report.get("decoder_layer", -1)) == layer
        and int(report.get("experts", 0)) == 128
        and int(report.get("group_size", 0)) == 64
        and int(report.get("bitwidth", 0)) == 4
        and isinstance(report.get("source_sha256"), dict)
    )
    if valid:
        for name, expected in report["source_sha256"].items():
            digest = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
            if digest != expected:
                valid = False
                break
except (OSError, ValueError, TypeError, KeyError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
    then
      reuse=1
    fi

    if [[ "$reuse" == "1" ]]; then
      printf '[AUDIT GSQ] layer=%d/%d REUSE verified report\n' "$((layer + 1))" "$NUM_LAYERS"
    else
      printf '[AUDIT GSQ] layer=%d/%d START\n' "$((layer + 1))" "$NUM_LAYERS"
      python "$ROOT/scripts/audit_gsq_layer.py" \
        --run-dir "$GSQ_RUN_DIR" --layer "$layer" \
        --experts 128 --group-size 64 --bits 4 --report "$report"
    fi

    local elapsed=$((SECONDS - started))
    local completed=$((layer + 1))
    local average=$((elapsed / completed))
    local remaining=$((average * (NUM_LAYERS - completed)))
    printf '[AUDIT GSQ] %d/%d PASS | elapsed=%02d:%02d:%02d ETA~%02d:%02d:%02d\n' \
      "$completed" "$NUM_LAYERS" \
      "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))" \
      "$((remaining / 3600))" "$(((remaining % 3600) / 60))" "$((remaining % 60))"
  done
}

audit_rco() {
  local calibration_bitwidth="${RCO_CALIBRATION_BITWIDTH:-4}"
  local group_size="${RCO_GROUP_SIZE:-64}"
  local database="$RCO_SAVE_DIR/$MODEL_NAME/${calibration_bitwidth}bit"
  local bitwidth_csv="${RCO_BITWIDTHS:-3,4,5,8}"
  local -a bitwidths=()
  IFS=',' read -r -a bitwidths <<< "$bitwidth_csv"
  if ((${#bitwidths[@]} == 0)); then
    echo "RCO_BITWIDTHS must contain at least one bitwidth." >&2
    return 2
  fi
  local rtn_report="$database/rtn-fallback-report.json"
  [[ -s "$rtn_report" ]] || {
    echo "RCO report not found: $rtn_report" >&2
    return 2
  }
  python - "$rtn_report" "$NUM_LAYERS" "$MODE" "$GSQ_RUN_ID" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
layers = int(sys.argv[2])
mode = sys.argv[3]
run_id = sys.argv[4]
expected = list(range(layers))
actual = sorted(report.get("run_scope", {}).get("decoder_layers_replayed", []))
if report.get("status") != "PASS":
    raise SystemExit(f"RCO report status is not PASS: {report.get('status')!r}")
if actual != expected:
    raise SystemExit(f"RCO replay scope mismatch: actual={actual}, expected={expected}")
if mode == "GSQ_RCO":
    input_mode = report.get("input_mode")
    if report.get("gsq_run_id") != run_id:
        raise SystemExit("RCO report references a different GSQ run.")
    if input_mode == "GSQ-inline":
        provenance = report.get("gsq_inline") or {}
        if provenance.get("run_id") != run_id:
            raise SystemExit("Inline RCO report is missing the matching GSQ run provenance.")
        if provenance.get("layerwise") is not True:
            raise SystemExit("RCO report does not confirm layerwise GSQ integration.")
        if not provenance.get("checkpoint_dir"):
            raise SystemExit("Inline RCO report is missing the GSQ checkpoint directory.")
    elif input_mode == "GSQ-seeded":
        quality = report.get("quality_comparison_by_layer", [])
        ids = [int(item.get("decoder_layer", -1)) for item in quality]
        if ids != expected:
            raise SystemExit(f"Per-layer GSQ/RCO quality records are incomplete: {ids}")
        for item in quality:
            gsq = item.get("gsq_vs_fp32", {})
            hybrid = item.get("gsq_rco_vs_fp32", {})
            if gsq.get("relative_l2") is None or hybrid.get("relative_l2") is None:
                raise SystemExit(f"Missing quality metric in layer {item.get('decoder_layer')}")
    else:
        raise SystemExit(f"Unsupported GSQ/RCO input mode: {input_mode!r}")
PY

  mapfile -t EXPERT_LAYERS < <(python - "$rtn_report" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
layer_count = int(sys.argv[2])
layers = report.get("run_scope", {}).get("expert_layers")
if layers is None:
    layers = list(range(layer_count))
normalized = sorted({int(layer) for layer in layers})
if any(layer < 0 or layer >= layer_count for layer in normalized):
    raise SystemExit(f"RCO report contains invalid expert layer indices: {normalized}")
for layer in normalized:
    print(layer)
PY
)
  if (("${#EXPERT_LAYERS[@]}" == 0)); then
    echo "RCO report contains no expert-bearing decoder layers." >&2
    return 2
  fi

  local expert_layer_count=${#EXPERT_LAYERS[@]}
  echo "[AUDIT RCO] database=$database expert_layers=$expert_layer_count replay_layers=$NUM_LAYERS"
  local started=$SECONDS
  local layer report
  for layer in "${EXPERT_LAYERS[@]}"; do
    report="$database/audit/layer-$(printf '%03d' "$layer").json"
    printf '[AUDIT RCO] layer=%d/%d START\n' "$((layer + 1))" "$NUM_LAYERS"
    python "$ROOT/scripts/audit_rco_layer.py" \
      --database "$database" --report "$rtn_report" --layer "$layer" \
      --experts 128 --group-size "$group_size" --bitwidths "${bitwidths[@]}" --audit-output "$report"

    local elapsed=$((SECONDS - started))
    local completed=$((++AUDITED_EXPERT_LAYERS))
    local average=$((elapsed / completed))
    local remaining=$((average * (expert_layer_count - completed)))
    printf '[AUDIT RCO] %d/%d PASS | elapsed=%02d:%02d:%02d ETA~%02d:%02d:%02d\n' \
      "$completed" "$expert_layer_count" \
      "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))" \
      "$((remaining / 3600))" "$(((remaining % 3600) / 60))" "$((remaining % 60))"
  done
}

case "$MODE" in
  GSQ) audit_gsq ;;
  RCO) audit_rco ;;
  GSQ_RCO) audit_gsq; audit_rco ;;
esac

python - "$AUDIT_REPORT" "$MODE" "$MODEL" "$NUM_LAYERS" "$GSQ_RUN_ID" \
  "$GSQ_RUN_DIR" "$RCO_SAVE_DIR/$MODEL_NAME/${RCO_CALIBRATION_BITWIDTH:-4}bit" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path, mode, model, layers, gsq_run_id, gsq_dir, rco_dir = sys.argv[1:]
quality = []
if mode == "GSQ_RCO":
    rtn_path = Path(rco_dir) / "rtn-fallback-report.json"
    rtn = json.loads(rtn_path.read_text(encoding="utf-8"))
    quality = rtn.get("quality_comparison_by_layer", [])
    improved = sum(
        1 for item in quality
        if bool(item.get("quality_interpretation", {}).get("gsq_rco_closer_to_fp32"))
    )
    regressed = len(quality) - improved
else:
    improved = None
    regressed = None

summary = {
    "schema_version": 1,
    "status": "PASS",
    "mode": mode,
    "model": model,
    "decoder_layers": int(layers),
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "gsq": (
        {"run_id": gsq_run_id, "run_dir": gsq_dir, "layer_reports": int(layers)}
        if mode in {"GSQ", "GSQ_RCO"} else None
    ),
    "rco": (
        {"database": rco_dir, "layer_reports": int(layers)}
        if mode in {"RCO", "GSQ_RCO"} else None
    ),
    "quality_evaluation": (
        {
            "scope": "per-decoder-block output reconstruction against the original model",
            "layers_with_lower_relative_l2_than_gsq": improved,
            "layers_without_improvement": regressed,
            "records": quality,
            "not_end_to_end_perplexity": True,
        }
        if mode == "GSQ_RCO" and quality else None
    ),
    "pipeline_input_mode": (
        json.loads((Path(rco_dir) / "rtn-fallback-report.json").read_text(encoding="utf-8")).get("input_mode")
        if mode == "GSQ_RCO" else None
    ),
    "audit_scope": "read-only artifact integrity, qparams reconstruction, and replay validation",
}
target = Path(path)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"[AUDIT] PASS mode={mode} report={target}")
PY

export AUDIT_REPORT
printf '\n[AUDIT] Completed read-only audit: %s\n' "$AUDIT_REPORT"
