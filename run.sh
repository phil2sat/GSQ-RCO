#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
GSQ_DTYPE="${GSQ_DTYPE:-bf16}"
GGUF_TARGET_SIZE="${GGUF_TARGET_SIZE:-13750MiB}"
DO_AUDIT=1
RESUME=0
REUSE_GSQ=0
FORCE=0
AUDIT_ONLY=0
GSQ_RUN_ID="${GSQ_RUN_ID:-}"

usage() {
  cat <<'EOF'
Usage: ./run.sh [options]

One-model pipeline:
  GSQ -> full-model GSQ-to-RCO input -> RCO FastOBQ -> RCO Search
      -> RCO Build -> one final size-targeted GGUF -> read-only audit.

Options:
  --model PATH           Source Gemma 4 model directory.
  --dtype fp32|bf16      GSQ precision (default: bf16).
  --target-size SIZE     Final GGUF budget (default: 13750MiB).
  --resume               Resume both GSQ and RCO from their own checkpoints.
  --reuse-gsq            Reuse a completed GSQ run and continue with RCO.
  --gsq-run-id ID        Select a GSQ run (requires --reuse-gsq or --resume).
  --force                Start RCO fresh and replace the RCO build and final GGUF.
  --no-audit             Skip the final all-stage audit (GSQ source checks remain required).
  --audit-only           Run only audit.sh (MODE defaults to GSQ_RCO).
  -h, --help             Show this help.

Environment overrides:
  RCO_CALIBRATION_TOKENS, RCO_SEQUENCE_LENGTH, RCO_SEARCH_STEPS,
  RCO_SEARCH_SAMPLES, RCO_TARGET_AVG_BITS, RCO_GPU_MEMORY_GB,
  RCO_CPU_MEMORY_GB, RCO_CALIBRATION_BATCH_SIZE, IMATRIX_FILE,
  GGUF_TENSOR_TYPE_FILE, GSQ_CONFIG, GSQ_RUNTIME, RCO_SAVE_DIR,
  RCO_GSQ_INPUT_DIR, RCO_BUILD_DIR, GGUF_OUTPUT.
EOF
}

while (($#)); do
  case "$1" in
    --model) [[ $# -ge 2 ]] || { echo "--model requires a path." >&2; exit 2; }; MODEL="$2"; shift ;;
    --dtype) [[ $# -ge 2 ]] || { echo "--dtype requires a value." >&2; exit 2; }; GSQ_DTYPE="$2"; shift ;;
    --target-size) [[ $# -ge 2 ]] || { echo "--target-size requires a value." >&2; exit 2; }; GGUF_TARGET_SIZE="$2"; shift ;;
    --resume) RESUME=1 ;;
    --reuse-gsq) REUSE_GSQ=1 ;;
    --gsq-run-id) [[ $# -ge 2 ]] || { echo "--gsq-run-id requires an ID." >&2; exit 2; }; GSQ_RUN_ID="$2"; shift ;;
    --force) FORCE=1 ;;
    --no-audit) DO_AUDIT=0 ;;
    --audit-only) AUDIT_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ "$GSQ_DTYPE" != "fp32" && "$GSQ_DTYPE" != "bf16" && "$GSQ_DTYPE" != "fp16" ]]; then
  echo "GSQ dtype must be fp32, bf16, or fp16; got: $GSQ_DTYPE" >&2
  exit 2
fi
if [[ "$RESUME" == "1" && "$FORCE" == "1" ]]; then echo "--resume and --force are mutually exclusive." >&2; exit 2; fi
if [[ -n "$GSQ_RUN_ID" && "$REUSE_GSQ" != "1" && "$RESUME" != "1" ]]; then
  echo "--gsq-run-id requires --reuse-gsq or --resume." >&2
  exit 2
fi
if [[ ! -d "$MODEL" || ! -s "$MODEL/config.json" ]]; then
  echo "Model directory or config.json not found: $MODEL" >&2
  exit 2
fi

export MODEL GSQ_DTYPE GGUF_TARGET_SIZE
if [[ -n "$GSQ_RUN_ID" ]]; then export GSQ_RUN_ID; fi
unset GSQ_MAX_LAYERS RCO_MAX_LAYERS
MODEL_NAME="$(basename "$MODEL")"
export MODEL_NAME

if [[ "$AUDIT_ONLY" == "1" ]]; then exec bash "$ROOT/audit.sh"; fi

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
    raise SystemExit("Cannot read a positive num_hidden_layers value from model config.")
print(layers)
PY
)"

export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export GSQ_LOG_DIR="${GSQ_LOG_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/logs}"
export GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/models/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"

if [[ "$REUSE_GSQ" == "1" || "$RESUME" == "1" ]]; then export GSQ_RESUME=1; else export GSQ_RESUME=0; fi
if [[ "$RESUME" == "1" ]]; then export RCO_RESUME=1 FORCE=0; else export RCO_RESUME=0 FORCE="$FORCE"; fi

if [[ -z "$GSQ_RUN_ID" && "$REUSE_GSQ" == "1" ]]; then
  GSQ_RUN_ID="$(python - "$GSQ_CHECKPOINT_DIR" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
expected = int(sys.argv[2]) - 1
runs = []
for path in root.glob("*/progress.json") if root.is_dir() else []:
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if int(item.get("last_completed_layer", -1)) == expected:
        runs.append((path.stat().st_mtime, path.parent.name))
if not runs:
    raise SystemExit(f"No complete GSQ run found under {root}")
print(max(runs)[1])
PY
)"
fi
STAGE_COUNT=7
if [[ "$DO_AUDIT" == "1" ]]; then STAGE_COUNT=$((STAGE_COUNT + 1)); fi
if [[ "$REUSE_GSQ" == "1" ]]; then STAGE_COUNT=$((STAGE_COUNT - 1)); fi
STAGE_INDEX=0
run_stage() {
  local name="$1"; shift
  STAGE_INDEX=$((STAGE_INDEX + 1))
  local started=$SECONDS
  printf '\n[%s] STAGE %d/%d START: %s\n' "$(date --iso-8601=seconds)" "$STAGE_INDEX" "$STAGE_COUNT" "$name"
  "$@"
  local elapsed=$((SECONDS - started))
  printf '[%s] STAGE %d/%d PASS: %s | elapsed=%02d:%02d:%02d\n' \
    "$(date --iso-8601=seconds)" "$STAGE_INDEX" "$STAGE_COUNT" "$name" \
    "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
}

if [[ "$REUSE_GSQ" != "1" ]]; then
  run_stage "GSQ quantization" bash "$ROOT/scripts/run_gsq.sh"
fi

if [[ -z "$GSQ_RUN_ID" ]]; then
  GSQ_RUN_ID="$(python - "$GSQ_CHECKPOINT_DIR" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
required = int(sys.argv[2]) - 1
runs = []
for path in root.glob("*/progress.json") if root.is_dir() else []:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if int(data.get("last_completed_layer", -1)) == required:
        runs.append((path.stat().st_mtime, path.parent.name))
if not runs:
    raise SystemExit(f"No complete GSQ run found under {root}")
print(max(runs)[1])
PY
)"
fi
GSQ_RUN_DIR="$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID"
[[ -s "$GSQ_RUN_DIR/progress.json" ]] || { echo "Missing GSQ progress: $GSQ_RUN_DIR/progress.json" >&2; exit 2; }
python - "$GSQ_RUN_DIR/progress.json" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2]) - 1
actual = int(data.get("last_completed_layer", -1))
if actual != expected:
    raise SystemExit(
        f"GSQ is incomplete: last_completed_layer={actual}, expected={expected}. "
        "RCO will not start and no final model will be exported."
    )
PY
export GSQ_RUN_ID GSQ_RUN_DIR
printf '[GSQ] complete_run=%s completed_layers=%d/%d\n' "$GSQ_RUN_ID" "$NUM_LAYERS" "$NUM_LAYERS"

run_stage "GSQ source audit" env MODE=GSQ MODEL="$MODEL" \
  GSQ_RUN_ID="$GSQ_RUN_ID" GSQ_RUN_DIR="$GSQ_RUN_DIR" bash "$ROOT/audit.sh"

RCO_INPUT_MODEL="${RCO_GSQ_INPUT_DIR:-$GSQ_RUNTIME/gsq-rco-input/$MODEL_NAME/$GSQ_RUN_ID}"
RCO_SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco/$GSQ_RUN_ID}"
RCO_SEARCH_DIR="${RCO_SEARCH_DIR:-/server/models/gemma4-gsq-rco/rco-search/$MODEL_NAME/$GSQ_RUN_ID}"
RCO_SEARCH_OFFLOAD_DIR="${RCO_SEARCH_OFFLOAD_DIR:-/models/gemma4-gsq-rco/rco-search-offload/$MODEL_NAME/$GSQ_RUN_ID}"
RCO_BUILD_DIR="${RCO_BUILD_DIR:-/server/models/gemma4-gsq-rco/rco-build/$MODEL_NAME/$GSQ_RUN_ID}"
GGUF_OUTPUT_DIR="${GGUF_OUTPUT_DIR:-/server/models/gemma4-gsq-rco/gguf-work/$MODEL_NAME/$GSQ_RUN_ID}"
GGUF_OUTPUT="${GGUF_OUTPUT:-/server/models/gemma4-gsq-rco/gemma4-a4b-gsq-rco-${GGUF_TARGET_SIZE}.gguf}"
export RCO_INPUT_MODEL RCO_GSQ_INPUT=1 RCO_GSQ_BASE_MODEL="$MODEL" RCO_GSQ_RUN_ID="$GSQ_RUN_ID"
export RCO_SAVE_DIR RCO_SEARCH_DIR RCO_SEARCH_OFFLOAD_DIR RCO_BUILD_DIR
export GGUF_OUTPUT_DIR GGUF_OUTPUT

run_stage "Full-model GSQ to RCO checkpoint" \
  python "$ROOT/integration/gsq_rco_bridge.py" \
    --base-model "$MODEL" --gsq-run-dir "$GSQ_RUN_DIR" \
    --audit-dir "$GSQ_RUN_DIR/audit" --output-dir "$RCO_INPUT_MODEL" \
    --num-layers "$NUM_LAYERS" --experts 128 --group-size 64 --bits 4

[[ -s "$RCO_INPUT_MODEL/gsq-rco-input.json" && -s "$RCO_INPUT_MODEL/model.safetensors.index.json" ]] || {
  echo "Full-model GSQ/RCO input checkpoint is missing or incomplete: $RCO_INPUT_MODEL" >&2
  exit 1
}

run_stage "RCO FastOBQ candidate generation" bash "$ROOT/scripts/run_rco_quantize.sh"
run_stage "RCO exact-budget search" bash "$ROOT/scripts/run_rco_search.sh"
if [[ -s "$RCO_BUILD_DIR/config.json" && -s "$RCO_BUILD_DIR/model.safetensors.index.json" && "$RCO_RESUME" == "1" ]]; then
  echo "[RCO BUILD] Reusing existing indexed output checkpoint: $RCO_BUILD_DIR"
else
  run_stage "RCO checkpoint materialization" bash "$ROOT/scripts/run_rco_build.sh"
fi

[[ -s "$RCO_BUILD_DIR/config.json" && -s "$RCO_BUILD_DIR/model.safetensors.index.json" ]] || {
  echo "RCO Build did not produce a complete indexed model: $RCO_BUILD_DIR" >&2
  exit 1
}

run_stage "Final GGUF conversion and size-target quantization" env \
  GGUF_MODEL_DIR="$RCO_BUILD_DIR" GGUF_OUTPUT="$GGUF_OUTPUT" \
  bash "$ROOT/scripts/run_gguf_export.sh"

[[ -s "$GGUF_OUTPUT" ]] || { echo "Final GGUF was not produced: $GGUF_OUTPUT" >&2; exit 1; }

if [[ "$DO_AUDIT" == "1" ]]; then
  run_stage "Final GSQ/RCO artifact audit" env MODE=GSQ_RCO \
    MODEL="$MODEL" GSQ_RUN_ID="$GSQ_RUN_ID" GSQ_RUN_DIR="$GSQ_RUN_DIR" \
    RCO_SAVE_DIR="$RCO_SAVE_DIR" AUDIT_REPORT="$GSQ_RUNTIME/audit/$MODEL_NAME/summary-GSQ_RCO.json" \
    bash "$ROOT/audit.sh"
fi

printf '\n=== COMPLETE: ONE MODEL / ONE GGUF ===\n'
printf 'Source model: %s\nGSQ run: %s\nRCO input checkpoint: %s\n' "$MODEL" "$GSQ_RUN_DIR" "$RCO_INPUT_MODEL"
printf 'RCO database: %s/%s/4bit\nRCO checkpoint: %s\n' "$RCO_SAVE_DIR" "$MODEL_NAME" "$RCO_BUILD_DIR"
printf 'Final GGUF: %s\n' "$GGUF_OUTPUT"
du -h "$GGUF_OUTPUT"
if [[ "$DO_AUDIT" == "1" ]]; then printf 'Audit report: %s\n' "$GSQ_RUNTIME/audit/$MODEL_NAME/summary-GSQ_RCO.json"; fi
