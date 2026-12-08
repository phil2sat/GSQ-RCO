#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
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

Integrated one-model pipeline:
  GSQ layer quantization -> RCO FastOBQ on the same resident layer
  -> global RCO Search -> RCO Build -> final size-targeted GGUF -> audit.

The RCO C4 activation stream is independent from GSQ calibration. RCO
propagates its own 4-bit replay activations through every layer while the GSQ
model remains unchanged for its train, validation, and GPTQ activation flow.

Options:
  --model PATH           Source Gemma 4 A4B model directory.
  --dtype bf16|fp32      GSQ precision (default: bf16; FP16 is disabled).
  --target-size SIZE     Final GGUF budget (default: 13750MiB).
  --resume               Resume a partial GSQ run and its inline RCO artifacts.
  --reuse-gsq            Replay a completed GSQ run to create or repair RCO artifacts.
  --gsq-run-id ID        Select a GSQ run (requires --reuse-gsq or --resume).
  --force                Rebuild RCO artifacts, Search, Build, and GGUF for this run.
  --no-audit             Skip the final all-stage audit (GSQ source audit remains required).
  --audit-only           Run only audit.sh (MODE defaults to GSQ_RCO).
  -h, --help             Show this help.

Environment overrides:
  RCO_CALIBRATION_DATA, RCO_CALIBRATION_TOKENS, RCO_SEQUENCE_LENGTH,
  RCO_CALIBRATION_BATCH_SIZE, RCO_BITWIDTHS, RCO_CALIBRATION_BITWIDTH,
  RCO_REL_DAMP, RCO_BLOCK_SIZE, RCO_GROUP_SIZE, RCO_TARGET_AVG_BITS,
  RCO_SEARCH_STEPS, RCO_SEARCH_SAMPLES, RCO_GPU_MEMORY_GB, RCO_CPU_MEMORY_GB,
  IMATRIX_FILE, GGUF_TENSOR_TYPE_FILE, GSQ_CONFIG, GSQ_RUNTIME, RCO_ROOT,
  RCO_SAVE_DIR, RCO_GSQ_INPUT_DIR, RCO_SEARCH_DIR, RCO_BUILD_DIR,
  GGUF_OUTPUT, CLEAN_GSQ_RCO_INPUT.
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

GSQ_DTYPE="$(printf '%s' "$GSQ_DTYPE" | tr '[:upper:]' '[:lower:]')"
case "$GSQ_DTYPE" in
  bf16|bfloat16) GSQ_DTYPE=bf16 ;;
  fp32|float32) GSQ_DTYPE=fp32 ;;
  fp16|float16)
    echo "FP16 is disabled for this pipeline; use bf16 or fp32." >&2
    exit 2
    ;;
  *)
    echo "GSQ dtype must be bf16 or fp32; got: $GSQ_DTYPE" >&2
    exit 2
    ;;
esac
if [[ "$RESUME" == "1" && "$FORCE" == "1" ]]; then
  echo "--resume and --force are mutually exclusive." >&2
  exit 2
fi
if [[ -n "$GSQ_RUN_ID" && "$REUSE_GSQ" != "1" && "$RESUME" != "1" && "$AUDIT_ONLY" != "1" ]]; then
  echo "--gsq-run-id requires --reuse-gsq, --resume, or --audit-only." >&2
  exit 2
fi
if [[ "$MODEL" != /* ]]; then
  MODEL="$(cd "$(dirname "$MODEL")" && pwd -P)/$(basename "$MODEL")"
fi
if [[ ! -d "$MODEL" || ! -s "$MODEL/config.json" ]]; then
  echo "Model directory or config.json not found: $MODEL" >&2
  exit 2
fi

MODEL_NAME="$(basename "$MODEL")"
export MODEL MODEL_NAME GSQ_DTYPE GGUF_TARGET_SIZE
if [[ -n "$GSQ_RUN_ID" ]]; then export GSQ_RUN_ID; fi
unset GSQ_MAX_LAYERS RCO_MAX_LAYERS

if [[ "$AUDIT_ONLY" == "1" ]]; then
  exec bash "$ROOT/audit.sh"
fi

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

export GSQ_RCO_ROOT="$ROOT"
export RCO_ROOT="${RCO_ROOT:-$ROOT/vendor/RCO}"
export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export GSQ_LOG_DIR="${GSQ_LOG_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/logs}"
export GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/models/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"

if [[ "$REUSE_GSQ" == "1" || "$RESUME" == "1" ]]; then
  GSQ_RESUME=1
else
  GSQ_RESUME=0
fi
if [[ "$FORCE" == "1" ]]; then
  RCO_RESUME=0
elif [[ "$REUSE_GSQ" == "1" || "$RESUME" == "1" ]]; then
  RCO_RESUME=1
else
  RCO_RESUME=0
fi
export GSQ_RESUME RCO_RESUME FORCE

if [[ "$REUSE_GSQ" == "1" && -z "$GSQ_RUN_ID" ]]; then
  GSQ_RUN_ID="$(python - "$GSQ_CHECKPOINT_DIR" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = int(sys.argv[2]) - 1
runs = []
for progress_path in root.glob("*/progress.json") if root.is_dir() else []:
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if int(data.get("last_completed_layer", -1)) == expected:
        runs.append((progress_path.stat().st_mtime, progress_path.parent.name))
if not runs:
    raise SystemExit(f"No complete GSQ run found under {root}")
print(max(runs)[1])
PY
)"
elif [[ "$RESUME" == "1" && -z "$GSQ_RUN_ID" ]]; then
  GSQ_RUN_ID="$(python - "$GSQ_CHECKPOINT_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = []
for progress_path in root.glob("*/progress.json") if root.is_dir() else []:
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    runs.append((progress_path.stat().st_mtime, progress_path.parent.name))
if not runs:
    raise SystemExit(f"No resumable GSQ run found under {root}")
print(max(runs)[1])
PY
)"
elif [[ -z "$GSQ_RUN_ID" ]]; then
  GSQ_RUN_ID="$(date '+%Y%m%d-%H%M%S')_$(python -c 'import uuid; print(uuid.uuid4().hex[:6])')"
fi

if [[ ! "$GSQ_RUN_ID" =~ ^[A-Za-z0-9._-]+$ || "$GSQ_RUN_ID" == "." || "$GSQ_RUN_ID" == ".." ]]; then
  echo "Invalid GSQ run ID: $GSQ_RUN_ID" >&2
  exit 2
fi
export GSQ_RUN_ID
export GSQ_RUN_DIR="$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID"
if [[ "$GSQ_RESUME" == "1" && ! -s "$GSQ_RUN_DIR/progress.json" ]]; then
  echo "Cannot resume GSQ run without progress.json: $GSQ_RUN_DIR" >&2
  exit 2
fi
if [[ "$GSQ_RESUME" == "0" && -e "$GSQ_RUN_DIR" ]]; then
  echo "Fresh GSQ run directory already exists: $GSQ_RUN_DIR" >&2
  echo "Use --resume/--reuse-gsq or choose a new GSQ_RUN_ID." >&2
  exit 2
fi
if [[ "$REUSE_GSQ" == "1" ]]; then
  python - "$GSQ_RUN_DIR/progress.json" "$NUM_LAYERS" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2]) - 1
actual = int(data.get("last_completed_layer", -1))
if actual != expected:
    raise SystemExit(f"--reuse-gsq requires a complete GSQ run: {actual} != {expected}.")
PY
fi

export RCO_INLINE_GSQ=1
export RCO_EXPERTS_ONLY=1
export RCO_GSQ_RUN_ID="$GSQ_RUN_ID"
export RCO_GSQ_BASE_MODEL="$MODEL"
export RCO_CALIBRATION_DATA="${RCO_CALIBRATION_DATA:-c4}"
export RCO_CALIBRATION_TOKENS="${RCO_CALIBRATION_TOKENS:-32768}"
export RCO_SEQUENCE_LENGTH="${RCO_SEQUENCE_LENGTH:-512}"
export RCO_CALIBRATION_BATCH_SIZE="${RCO_CALIBRATION_BATCH_SIZE:-8}"
export RCO_BITWIDTHS="${RCO_BITWIDTHS:-3,4,5,8}"
export RCO_CALIBRATION_BITWIDTH="${RCO_CALIBRATION_BITWIDTH:-4}"
export RCO_REL_DAMP="${RCO_REL_DAMP:-0.01}"
export RCO_BLOCK_SIZE="${RCO_BLOCK_SIZE:-128}"
export RCO_GROUP_SIZE="${RCO_GROUP_SIZE:-64}"
export GSQ_ASYNC_SAVE_MAX_GIB="${GSQ_ASYNC_SAVE_MAX_GIB:-8}"
export RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB="${RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB:-8}"
unset RCO_GSQ_INPUT

export RCO_SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco/$GSQ_RUN_ID}"
export RCO_SEARCH_DIR="${RCO_SEARCH_DIR:-/server/models/gemma4-gsq-rco/rco-search/$MODEL_NAME/$GSQ_RUN_ID}"
export RCO_SEARCH_OFFLOAD_DIR="${RCO_SEARCH_OFFLOAD_DIR:-/models/gemma4-gsq-rco/rco-search-offload/$MODEL_NAME/$GSQ_RUN_ID}"
export RCO_BUILD_DIR="${RCO_BUILD_DIR:-/server/models/gemma4-gsq-rco/rco-build/$MODEL_NAME/$GSQ_RUN_ID}"
export GGUF_OUTPUT_DIR="${GGUF_OUTPUT_DIR:-/server/models/gemma4-gsq-rco/gguf-work/$MODEL_NAME/$GSQ_RUN_ID}"
export GGUF_OUTPUT="${GGUF_OUTPUT:-/server/models/gemma4-gsq-rco/gemma4-a4b-gsq-rco-$GSQ_RUN_ID-$GGUF_TARGET_SIZE.gguf}"

if [[ -n "${RCO_GSQ_INPUT_DIR:-}" ]]; then
  export RCO_INPUT_MODEL="$RCO_GSQ_INPUT_DIR"
  CLEAN_GSQ_RCO_INPUT="${CLEAN_GSQ_RCO_INPUT:-0}"
else
  export RCO_INPUT_MODEL="$GSQ_RUNTIME/gsq-rco-search-overlay/$MODEL_NAME/$GSQ_RUN_ID"
  CLEAN_GSQ_RCO_INPUT="${CLEAN_GSQ_RCO_INPUT:-1}"
fi
export CLEAN_GSQ_RCO_INPUT

if [[ "$FORCE" == "1" ]]; then
  RCO_DATABASE_DIR="$RCO_SAVE_DIR/$MODEL_NAME/${RCO_CALIBRATION_BITWIDTH}bit"
  FORCE_TARGETS=(
    "$RCO_DATABASE_DIR"
    "$RCO_SEARCH_DIR"
    "$RCO_SEARCH_OFFLOAD_DIR"
    "$RCO_BUILD_DIR"
    "$GGUF_OUTPUT_DIR"
  )
  if [[ -z "${RCO_GSQ_INPUT_DIR:-}" ]]; then
    FORCE_TARGETS+=("$RCO_INPUT_MODEL")
  fi
  for target in "${FORCE_TARGETS[@]}"; do
    case "$target" in
      ""|"/"|"$ROOT"|"$MODEL"|"$GSQ_CHECKPOINT_DIR"|"$GSQ_RUNTIME")
        echo "Refusing to remove unsafe force target: $target" >&2
        exit 2
        ;;
    esac
    rm -rf -- "$target"
  done
  rm -f -- "$GGUF_OUTPUT"
fi

STAGE_COUNT=6
if [[ "$DO_AUDIT" == "1" ]]; then STAGE_COUNT=$((STAGE_COUNT + 1)); fi
STAGE_INDEX=0

run_stage() {
  local name="$1"
  shift
  STAGE_INDEX=$((STAGE_INDEX + 1))
  local started=$SECONDS
  printf '\n[%s] STAGE %d/%d START: %s\n' "$(date --iso-8601=seconds)" "$STAGE_INDEX" "$STAGE_COUNT" "$name"
  "$@"
  local elapsed=$((SECONDS - started))
  printf '[%s] STAGE %d/%d PASS: %s | elapsed=%02d:%02d:%02d\n' \
    "$(date --iso-8601=seconds)" "$STAGE_INDEX" "$STAGE_COUNT" "$name" \
    "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
}

printf '[PIPELINE] model=%s layers=%d dtype=%s run_id=%s\n' "$MODEL" "$NUM_LAYERS" "$GSQ_DTYPE" "$GSQ_RUN_ID"
printf '[PIPELINE] GSQ resume=%s RCO resume=%s inline=%s\n' "$GSQ_RESUME" "$RCO_RESUME" "$RCO_INLINE_GSQ"
printf '[PIPELINE] RCO database=%s/%s/%sbit\n' "$RCO_SAVE_DIR" "$MODEL_NAME" "$RCO_CALIBRATION_BITWIDTH"
printf '[PIPELINE] RCO calibration=%s tokens=%s sequence_length=%s batch_size=%s bitwidths=%s calibration_bitwidth=%s\n' \
  "$RCO_CALIBRATION_DATA" "$RCO_CALIBRATION_TOKENS" "$RCO_SEQUENCE_LENGTH" \
  "$RCO_CALIBRATION_BATCH_SIZE" "$RCO_BITWIDTHS" "$RCO_CALIBRATION_BITWIDTH"

run_stage "GSQ plus layerwise inline RCO FastOBQ" bash "$ROOT/scripts/run_gsq.sh"

python - "$GSQ_RUN_DIR/progress.json" "$NUM_LAYERS" "$RCO_SAVE_DIR/$MODEL_NAME/${RCO_CALIBRATION_BITWIDTH}bit/rtn-fallback-report.json" "$GSQ_RUN_ID" <<'PY'
import json
import sys
from pathlib import Path

progress_path, layer_count, report_path, run_id = sys.argv[1:]
expected = int(layer_count)
progress = json.loads(Path(progress_path).read_text(encoding="utf-8"))
if int(progress.get("last_completed_layer", -1)) != expected - 1:
    raise SystemExit("GSQ did not complete every decoder layer.")
report_file = Path(report_path)
if not report_file.is_file():
    raise SystemExit(f"Inline RCO completion report is missing: {report_file}")
report = json.loads(report_file.read_text(encoding="utf-8"))
if report.get("status") != "PASS" or report.get("input_mode") != "GSQ-inline":
    raise SystemExit("Inline RCO did not write a successful GSQ-inline completion report.")
if report.get("gsq_run_id") != run_id or (report.get("gsq_inline") or {}).get("run_id") != run_id:
    raise SystemExit("Inline RCO completion report references a different GSQ run.")
actual = sorted(report.get("run_scope", {}).get("decoder_layers_replayed", []))
if actual != list(range(expected)):
    raise SystemExit(f"Inline RCO replay scope is incomplete: {actual}")
print(f"[PIPELINE] GSQ and inline RCO completed: layers={expected} run_id={run_id}")
PY

run_stage "GSQ source audit" env MODE=GSQ MODEL="$MODEL" \
  GSQ_RUN_ID="$GSQ_RUN_ID" GSQ_RUN_DIR="$GSQ_RUN_DIR" bash "$ROOT/audit.sh"

run_stage "Build temporary GSQ reference model for global RCO Search" \
  python "$ROOT/integration/gsq_rco_bridge.py" \
    --base-model "$MODEL" \
    --gsq-run-dir "$GSQ_RUN_DIR" \
    --audit-dir "$GSQ_RUN_DIR/audit" \
    --output-dir "$RCO_INPUT_MODEL" \
    --num-layers "$NUM_LAYERS" \
    --experts 128 --group-size "$RCO_GROUP_SIZE" --bits 4

[[ -s "$RCO_INPUT_MODEL/gsq-rco-input.json" && -s "$RCO_INPUT_MODEL/model.safetensors.index.json" ]] || {
  echo "Temporary GSQ reference model is missing or incomplete: $RCO_INPUT_MODEL" >&2
  exit 1
}

run_stage "Global RCO exact-budget Search" bash "$ROOT/scripts/run_rco_search.sh"

if [[ -s "$RCO_BUILD_DIR/config.json" && -s "$RCO_BUILD_DIR/model.safetensors.index.json" && "$RCO_RESUME" == "1" && "$FORCE" != "1" ]]; then
  run_stage "Rebuild RCO checkpoint from the latest global Search" env FORCE=1 bash "$ROOT/scripts/run_rco_build.sh"
else
  run_stage "RCO Build from the GSQ reference model" bash "$ROOT/scripts/run_rco_build.sh"
fi

[[ -s "$RCO_BUILD_DIR/config.json" && -s "$RCO_BUILD_DIR/model.safetensors.index.json" ]] || {
  echo "RCO Build did not produce a complete indexed model: $RCO_BUILD_DIR" >&2
  exit 1
}

run_stage "Final GGUF conversion and size-target quantization" env \
  GGUF_MODEL_DIR="$RCO_BUILD_DIR" \
  GGUF_OUTPUT="$GGUF_OUTPUT" \
  bash "$ROOT/scripts/run_gguf_export.sh"

[[ -s "$GGUF_OUTPUT" ]] || {
  echo "Final GGUF was not produced: $GGUF_OUTPUT" >&2
  exit 1
}

if [[ "$CLEAN_GSQ_RCO_INPUT" == "1" ]]; then
  case "$RCO_INPUT_MODEL" in
    "$GSQ_RUNTIME/gsq-rco-search-overlay/"*)
      rm -rf -- "$RCO_INPUT_MODEL"
      printf '[PIPELINE] Removed temporary GSQ Search overlay: %s\n' "$RCO_INPUT_MODEL"
      ;;
    *)
      echo "Skipping cleanup outside the managed temporary overlay root: $RCO_INPUT_MODEL"
      ;;
  esac
fi

if [[ "$DO_AUDIT" == "1" ]]; then
  run_stage "Final GSQ/RCO artifact audit" env MODE=GSQ_RCO \
    MODEL="$MODEL" GSQ_RUN_ID="$GSQ_RUN_ID" GSQ_RUN_DIR="$GSQ_RUN_DIR" \
    RCO_SAVE_DIR="$RCO_SAVE_DIR" \
    AUDIT_REPORT="$GSQ_RUNTIME/audit/$MODEL_NAME/summary-GSQ_RCO-$GSQ_RUN_ID.json" \
    bash "$ROOT/audit.sh"
fi

printf '\n=== COMPLETE: GSQ + INLINE RCO -> ONE GGUF ===\n'
printf 'Source model: %s\n' "$MODEL"
printf 'GSQ run: %s\n' "$GSQ_RUN_DIR"
printf 'RCO database: %s/%s/%sbit\n' "$RCO_SAVE_DIR" "$MODEL_NAME" "$RCO_CALIBRATION_BITWIDTH"
printf 'RCO Search model: %s (temporary)\n' "$RCO_INPUT_MODEL"
printf 'RCO Build checkpoint: %s\n' "$RCO_BUILD_DIR"
printf 'Final GGUF: %s\n' "$GGUF_OUTPUT"
du -h "$GGUF_OUTPUT"
if [[ "$DO_AUDIT" == "1" ]]; then
  printf 'Audit report: %s\n' "$GSQ_RUNTIME/audit/$MODEL_NAME/summary-GSQ_RCO-$GSQ_RUN_ID.json"
fi
