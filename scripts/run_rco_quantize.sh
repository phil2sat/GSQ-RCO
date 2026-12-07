#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

BASE_MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="$(basename "$BASE_MODEL")"
RCO_INPUT_GSQ="${RCO_INPUT_GSQ:-0}"
if [[ "$RCO_INPUT_GSQ" != "0" && "$RCO_INPUT_GSQ" != "1" ]]; then
  echo "RCO_INPUT_GSQ must be 0 or 1, got: $RCO_INPUT_GSQ" >&2
  exit 2
fi
PREFLIGHT_MODE="rco"
if [[ "$RCO_INPUT_GSQ" == "1" ]]; then
  PREFLIGHT_MODE="all"
fi
python "$ROOT/integration/preflight.py" --model "$BASE_MODEL" --mode "$PREFLIGHT_MODE"

if [[ "$RCO_INPUT_GSQ" == "1" ]]; then
  SAVE_DIR="${RCO_SAVE_DIR:-}"
  GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
  GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
  GSQ_LAYER="${RCO_GSQ_LAYER:-0}"
  if [[ "$GSQ_LAYER" != "0" ]]; then
    echo "The GSQ-seeded RCO bridge currently supports decoder layer 0 only." >&2
    exit 2
  fi
  RCO_MAX_LAYERS="${RCO_MAX_LAYERS:-1}"
  if [[ "$RCO_MAX_LAYERS" != "1" ]]; then
    echo "RCO_INPUT_GSQ=1 currently requires RCO_MAX_LAYERS=1." >&2
    exit 2
  fi
  export RCO_MAX_LAYERS
  export RCO_GSQ_INPUT=1
  export RCO_GSQ_BASE_MODEL="$BASE_MODEL"

  GSQ_RUN_DIR="${RCO_GSQ_RUN_DIR:-}"
  if [[ -z "$GSQ_RUN_DIR" ]]; then
    latest_run_dir="$(
      find "$GSQ_CHECKPOINT_DIR" -mindepth 2 -maxdepth 2 \
        -type f -name progress.json -printf '%T@ %h\n' 2>/dev/null \
        | sort -nr | awk 'NR == 1 { $1=""; sub(/^ /, ""); print }'
    )"
    if [[ -z "$latest_run_dir" ]]; then
      echo "No GSQ run with progress.json found under $GSQ_CHECKPOINT_DIR." >&2
      exit 2
    fi
    GSQ_RUN_DIR="$latest_run_dir"
  fi
  GSQ_RUN_DIR="$(cd "$GSQ_RUN_DIR" && pwd -P)"
  GSQ_RUN_ID="$(basename "$GSQ_RUN_DIR")"
  SAVE_DIR="${SAVE_DIR:-/server/models/gemma4-gsq-rco/rco-gsq/$GSQ_RUN_ID}"
  export RCO_SAVE_DIR="$SAVE_DIR"
  GSQ_AUDIT_REPORT="${RCO_GSQ_AUDIT_REPORT:-$GSQ_RUN_DIR/audit/layer-000.json}"
  audit_is_current=0
  if [[ -f "$GSQ_AUDIT_REPORT" ]] && python -c '
import json
import sys
with open(sys.argv[1], encoding="utf-8") as source:
    report = json.load(source)
valid = (
    report.get("status") == "PASS"
    and report.get("algorithm") == "GSQ"
    and bool(report.get("source_sha256"))
)
raise SystemExit(0 if valid else 1)
' "$GSQ_AUDIT_REPORT"; then
    audit_is_current=1
  fi
  if [[ "$audit_is_current" != "1" ]]; then
    python "$ROOT/scripts/audit_gsq_layer.py" \
      --run-dir "$GSQ_RUN_DIR" \
      --layer 0 --experts 128 --group-size 64 --bits 4 \
      --report "$GSQ_AUDIT_REPORT"
  fi

  RCO_GSQ_INPUT_DIR="${RCO_GSQ_INPUT_DIR:-/server/models/gemma4-gsq-rco/gsq-rco-input/$GSQ_RUN_ID/$MODEL_NAME}"
  python "$ROOT/integration/gsq_rco_bridge.py" \
    --base-model "$BASE_MODEL" \
    --gsq-run-dir "$GSQ_RUN_DIR" \
    --audit-report "$GSQ_AUDIT_REPORT" \
    --output-dir "$RCO_GSQ_INPUT_DIR" \
    --layer 0 --experts 128 --group-size 64 --bits 4

  MODEL_FOR_RCO="$RCO_GSQ_INPUT_DIR"
  export RCO_GSQ_RUN_ID="$GSQ_RUN_ID"
  printf '[RCO] input_mode=GSQ-seeded run_id=%s model=%s\n' "$GSQ_RUN_ID" "$MODEL_FOR_RCO"
else
  SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco}"
  MODEL_FOR_RCO="$BASE_MODEL"
  unset RCO_GSQ_INPUT RCO_GSQ_BASE_MODEL RCO_GSQ_RUN_ID
fi

LAYER_DIR="$SAVE_DIR/$MODEL_NAME/4bit"

export HF_HOME="${HF_HOME:-/models/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export RCO_EXPERTS_ONLY=1
export RCO_CALIBRATION_DATA="${RCO_CALIBRATION_DATA:-c4}"
RCO_RESUME="${RCO_RESUME:-0}"
if [[ "$RCO_RESUME" != "0" && "$RCO_RESUME" != "1" ]]; then
  echo "RCO_RESUME must be 0 or 1, got: $RCO_RESUME" >&2
  exit 2
fi
export RCO_RESUME
if [[ "${FORCE:-0}" == "1" && "$RCO_RESUME" == "1" ]]; then
  echo "FORCE=1 and RCO_RESUME=1 are mutually exclusive; FORCE would delete the resume data." >&2
  exit 2
fi

# Pin the single-node distributed runtime to IPv4 loopback.
RCO_MASTER_PORT="${RCO_MASTER_PORT:-29500}"
if [[ ! "$RCO_MASTER_PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$RCO_MASTER_PORT < 1 || 10#$RCO_MASTER_PORT > 65535 )); then
  echo "RCO_MASTER_PORT must be an integer between 1 and 65535, got: $RCO_MASTER_PORT" >&2
  exit 2
fi
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT="$RCO_MASTER_PORT"
export GLOO_SOCKET_IFNAME="lo"
export NCCL_SOCKET_IFNAME="=lo"
export NCCL_SOCKET_FAMILY="AF_INET"

if [[ "${FORCE:-0}" == "1" ]]; then
  rm -rf "$LAYER_DIR"
elif [[ "$RCO_RESUME" == "1" ]]; then
  if [[ -d "$LAYER_DIR" ]] && find "$LAYER_DIR" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "[RCO RESUME] Existing quantization database will be inspected: $LAYER_DIR"
  else
    echo "[RCO RESUME] No previous artifacts found; starting a new quantization run."
  fi
elif [[ -d "$LAYER_DIR" ]] && find "$LAYER_DIR" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "RCO quantization database already exists: $LAYER_DIR" >&2
  echo "Set RCO_RESUME=1 to continue or FORCE=1 to rebuild it." >&2
  exit 2
fi
mkdir -p "$LAYER_DIR"

if [[ ! -f "$ROOT/vendor/RCO/src/quant/quantizer.py" ]]; then
  echo "Missing upstream RCO checkout. Run: bash bootstrap.sh" >&2
  exit 2
fi

# Refresh the vendored adapter so a git pull activates the current integration code.
python "$ROOT/integration/install_rco.py" \
  --rco "$ROOT/vendor/RCO" \
  --adapter "$ROOT/integration/rco_gemma4.py"

# This job uses exactly one worker. Launch it directly to avoid the launcher-managed
# independent rendezvous TCPStore, which can resolve localhost before the worker-side
# IPv4 process-group patch is active.
export RANK=0
export WORLD_SIZE=1
export LOCAL_RANK=0
export LOCAL_WORLD_SIZE=1

exec python "$ROOT/integration/run_rco.py" --rco-root "$ROOT/vendor/RCO" quantize \
  --model_name_or_path "$MODEL_FOR_RCO" \
  --tokenizer_name "$MODEL_FOR_RCO" \
  --quantizable_modules '.*\\.experts\\.[0-9]+\\.(gate_proj|up_proj|down_proj)$' \
  --pre_block_modules model.language_model.embed_tokens \
  --block_modules model.language_model.layers \
  --post_block_modules model.language_model.norm lm_head \
  --calibration_data "$RCO_CALIBRATION_DATA" \
  --calibration_tokens "${RCO_CALIBRATION_TOKENS:-32768}" \
  --calibration_sequence_length "${RCO_SEQUENCE_LENGTH:-512}" \
  --bitwidth_options 3 4 5 8 \
  --calibration_bitwidth 4 \
  --group_size 64 \
  --rel_damp 0.01 \
  --block_size 128 \
  --sym --perchannel \
  --dtype float32 \
  --low_cpu_mem_usage \
  --attn_implementation sdpa \
  --cpu_offload_modules \
  --cpu_offload_activations \
  --verbose \
  --save_dir "$SAVE_DIR"
