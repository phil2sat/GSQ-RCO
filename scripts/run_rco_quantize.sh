#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"

# Suppress non-actionable PyTorch C++ warnings in the console output.
export TORCH_CPP_LOG_LEVEL=ERROR
gsq_rco_log_stage "${BASH_SOURCE[0]}"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco}"
LAYER_DIR="$SAVE_DIR/$(basename "$MODEL")/4bit"

export HF_HOME="${HF_HOME:-/daten/huggingface}"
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

printf '[RCO DISTRIBUTED] static IPv4 rendezvous at %s:%s; Gloo=lo; RCCL=lo/AF_INET\n' \
  "$MASTER_ADDR" "$MASTER_PORT"

python "$ROOT/integration/preflight.py" --model "$MODEL" --mode rco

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
# independent rendezvous TCPStore, which can resolve localhost before the
# worker-side IPv4 process-group patch is active.
export RANK=0
export WORLD_SIZE=1
export LOCAL_RANK=0
export LOCAL_WORLD_SIZE=1

exec python "$ROOT/integration/run_rco.py" --rco-root "$ROOT/vendor/RCO" quantize \
  --model_name_or_path "$MODEL" \
  --tokenizer_name "$MODEL" \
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
