#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
SAVE_DIR="${RCO_SAVE_DIR:-/models/gemma4-gsq-rco/rco}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export RCO_EXPERTS_ONLY=1
LAYER_DIR="${RCO_LAYER_DIR:-$SAVE_DIR/$(basename "$MODEL")/4bit}"

python "$ROOT/integration/preflight.py" --model "$MODEL" --mode rco

if [[ "${FORCE:-0}" == "1" ]]; then
  rm -rf "$LAYER_DIR"
elif [[ -d "$LAYER_DIR" ]] && find "$LAYER_DIR" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "RCO quantization database already exists: $LAYER_DIR" >&2
  echo "Set FORCE=1 to rebuild it." >&2
  exit 2
fi
mkdir -p "$LAYER_DIR"

if [[ ! -f "$ROOT/vendor/RCO/src/quant/gemma4_support.py" ]]; then
  echo "Missing RCO adapter. Run: bash bootstrap.sh" >&2
  exit 2
fi

exec torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  "$ROOT/integration/run_rco.py" --rco-root "$ROOT/vendor/RCO" quantize \
  --model_name_or_path "$MODEL" \
  --tokenizer_name "$MODEL" \
  --quantizable_modules '.*\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$' \
  --pre_block_modules model.language_model.embed_tokens \
  --block_modules model.language_model.layers \
  --post_block_modules model.language_model.norm lm_head \
  --calibration_data c4 \
  --calibration_tokens "${RCO_CALIBRATION_TOKENS:-32768}" \
  --calibration_sequence_length "${RCO_SEQUENCE_LENGTH:-512}" \
  --bitwidth_options 3 4 5 8 \
  --calibration_bitwidth 4 \
  --group_size 64 \
  --rel_damp 0.01 \
  --block_size 128 \
  --sym --perchannel \
  --dtype bfloat16 \
  --low_cpu_mem_usage \
  --attn_implementation sdpa \
  --cpu_offload_modules \
  --cpu_offload_activations \
  --verbose \
  --save_dir "$SAVE_DIR"
 \
  --pre_block_modules model.language_model.embed_tokens \
  --block_modules model.language_model.layers \
  --post_block_modules model.language_model.norm lm_head \
  --calibration_data c4 \
  --calibration_tokens "${RCO_CALIBRATION_TOKENS:-32768}" \
  --calibration_sequence_length "${RCO_SEQUENCE_LENGTH:-512}" \
  --bitwidth_options 3 4 5 8 \
  --calibration_bitwidth 4 \
  --group_size 64 \
  --rel_damp 0.01 \
  --block_size 128 \
  --sym --perchannel \
  --dtype bfloat16 \
  --low_cpu_mem_usage \
  --attn_implementation sdpa \
  --cpu_offload_modules \
  --cpu_offload_activations \
  --verbose \
  --save_dir "$SAVE_DIR"
