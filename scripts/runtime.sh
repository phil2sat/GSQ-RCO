#!/usr/bin/env bash
set -Eeuo pipefail

# Activate the dedicated ROCm 10.2 Axolotl runtime for every pipeline stage.
source /home/phil2sat/therock/activate axolotl

# Force every pipeline Python invocation to use the dedicated Axolotl environment.
AXOLOTL_VENV="/home/phil2sat/therock/apps/axolotl/.venv"
AXOLOTL_PYTHON="$AXOLOTL_VENV/bin/python"
if [[ ! -x "$AXOLOTL_PYTHON" ]]; then
  echo "Axolotl Python not found: $AXOLOTL_PYTHON" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH="$AXOLOTL_VENV/bin:$PATH"
hash -r
if [[ "$(command -v python)" != "$AXOLOTL_PYTHON" ]]; then
  echo "Wrong Python selected: $(command -v python)" >&2
  echo "Required Python: $AXOLOTL_PYTHON" >&2
  return 1 2>/dev/null || exit 1
fi

# Keep temporary files, Hugging Face caches, and Triton artifacts off the root filesystem.
export TMPDIR="${TMPDIR:-/daten/tmp}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/daten/triton-cache}"
export RCO_GPU_MEMORY_GB="${RCO_GPU_MEMORY_GB:-12}"
export RCO_CPU_MEMORY_GB="${RCO_CPU_MEMORY_GB:-20}"
export PYTHONUNBUFFERED=1

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$HF_HOME" "$HF_DATASETS_CACHE"
