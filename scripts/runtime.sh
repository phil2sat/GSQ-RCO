#!/usr/bin/env bash
set -Eeuo pipefail

# Capture every pipeline stage in the same live, user-visible log.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/current_run_log.sh"

# Use only the isolated TheRock SDK and its Axolotl Python overlay.
THEROCK_ROOT="${THEROCK_ROOT:-$HOME/therock}"
if [[ ! -r "$THEROCK_ROOT/activate" ]]; then
  echo "TheRock activation helper not found: $THEROCK_ROOT/activate" >&2
  return 1 2>/dev/null || exit 1
fi
THEROCK_ROOT="$(cd "$THEROCK_ROOT" && pwd -P)"
export THEROCK_ROOT

# Remove obsolete system ROCm paths before activating the private SDK.
_therock_strip_system_rocm_paths() {
  local variable_name="$1"
  local raw_value="${!variable_name:-}"
  local entry
  local rebuilt=""
  local -a entries=()

  IFS=: read -r -a entries <<< "$raw_value"
  for entry in "${entries[@]}"; do
    [[ -z "$entry" ]] && continue
    case "$entry" in
      /opt/rocm|/opt/rocm/*) continue ;;
    esac
    if [[ -z "$rebuilt" ]]; then
      rebuilt="$entry"
    else
      rebuilt="$rebuilt:$entry"
    fi
  done

  printf -v "$variable_name" '%s' "$rebuilt"
  export "$variable_name"
}

for variable_name in PATH LD_LIBRARY_PATH LIBRARY_PATH CPATH CMAKE_PREFIX_PATH PKG_CONFIG_PATH PYTHONPATH; do
  _therock_strip_system_rocm_paths "$variable_name"
done
unset -f _therock_strip_system_rocm_paths

# The activation helper selects the managed base SDK and Axolotl overlay.
source "$THEROCK_ROOT/activate" axolotl

# Require the Axolotl overlay Python; never fall back to system Python.
AXOLOTL_VENV="$THEROCK_ROOT/apps/axolotl/.venv"
AXOLOTL_PYTHON="$AXOLOTL_VENV/bin/python"
if [[ ! -x "$AXOLOTL_PYTHON" ]]; then
  echo "Axolotl Python not found: $AXOLOTL_PYTHON" >&2
  return 1 2>/dev/null || exit 1
fi

export AXOLOTL_VENV AXOLOTL_PYTHON
export PATH="$AXOLOTL_VENV/bin:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
hash -r

selected_python="$(command -v python || true)"
if [[ "$selected_python" != "$AXOLOTL_PYTHON" ]]; then
  echo "Wrong Python selected: $selected_python" >&2
  echo "Required Python: $AXOLOTL_PYTHON" >&2
  return 1 2>/dev/null || exit 1
fi

# Verify that the overlay uses TheRock's managed Python and ROCm SDK.
ROCM_SDK="$THEROCK_ROOT/.venv/bin/rocm-sdk"
if [[ ! -x "$ROCM_SDK" ]]; then
  echo "TheRock rocm-sdk executable not found: $ROCM_SDK" >&2
  return 1 2>/dev/null || exit 1
fi

EXPECTED_ROCM_ROOT="$("$ROCM_SDK" path --root)"
if [[ -z "${ROCM_PATH:-}" || -z "${HIP_PATH:-}" ]]; then
  echo "TheRock activation did not set ROCM_PATH and HIP_PATH." >&2
  return 1 2>/dev/null || exit 1
fi

actual_rocm_root="$(readlink -f "$ROCM_PATH")"
expected_rocm_root="$(readlink -f "$EXPECTED_ROCM_ROOT")"
actual_hip_root="$(readlink -f "$HIP_PATH")"
if [[ "$actual_rocm_root" != "$expected_rocm_root" || "$actual_hip_root" != "$expected_rocm_root" ]]; then
  echo "ROCm paths do not resolve to the active TheRock SDK." >&2
  echo "ROCM_PATH: $ROCM_PATH" >&2
  echo "HIP_PATH: $HIP_PATH" >&2
  echo "Expected: $EXPECTED_ROCM_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi
case "$actual_rocm_root" in
  /opt/rocm|/opt/rocm/*)
    echo "Refusing to use obsolete system ROCm: $actual_rocm_root" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac
export ROCM_HOME="$actual_rocm_root"

# Confirm the interpreter prefix and HIP-enabled PyTorch before launching a stage.
python - <<'PY'
import os
import sys

expected_prefix = os.path.realpath(os.environ["AXOLOTL_VENV"])
actual_prefix = os.path.realpath(sys.prefix)
therock_root = os.path.realpath(os.environ["THEROCK_ROOT"])
base_python = os.path.join(therock_root, ".venv", "bin", "python")

if actual_prefix != expected_prefix:
    raise SystemExit(
        f"Wrong Python environment: sys.prefix={actual_prefix}, "
        f"expected={expected_prefix}"
    )
if not os.path.isfile(base_python) or not os.access(base_python, os.X_OK):
    raise SystemExit(f"TheRock base Python is missing or not executable: {base_python}")

expected_base_executable = os.path.realpath(base_python)
actual_base_executable = os.path.realpath(getattr(sys, "_base_executable", ""))
if actual_base_executable != expected_base_executable:
    raise SystemExit(
        f"Python base executable does not match TheRock: {actual_base_executable}; "
        f"expected={expected_base_executable}"
    )

import torch

if torch.version.hip is None:
    raise SystemExit("Active PyTorch build has no HIP runtime.")

print(f"[GSQ-RCO] Python: {sys.executable}")
print(f"[GSQ-RCO] Python prefix: {sys.prefix}")
print(f"[GSQ-RCO] PyTorch: {torch.__version__}")
print(f"[GSQ-RCO] HIP: {torch.version.hip}")
print(f"[GSQ-RCO] ROCm SDK: {os.environ['ROCM_PATH']}")
PY

# Keep temporary files, Hugging Face caches, and Triton artifacts off the root filesystem.
export TMPDIR="${TMPDIR:-/daten/tmp}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/daten/triton-cache}"
export RCO_GPU_MEMORY_GB="${RCO_GPU_MEMORY_GB:-12}"
export RCO_CPU_MEMORY_GB="${RCO_CPU_MEMORY_GB:-20}"
export RCO_CALIBRATION_BATCH_SIZE="${RCO_CALIBRATION_BATCH_SIZE:-8}"
export RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB="${RCO_EXPERT_ACTIVATION_CACHE_MAX_GIB:-8}"
export RCO_MIN_MEM_AVAILABLE_GIB="${RCO_MIN_MEM_AVAILABLE_GIB:-6}"
export PYTHONUNBUFFERED=1

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$HF_HOME" "$HF_DATASETS_CACHE"
