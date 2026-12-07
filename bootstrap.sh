#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"
mkdir -p "$ROOT/vendor"

if [[ ! -d "$ROOT/vendor/GSQ/.git" ]]; then
  git clone --depth 1 https://github.com/IST-DASLab/GSQ.git "$ROOT/vendor/GSQ"
fi

if [[ ! -d "$ROOT/vendor/RCO/.git" ]]; then
  git clone --depth 1 https://github.com/IST-DASLab/RCO.git "$ROOT/vendor/RCO"
fi

python "$ROOT/integration/install_gsq.py" \
  --gsq "$ROOT/vendor/GSQ" \
  --adapter "$ROOT/integration/gsq_gemma4_a4b.py"

python "$ROOT/integration/install_rco.py" \
  --rco "$ROOT/vendor/RCO" \
  --adapter "$ROOT/integration/rco_gemma4.py"

printf '\nUpstream checkouts installed under %s/vendor\n' "$ROOT"
