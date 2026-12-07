#!/usr/bin/env bash
set -Eeuo pipefail

# Keep one discoverable log for the active project run.
if [[ "${GSQ_RCO_LOGGING_ACTIVE:-0}" != "1" ]]; then
  export GSQ_RCO_CURRENT_RUN_LOG="/tmp/current_run.log"
  : > "$GSQ_RCO_CURRENT_RUN_LOG"
  exec > >(tee -a "$GSQ_RCO_CURRENT_RUN_LOG") 2>&1
  export GSQ_RCO_LOGGING_ACTIVE=1
  printf '[GSQ-RCO] run_started=%s pid=%s log=%s\n' \
    "$(date --iso-8601=seconds)" "${BASHPID:-$$}" "$GSQ_RCO_CURRENT_RUN_LOG"
fi

# Print the active shell PID at each nested pipeline stage.
gsq_rco_log_stage() {
  local stage="${1:-unknown}"
  printf '[GSQ-RCO] timestamp=%s stage=%s pid=%s parent_pid=%s log=%s\n' \
    "$(date --iso-8601=seconds)" "$stage" "${BASHPID:-$}" "$" "${GSQ_RCO_CURRENT_RUN_LOG:-/tmp/current_run.log}"
}
