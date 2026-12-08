#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TIME_BIN="/usr/bin/time"

if [[ ! -x "$TIME_BIN" ]]; then
  echo "GNU time is required at $TIME_BIN." >&2
  exit 2
fi

MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}")}"
RUNTIME_DIR="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
REPORT_DIR="${GSQ_WALLTIME_DIR:-$RUNTIME_DIR/walltime/$MODEL_NAME}"
mkdir -p "$REPORT_DIR"

RUN_ID="$(date '+%Y%m%d-%H%M%S')-$$"
REPORT="$REPORT_DIR/gsq-walltime-$RUN_ID.txt"
TIME_REPORT="$(mktemp "$REPORT_DIR/.gsq-time-$RUN_ID.XXXXXX")"

START_ISO="$(date --iso-8601=seconds)"
START_NS="$(date +%s%N)"

printf '[GSQ WALLTIME] run_id=%s\n' "$RUN_ID"
printf '[GSQ WALLTIME] report=%s\n' "$REPORT"
printf '[GSQ WALLTIME] start=%s\n' "$START_ISO"
printf '[GSQ WALLTIME] command=bash scripts/run_gsq.sh\n'

set +e
"$TIME_BIN" -v -o "$TIME_REPORT" bash "$ROOT/scripts/run_gsq.sh"
STATUS=$?
set -e

END_ISO="$(date --iso-8601=seconds)"
END_NS="$(date +%s%N)"
ELAPSED_NS=$((END_NS - START_NS))
ELAPSED_SECONDS="$(awk -v value="$ELAPSED_NS" 'BEGIN { printf "%.3f", value / 1000000000 }')"

{
  printf 'GSQ wall-clock measurement\n'
  printf 'run_id=%s\n' "$RUN_ID"
  printf 'start=%s\n' "$START_ISO"
  printf 'end=%s\n' "$END_ISO"
  printf 'wall_seconds=%s\n' "$ELAPSED_SECONDS"
  printf 'exit_status=%s\n' "$STATUS"
  printf '\nGNU time -v report\n'
  cat "$TIME_REPORT"
} > "$REPORT"

rm -f "$TIME_REPORT"
printf '\n[GSQ WALLTIME] wall_seconds=%s exit_status=%s\n' "$ELAPSED_SECONDS" "$STATUS"
printf '[GSQ WALLTIME] report=%s\n' "$REPORT"

exit "$STATUS"
