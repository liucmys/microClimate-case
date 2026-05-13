#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CASE_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
STATUS_DIR="$CASE_DIR/run_status"
META_PATH="${1:-$STATUS_DIR/latest.meta}"
DEBUG_LOG="/home/leezai/lcs/openfoam/openfoam12/.cursor/debug-74659c.log"

if [ ! -f "$META_PATH" ]; then
    echo "Missing meta file: $META_PATH" >&2
    exit 1
fi

# shellcheck disable=SC1090
. "$META_PATH"

echo "run_id=$run_id"
echo "pid=$pid"
echo "log_path=$log_path"
echo "started=$(date -d "@$start_epoch" '+%F %T' 2>/dev/null || date -r "$start_epoch" '+%F %T')"
echo "rc_path=${rc_path:-}"

if ps -p "$pid" >/dev/null 2>&1; then
    echo "status=running"
    ps -p "$pid" -o pid,ppid,etime,cmd
else
    echo "status=stopped"
    if [ -n "${rc_path:-}" ] && [ -f "$rc_path" ]; then
        echo "exit_code=$(cat "$rc_path")"
    fi
fi

echo "--- log tail ---"
tail -n 40 "$log_path" 2>/dev/null || true

if [ -f "$DEBUG_LOG" ]; then
    echo "--- stage events ---"
    awk -v runId="$run_id" '
        index($0, "\"runId\":\"" runId "\"") { print }
    ' "$DEBUG_LOG" | tail -n 20 || true
fi
