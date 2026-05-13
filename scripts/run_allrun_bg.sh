#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CASE_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
RUN_LOG_DIR="$CASE_DIR/run_logs"
STATUS_DIR="$CASE_DIR/run_status"

mkdir -p "$RUN_LOG_DIR" "$STATUS_DIR"

if [ -z "${WM_PROJECT_DIR:-}" ]; then
    # shellcheck disable=SC1091
    . "$HOME/OpenFOAM/OpenFOAM-12/etc/bashrc"
fi

ts=$(date +%Y%m%d_%H%M%S)
run_id="${RUN_ID:-bg_${ts}}"
log_path="$RUN_LOG_DIR/allrun_${run_id}.log"
meta_path="$STATUS_DIR/allrun_${run_id}.meta"
latest_path="$STATUS_DIR/latest.meta"
rc_path="$STATUS_DIR/allrun_${run_id}.rc"
env_path="$STATUS_DIR/allrun_${run_id}.env"

cd "$CASE_DIR"

env | sort >"$env_path"

nohup bash -lc "
    trap 'code=\$?; echo \$code > \"${rc_path}\"' EXIT
    export DEBUG_RUN_ID='${run_id}'
    ./Allrun
" >"$log_path" 2>&1 < /dev/null &
pid=$!

cat >"$meta_path" <<EOF
run_id=$run_id
pid=$pid
start_epoch=$(date +%s)
log_path=$log_path
case_dir=$CASE_DIR
rc_path=$rc_path
env_path=$env_path
EOF

cp "$meta_path" "$latest_path"

printf 'run_id=%s\npid=%s\nlog=%s\nmeta=%s\nrc=%s\nenv=%s\n' "$run_id" "$pid" "$log_path" "$meta_path" "$rc_path" "$env_path"
