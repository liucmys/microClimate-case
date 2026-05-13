#!/usr/bin/env bash
# Quick config check for radiation / viewFactorsGen workaround (no mesh required).
# Usage: source OpenFOAM-12 first, then:  bash scripts/check_radiation_vf_config.sh
set -euo pipefail
CASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$CASE"

if ! command -v foamDictionary >/dev/null 2>&1; then
  echo "ERROR: foamDictionary not in PATH. Run: source \$WM_PROJECT_DIR/etc/bashrc" >&2
  exit 2
fi

d_sys="$(foamDictionary system/vegetation/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"
d_con="$(foamDictionary constant/vegetation/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"

if [ "$d_sys" != "0" ] || [ "$d_con" != "0" ]; then
  echo "FAIL: viewFactorsDict debug must be 0 for quiet logs; got system='$d_sys' constant='$d_con'" >&2
  exit 1
fi

if ! grep -qE 'SERIAL_VIEW_FACTORS_GEN="\$\{SERIAL_VIEW_FACTORS_GEN:-1\}"' Allrun; then
  echo "FAIL: Allrun should default SERIAL_VIEW_FACTORS_GEN to 1 (serial VFG path)." >&2
  exit 1
fi

echo "OK: system+constant viewFactorsDict debug=0; Allrun defaults SERIAL_VIEW_FACTORS_GEN=1"
exit 0
