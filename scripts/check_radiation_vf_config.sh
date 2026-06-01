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

veg_sys="$(foamDictionary system/vegetation/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"
veg_con="$(foamDictionary constant/vegetation/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"
air_sys="$(foamDictionary system/air/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"
air_con="$(foamDictionary constant/air/viewFactorsDict -entry debug -value 2>/dev/null | tr -d '[:space:]')"

if [ "$veg_sys" != "0" ] || [ "$veg_con" != "0" ]; then
  echo "FAIL: vegetation viewFactorsDict debug must be 0; got system='$veg_sys' constant='$veg_con'" >&2
  exit 1
fi

if [ "$air_sys" != "0" ] || [ "$air_con" != "0" ]; then
  echo "FAIL: air viewFactorsDict debug must be 0; got system='$air_sys' constant='$air_con'" >&2
  exit 1
fi

if ! grep -qE 'SERIAL_VIEW_FACTORS_GEN="\$\{SERIAL_VIEW_FACTORS_GEN:-1\}"' Allrun; then
  echo "FAIL: Allrun should default SERIAL_VIEW_FACTORS_GEN to 1 (serial vegetation VFG path)." >&2
  exit 1
fi

echo "OK: vegetation+air viewFactorsDict debug=0; Allrun defaults SERIAL_VIEW_FACTORS_GEN=1"
exit 0
