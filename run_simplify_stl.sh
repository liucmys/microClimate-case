#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 scripts/simplify_stl_trimesh.py \
  --input constant/triSurface/buildings_refined.stl \
  --ratio 0.30 \
  --output constant/triSurface/buildings_simplified.stl
