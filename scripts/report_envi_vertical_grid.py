#!/usr/bin/env python3
"""
Report ENVI-met vertical grid layer centers from an AT EDX file.

Why:
- ENVI AT uses non-uniform spacing_z (stretched grid). Target heights like 1.5/10/100/150 m
  typically require nearest-layer or linear interpolation between layer centers.

Outputs:
- Prints layer thicknesses, layer-center heights, and (optional) mapping for requested target z.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


def _extract_int(tag: str, text: str) -> int:
    m = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", text)
    if not m:
        raise ValueError(f"Cannot find tag <{tag}>")
    return int(m.group(1))


def _extract_float_list(tag: str, text: str) -> list[float]:
    m = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", text, flags=re.S)
    if not m:
        raise ValueError(f"Cannot find tag <{tag}>")
    vals = [v.strip() for v in m.group(1).split(",") if v.strip()]
    return [float(v) for v in vals]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Report ENVI AT vertical grid")
    ap.add_argument(
        "--edx",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/microClimate_vox/AOTI8-1.0_output/atmosphere/"
            "AOTI8-1.0_AT_2024-11-09_07.59.59.EDX"
        ),
        help="ENVI-met AT EDX path",
    )
    ap.add_argument(
        "--targets",
        type=float,
        nargs="*",
        default=[1.5, 10.0, 100.0, 150.0],
        help="Target heights to map (m)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    txt = args.edx.read_text(encoding="utf-8", errors="replace")
    nz = _extract_int("nr_zdata", txt)
    dz = np.array(_extract_float_list("spacing_z", txt), dtype=float)
    if dz.size != nz:
        raise ValueError(f"nr_zdata={nz} but spacing_z has {dz.size} entries")

    zc = np.cumsum(dz) - 0.5 * dz
    z_top = float(np.sum(dz))

    print(f"EDX: {args.edx}")
    print(f"nz={nz}, zTop={z_top:.3f} m")
    print("k, dz(m), zCenter(m)")
    for k in range(nz):
        print(f"{k:02d}, {dz[k]:.5f}, {zc[k]:.5f}")

    if args.targets:
        print("\nTarget mapping (linear interpolation between adjacent layer centers):")
        for zt in args.targets:
            # Find bracketing indices by centers (monotonic)
            hi = int(np.searchsorted(zc, zt, side="left"))
            lo = max(0, min(hi - 1, nz - 1))
            hi = max(0, min(hi, nz - 1))
            if hi == lo:
                alpha = 0.0
            else:
                alpha = float((zt - zc[lo]) / (zc[hi] - zc[lo]))
                alpha = max(0.0, min(1.0, alpha))
            z_lo = float(zc[lo])
            z_hi = float(zc[hi])
            print(f"z={zt:g} m -> lo={lo}({z_lo:.3f}) hi={hi}({z_hi:.3f}) alpha={alpha:.3f}")


if __name__ == "__main__":
    main()

