#!/usr/bin/env python3
"""
Compute RH slices from OpenFOAM reportSlices outputs.

Inputs (per time, per height):
  - postProcessing/reportSlices/<time>/T_z<...>.vtk   (K)
  - postProcessing/reportSlices/<time>/w_z<...>.vtk   (kg/kg)  [moisture variable]

Outputs:
  - postProcessing/reportSlices/<time>/RH_z<...>.vtk  (%)

Notes:
  - Uses p=101325 Pa constant (same assumption used in compare script fallback).
  - VTK is assumed ASCII POLYDATA with FIELD data (same format as current reportSlices).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.compare_openfoam_envimet_10m import read_vtk_field  # reuse parser
from scripts.meteo_utils import rh_from_q_t_p


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute RH VTK slices from T and w slices")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory")
    ap.add_argument("--time", required=True, help="Time folder under postProcessing/reportSlices")
    ap.add_argument(
        "--heights",
        default="z1p5,z10,z100,z150",
        help="Comma-separated slice names (default: z1p5,z10,z100,z150)",
    )
    ap.add_argument("--p", type=float, default=101325.0, help="Pressure in Pa (default 101325)")
    return ap.parse_args()


def write_vtk_scalar_like(template_path: Path, out_path: Path, field_name: str, values: np.ndarray) -> None:
    """
    Replace/append a FIELD scalar array in an ASCII VTK POLYDATA file.
    We keep geometry and only replace the FIELD section by appending a new FIELD at end
    (ParaView reads the last occurrence).
    """
    txt = template_path.read_text(encoding="utf-8", errors="replace")
    if not txt.endswith("\n"):
        txt += "\n"
    n = values.size
    lines = [txt, "\n", "FIELD FieldData 1\n", f"{field_name} 1 {n} float\n"]
    # Write as wrapped rows
    row = []
    for v in values.astype(float):
        row.append(f"{v:.6f}")
        if len(row) >= 9:
            lines.append(" ".join(row) + "\n")
            row = []
    if row:
        lines.append(" ".join(row) + "\n")
    out_path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    case = args.case.resolve()
    time_name = str(args.time)
    candidate_bases = [
        case / "postProcessing" / "air" / "reportSlices" / time_name,
        case / "postProcessing" / "reportSlices" / time_name,
    ]
    base = next((p for p in candidate_bases if p.exists()), None)
    heights = [h.strip() for h in str(args.heights).split(",") if h.strip()]
    if base is None:
        raise SystemExit(
            "Missing reportSlices directory; checked: "
            + ", ".join(str(p) for p in candidate_bases)
        )

    for h in heights:
        merged = base / f"{h}.vtk"
        t_path = base / f"T_{h}.vtk"
        w_path = base / f"w_{h}.vtk"
        template_path = merged if merged.exists() else t_path

        if merged.exists():
            _x, _y, t_k = read_vtk_field(merged, "T")
            _x2, _y2, w = read_vtk_field(merged, "w")
        else:
            if not t_path.exists():
                raise SystemExit(f"Missing {t_path}")
            if not w_path.exists():
                raise SystemExit(f"Missing {w_path} (you need reportSlices to output field 'w')")
            _x, _y, t_k = read_vtk_field(t_path, "T")
            _x2, _y2, w = read_vtk_field(w_path, "w")

        if t_k.shape[0] != w.shape[0]:
            raise SystemExit(f"Sample size mismatch for {h}: T={t_k.shape[0]} w={w.shape[0]}")

        rh_pct = rh_from_q_t_p(q=w, t_k=t_k, p_pa=float(args.p)) * 100.0
        out = base / f"RH_{h}.vtk"
        write_vtk_scalar_like(template_path, out, "RH", rh_pct)
        print(f"[OK] {out}")


if __name__ == "__main__":
    main()

