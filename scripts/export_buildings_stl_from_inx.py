#!/usr/bin/env python3
"""
Export ENVI-met building geometry from AOTI.INX <zTop type="matrix-data">.

In the shipped AOTI8-1.0_output folder there is no BLDG *.EDT volume; wall SLDX files are
style catalogs only. The portable3D footprint+height source is zTop on the native 133×250
grid (4 m horizontal spacing): each cell (i,j) with height H>0 is extruded to a prism
  x in [i*dx, (i+1)*dx],  y in [j*dy, (j+1)*dy],  z in [0, H]  (meters).

Many ENVI-met / Leonardo views use the opposite Y sense to a Cartesian export; use --mirrorY
(default on) to map matrix row j to physical y in [(ny-1-j)*dy, (ny-j)*dy]. Does not change INX.

Modes:
  extrude (default): one box per column — smallest STL, exact H.
  layers: stack uniform dz voxels from z=0 up (same cell grouping as building_cells on fine grid).

Outputs:
  - buildings_envi_ztop.stl (or custom --outStl)
  - optional --outJson summary
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import List, TextIO, Tuple


def _load_split():
    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("vsr", root / "voxel_export_split_regions_topoSetDict.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vsr"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_box_stl_triangles(
    fp: TextIO,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> None:
    def facet(nx: float, ny: float, nz: float, a, b, c) -> None:
        fp.write(f"facet normal {nx} {ny} {nz}\n")
        fp.write("  outer loop\n")
        for vx, vy, vz in (a, b, c):
            fp.write(f"      vertex {vx} {vy} {vz}\n")
        fp.write("  endloop\n")
        fp.write("endfacet\n")

    facet(0, 0, -1, (x0, y0, z0), (x1, y0, z0), (x1, y1, z0))
    facet(0, 0, -1, (x0, y0, z0), (x1, y1, z0), (x0, y1, z0))
    facet(0, 0, 1, (x0, y0, z1), (x0, y1, z1), (x1, y1, z1))
    facet(0, 0, 1, (x0, y0, z1), (x1, y1, z1), (x1, y0, z1))
    facet(0, -1, 0, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1))
    facet(0, -1, 0, (x0, y0, z0), (x1, y0, z1), (x1, y0, z0))
    facet(0, 1, 0, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1))
    facet(0, 1, 0, (x0, y1, z0), (x1, y1, z1), (x0, y1, z1))
    facet(-1, 0, 0, (x0, y0, z0), (x0, y1, z0), (x0, y1, z1))
    facet(-1, 0, 0, (x0, y0, z0), (x0, y1, z1), (x0, y0, z1))
    facet(1, 0, 0, (x1, y0, z0), (x1, y0, z1), (x1, y1, z1))
    facet(1, 0, 0, (x1, y0, z0), (x1, y1, z1), (x1, y1, z0))


def _y_span(j: int, ny: int, dy: float, mirror_y: bool) -> Tuple[float, float]:
    if mirror_y:
        return (ny - 1 - j) * dy, (ny - j) * dy
    return j * dy, (j + 1) * dy


def boxes_extrude(
    ztop: List[List[float]],
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    z_offset: float,
    mirror_y: bool,
) -> List[Tuple[float, float, float, float, float, float]]:
    out: List[Tuple[float, float, float, float, float, float]] = []
    for j in range(ny):
        row = ztop[j]
        for i in range(nx):
            H = row[i]
            if H <= 0:
                continue
            x0, x1 = i * dx, (i + 1) * dx
            y0, y1 = _y_span(j, ny, dy, mirror_y)
            out.append((x0, y0, float(z_offset), x1, y1, float(z_offset + H)))
    return out


def boxes_layers(
    ztop: List[List[float]],
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    z_offset: float,
    z_top_mode: str,
    mirror_y: bool,
) -> List[Tuple[float, float, float, float, float, float]]:
    vsr = _load_split()
    labels = vsr.building_cells(ztop, nx, ny, nz, dz, z_top_mode)
    out: List[Tuple[float, float, float, float, float, float]] = []
    for lab in sorted(labels):
        ii = lab % nx
        r = lab // nx
        jj = r % ny
        kk = r // (nx * ny)
        x0, x1 = ii * dx, (ii + 1) * dx
        y0, y1 = _y_span(jj, ny, dy, mirror_y)
        z0, z1 = z_offset + kk * dz, z_offset + (kk + 1) * dz
        out.append((x0, y0, z0, x1, y1, z1))
    return out


def write_stl(path: Path, solid: str, boxes: List[Tuple[float, float, float, float, float, float]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fp:
        fp.write(f"solid {solid}\n")
        for b in boxes:
            write_box_stl_triangles(fp, *b)
            n += 12
        fp.write(f"endsolid {solid}\n")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inx", type=Path, required=True)
    ap.add_argument("--outStl", type=Path, default=Path("case_voxel/constant/triSurface/buildings_envi_ztop.stl"))
    ap.add_argument("--outJson", type=Path, default=None)
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--dy", type=float, default=4.0)
    ap.add_argument("--mode", choices=["extrude", "layers"], default="extrude")
    ap.add_argument("--layersNz", type=int, default=80, help="Max k layers for --mode layers")
    ap.add_argument("--layersDz", type=float, default=4.0, help="Vertical thickness for --mode layers")
    ap.add_argument("--zOffset", type=float, default=0.0, help="Global base elevation offset in meters.")
    ap.add_argument("--zTopMode", choices=["value", "levels"], default="value")
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--mirrorY",
        dest="mirrorY",
        action="store_true",
        help="Map matrix row j to y in [(ny-1-j)*dy,(ny-j)*dy] (default).",
    )
    g.add_argument(
        "--no-mirrorY",
        dest="mirrorY",
        action="store_false",
        help="Use y in [j*dy,(j+1)*dy] without mirroring.",
    )
    ap.set_defaults(mirrorY=True)
    args = ap.parse_args()

    vsr = _load_split()
    nx, ny, ztop = vsr.parse_zTop_matrix(args.inx)

    if args.mode == "extrude":
        boxes = boxes_extrude(ztop, nx, ny, args.dx, args.dy, args.zOffset, args.mirrorY)
        vol = sum((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) for b in boxes)
    else:
        boxes = boxes_layers(
            ztop,
            nx,
            ny,
            args.layersNz,
            args.dx,
            args.dy,
            args.layersDz,
            args.zOffset,
            args.zTopMode,
            args.mirrorY,
        )
        vol = sum((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) for b in boxes)

    facets = write_stl(args.outStl, "buildings_envi", boxes)
    summary = {
        "source": str(args.inx),
        "tag": "zTop matrix-data",
        "gridCells": [nx, ny],
        "horizontalSpacing_m": [args.dx, args.dy],
        "mode": args.mode,
        "prismOrVoxelCount": len(boxes),
        "volumeSum_m3": round(vol, 2),
        "stlFacets": facets,
        "outStl": str(args.outStl),
        "mirrorY": args.mirrorY,
        "zOffset": args.zOffset,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if args.outJson:
        args.outJson.parent.mkdir(parents=True, exist_ok=True)
        args.outJson.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
