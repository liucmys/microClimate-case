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
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Set, TextIO, Tuple


def run_surface_check(path: Path) -> str:
    proc = subprocess.run(
        ["surfaceCheck", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"surfaceCheck failed for {path}\n{proc.stdout}")
    return proc.stdout


def parse_face_count(surface_check_output: str) -> int | None:
    for pattern in (r"Triangles\s*:\s*(\d+)", r"Number of triangles:\s*(\d+)", r"Number of faces:\s*(\d+)"):
        m = re.search(pattern, surface_check_output, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None



from pathlib import Path
from typing import List, Set, TextIO, Tuple

TriangleKey = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


def triangle_key(a, b, c) -> TriangleKey:
    return tuple(sorted((tuple(a), tuple(b), tuple(c))))


def write_unique_facet(fp: TextIO, seen: Set[TriangleKey], nx: float, ny: float, nz: float, a, b, c) -> bool:
    key = triangle_key(a, b, c)
    if key in seen:
        return False
    seen.add(key)
    write_facet(fp, nx, ny, nz, a, b, c)
    return True


def maybe_add_quad(fp: TextIO, seen: Set[TriangleKey], normal, t1, t2) -> int:
    added = 0
    if write_unique_facet(fp, seen, *normal, *t1):
        added += 1
    if write_unique_facet(fp, seen, *normal, *t2):
        added += 1
    return added




def _load_split():
    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("vsr", root / "voxel_export_split_regions_topoSetDict.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vsr"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_facet(fp: TextIO, nx: float, ny: float, nz: float, a, b, c) -> None:
    fp.write(f"facet normal {nx} {ny} {nz}\n")
    fp.write("  outer loop\n")
    for vx, vy, vz in (a, b, c):
        fp.write(f"      vertex {vx} {vy} {vz}\n")
    fp.write("  endloop\n")
    fp.write("endfacet\n")


def write_box_stl_triangles(
    fp: TextIO,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> None:
    write_facet(fp, 0, 0, -1, (x0, y0, z0), (x1, y0, z0), (x1, y1, z0))
    write_facet(fp, 0, 0, -1, (x0, y0, z0), (x1, y1, z0), (x0, y1, z0))
    write_facet(fp, 0, 0, 1, (x0, y0, z1), (x0, y1, z1), (x1, y1, z1))
    write_facet(fp, 0, 0, 1, (x0, y0, z1), (x1, y1, z1), (x1, y0, z1))
    write_facet(fp, 0, -1, 0, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1))
    write_facet(fp, 0, -1, 0, (x0, y0, z0), (x1, y0, z1), (x1, y0, z0))
    write_facet(fp, 0, 1, 0, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1))
    write_facet(fp, 0, 1, 0, (x0, y1, z0), (x1, y1, z1), (x0, y1, z1))
    write_facet(fp, -1, 0, 0, (x0, y0, z0), (x0, y1, z0), (x0, y1, z1))
    write_facet(fp, -1, 0, 0, (x0, y0, z0), (x0, y1, z1), (x0, y0, z1))
    write_facet(fp, 1, 0, 0, (x1, y0, z0), (x1, y0, z1), (x1, y1, z1))
    write_facet(fp, 1, 0, 0, (x1, y0, z0), (x1, y1, z1), (x1, y1, z0))


def write_extruded_ztop_surface(
    path: Path,
    solid: str,
    ztop: List[List[float]],
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    mirror_y: bool,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    facets = 0
    seen: Set[TriangleKey] = set()
    with path.open("w", encoding="utf-8") as fp:
        fp.write(f"solid {solid}\n")
        for j in range(ny):
            row = ztop[j]
            y0, y1 = _y_span(j, ny, dy, mirror_y)
            for i in range(nx):
                h = float(row[i])
                if h <= 0:
                    continue
                x0, x1 = i * dx, (i + 1) * dx
                facets += maybe_add_quad(
                    fp,
                    seen,
                    (0, 0, 1),
                    ((x0, y0, h), (x0, y1, h), (x1, y1, h)),
                    ((x0, y0, h), (x1, y1, h), (x1, y0, h)),
                )

                if h > 0 and (i == 0 or i == nx - 1 or j == 0 or j == ny - 1):
                    facets += maybe_add_quad(
                        fp,
                        seen,
                        (0, 0, -1),
                        ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0)),
                        ((x0, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)),
                    )

                west_h = float(row[i - 1]) if i > 0 else 0.0
                if west_h < h:
                    z0 = west_h
                    facets += maybe_add_quad(
                        fp,
                        seen,
                        (-1, 0, 0),
                        ((x0, y0, z0), (x0, y1, z0), (x0, y1, h)),
                        ((x0, y0, z0), (x0, y1, h), (x0, y0, h)),
                    )

                east_h = float(row[i + 1]) if i + 1 < nx else 0.0
                if east_h < h:
                    z0 = east_h
                    facets += maybe_add_quad(
                        fp,
                        seen,
                        (1, 0, 0),
                        ((x1, y0, z0), (x1, y0, h), (x1, y1, h)),
                        ((x1, y0, z0), (x1, y1, h), (x1, y1, z0)),
                    )

                south_h = float(ztop[j - 1][i]) if j > 0 else 0.0
                if south_h < h:
                    z0 = south_h
                    facets += maybe_add_quad(
                        fp,
                        seen,
                        (0, -1, 0),
                        ((x0, y0, z0), (x0, y0, h), (x1, y0, h)),
                        ((x0, y0, z0), (x1, y0, h), (x1, y0, z0)),
                    )

                north_h = float(ztop[j + 1][i]) if j + 1 < ny else 0.0
                if north_h < h:
                    z0 = north_h
                    facets += maybe_add_quad(
                        fp,
                        seen,
                        (0, 1, 0),
                        ((x0, y1, z0), (x1, y1, z0), (x1, y1, h)),
                        ((x0, y1, z0), (x1, y1, h), (x0, y1, h)),
                    )
        fp.write(f"endsolid {solid}\n")
    return facets


def count_extrude_prisms(ztop: List[List[float]], nx: int, ny: int) -> int:
    count = 0
    for j in range(ny):
        for i in range(nx):
            if ztop[j][i] > 0:
                count += 1
    return count


def sum_extrude_volume(ztop: List[List[float]], nx: int, ny: int, dx: float, dy: float) -> float:
    area = dx * dy
    volume = 0.0
    for j in range(ny):
        for i in range(nx):
            h = float(ztop[j][i])
            if h > 0:
                volume += area * h
    return volume


def count_extrude_outer_faces(ztop: List[List[float]], nx: int, ny: int) -> int:
    facets = 0
    for j in range(ny):
        row = ztop[j]
        for i in range(nx):
            h = float(row[i])
            if h <= 0:
                continue
            facets += 2
            if h > 0 and (i == 0 or i == nx - 1 or j == 0 or j == ny - 1):
                facets += 2
            west_h = float(row[i - 1]) if i > 0 else 0.0
            east_h = float(row[i + 1]) if i + 1 < nx else 0.0
            south_h = float(ztop[j - 1][i]) if j > 0 else 0.0
            north_h = float(ztop[j + 1][i]) if j + 1 < ny else 0.0
            if west_h < h:
                facets += 2
            if east_h < h:
                facets += 2
            if south_h < h:
                facets += 2
            if north_h < h:
                facets += 2
    return facets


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
            out.append((x0, y0, 0.0, x1, y1, float(H)))
    return out


def boxes_layers(
    ztop: List[List[float]],
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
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
        z0, z1 = kk * dz, (kk + 1) * dz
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


def write_voxel_shell_stl(
    path: Path,
    solid: str,
    labels: set[int],
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    dz: float,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    facets = 0
    seen: Set[TriangleKey] = set()
    with path.open("w", encoding="utf-8") as fp:
        fp.write(f"solid {solid}\n")
        for lab in sorted(labels):
            i = lab % nx
            r = lab // nx
            j = r % ny
            k = r // (nx * ny)
            x0, x1 = i * dx, (i + 1) * dx
            y0, y1 = j * dy, (j + 1) * dy
            z0, z1 = k * dz, (k + 1) * dz

            neigh = {
                'west': lab - 1 if i > 0 else None,
                'east': lab + 1 if i + 1 < nx else None,
                'south': lab - nx if j > 0 else None,
                'north': lab + nx if j + 1 < ny else None,
                'bottom': lab - nx * ny if k > 0 else None,
                'top': lab + nx * ny,
            }

            if neigh['bottom'] not in labels:
                facets += maybe_add_quad(fp, seen, (0, 0, -1), ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0)), ((x0, y0, z0), (x1, y1, z0), (x0, y1, z0)))
            if neigh['top'] not in labels:
                facets += maybe_add_quad(fp, seen, (0, 0, 1), ((x0, y0, z1), (x0, y1, z1), (x1, y1, z1)), ((x0, y0, z1), (x1, y1, z1), (x1, y0, z1)))
            if neigh['west'] not in labels:
                facets += maybe_add_quad(fp, seen, (-1, 0, 0), ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1)), ((x0, y0, z0), (x0, y1, z1), (x0, y0, z1)))
            if neigh['east'] not in labels:
                facets += maybe_add_quad(fp, seen, (1, 0, 0), ((x1, y0, z0), (x1, y0, z1), (x1, y1, z1)), ((x1, y0, z0), (x1, y1, z1), (x1, y1, z0)))
            if neigh['south'] not in labels:
                facets += maybe_add_quad(fp, seen, (0, -1, 0), ((x0, y0, z0), (x0, y0, z1), (x1, y0, z1)), ((x0, y0, z0), (x1, y0, z1), (x1, y0, z0)))
            if neigh['north'] not in labels:
                facets += maybe_add_quad(fp, seen, (0, 1, 0), ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x1, y1, z1), (x0, y1, z1)))
        fp.write(f"endsolid {solid}\n")
    return facets


def count_voxel_shell_faces(labels: set[int], nx: int, ny: int) -> int:
    facets = 0
    for lab in labels:
        i = lab % nx
        r = lab // nx
        j = r % ny
        k = r // (nx * ny)
        neigh = {
            'west': lab - 1 if i > 0 else None,
            'east': lab + 1 if i + 1 < nx else None,
            'south': lab - nx if j > 0 else None,
            'north': lab + nx if j + 1 < ny else None,
            'bottom': lab - nx * ny if k > 0 else None,
            'top': lab + nx * ny,
        }
        for key in neigh:
            if neigh[key] not in labels:
                facets += 2
    return facets


def voxel_volume(labels: set[int], dx: float, dy: float, dz: float) -> float:
    return len(labels) * dx * dy * dz


def maybe_mirror_labels(labels: set[int], nx: int, ny: int, mirror_y: bool) -> set[int]:
    if not mirror_y:
        return labels
    out: set[int] = set()
    slab = nx * ny
    for lab in labels:
        i = lab % nx
        r = lab // nx
        j = r % ny
        k = r // slab
        jj = ny - 1 - j
        out.add(i + nx * jj + slab * k)
    return out


def count_closedness_signals(surface_check_output: str) -> dict[str, int | None]:
    def grab(pattern: str):
        m = re.search(pattern, surface_check_output)
        return int(m.group(1)) if m else None
    return {
        'connected_one_face': grab(r'connected to one face\s*:\s*(\d+)'),
        'connected_gt2_faces': grab(r'connected to >2 faces\s*:\s*(\d+)'),
        'unconnected_parts': grab(r'Number of unconnected parts\s*:\s*(\d+)'),
    }


def parse_surface_stats(surface_check_output: str) -> dict[str, int | None]:
    stats = count_closedness_signals(surface_check_output)
    stats['triangles'] = parse_face_count(surface_check_output)
    return stats


def better_surface(candidate: dict[str, int | None], baseline: dict[str, int | None]) -> bool:
    c1 = candidate.get('connected_gt2_faces')
    b1 = baseline.get('connected_gt2_faces')
    c2 = candidate.get('connected_one_face')
    b2 = baseline.get('connected_one_face')
    c3 = candidate.get('unconnected_parts')
    b3 = baseline.get('unconnected_parts')
    return (
        (c1 is not None and b1 is not None and c1 < b1)
        or (c1 == b1 and c2 is not None and b2 is not None and c2 < b2)
        or (c1 == b1 and c2 == b2 and c3 is not None and b3 is not None and c3 < b3)
    )


def choose_best_surface(
    out_stl: Path,
    ztop: List[List[float]],
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    mirror_y: bool,
    layers_nz: int,
    layers_dz: float,
    z_top_mode: str,
) -> tuple[str, int, float, dict[str, int | None], Path]:
    extrude_path = out_stl
    extrude_facets = write_extruded_ztop_surface(extrude_path, 'buildings_envi', ztop, nx, ny, dx, dy, mirror_y)
    extrude_check = run_surface_check(extrude_path)
    extrude_stats = parse_surface_stats(extrude_check)

    vsr = _load_split()
    labels = vsr.building_cells(ztop, nx, ny, layers_nz, layers_dz, z_top_mode, mirror_y)
    labels = maybe_mirror_labels(labels, nx, ny, False)
    voxel_path = out_stl.with_name(f'{out_stl.stem}_voxelShell{out_stl.suffix}')
    voxel_facets = write_voxel_shell_stl(voxel_path, 'buildings_envi_voxel', labels, nx, ny, dx, dy, layers_dz)
    voxel_check = run_surface_check(voxel_path)
    voxel_stats = parse_surface_stats(voxel_check)

    if better_surface(voxel_stats, extrude_stats):
        voxel_path.replace(out_stl)
        return ('voxelShell', voxel_facets, voxel_volume(labels, dx, dy, layers_dz), voxel_stats, voxel_path)
    return ('extrude', extrude_facets, sum_extrude_volume(ztop, nx, ny, dx, dy), extrude_stats, extrude_path)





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
        prism_count = count_extrude_prisms(ztop, nx, ny)
        selected_mode, facets, vol, selected_stats, _selected_path = choose_best_surface(
            args.outStl,
            ztop,
            nx,
            ny,
            args.dx,
            args.dy,
            args.mirrorY,
            args.layersNz,
            args.layersDz,
            args.zTopMode,
        )
        facet_estimate = facets
    else:
        boxes = boxes_layers(
            ztop,
            nx,
            ny,
            args.layersNz,
            args.dx,
            args.dy,
            args.layersDz,
            args.zTopMode,
            args.mirrorY,
        )
        prism_count = len(boxes)
        vol = sum((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) for b in boxes)
        facets = write_stl(args.outStl, "buildings_envi", boxes)
        facet_estimate = facets
        selected_mode = "layers"
        selected_stats = {}

    summary = {
        "selectedGeometryMode": selected_mode,
        "surfaceStats": selected_stats,
        "source": str(args.inx),
        "tag": "zTop matrix-data",
        "gridCells": [nx, ny],
        "horizontalSpacing_m": [args.dx, args.dy],
        "mode": args.mode,
        "prismOrVoxelCount": prism_count,
        "volumeSum_m3": round(vol, 2),
        "stlFacets": facets,
        "outerFacetEstimate": facet_estimate,
        "outStl": str(args.outStl),
        "mirrorY": args.mirrorY,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if args.outJson:
        args.outJson.parent.mkdir(parents=True, exist_ok=True)
        args.outJson.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
