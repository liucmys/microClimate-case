#!/usr/bin/env python3
"""
Generate topoSetDict for 4-way split zones on a structured voxel mesh:
  - air
  - buildings
  - ground
  - vegetation
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Set, Tuple

import numpy as np


def parse_zTop_matrix(inx_path: Path) -> Tuple[int, int, List[List[float]]]:
    txt = inx_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'<zTop[^>]*type="matrix-data"[^>]*>(.*?)</zTop>', txt, flags=re.DOTALL)
    if not m:
        raise ValueError("Cannot find <zTop type=\"matrix-data\"> block in INX")
    open_tag_m = re.search(r'<zTop[^>]*type="matrix-data"[^>]*>', txt)
    if not open_tag_m:
        raise ValueError("Cannot find zTop opening tag")
    open_tag = open_tag_m.group(0)
    di = re.search(r'dataI="(\d+)"', open_tag)
    dj = re.search(r'dataJ="(\d+)"', open_tag)
    if not di or not dj:
        raise ValueError("zTop opening tag missing dataI/dataJ")
    nx = int(di.group(1))
    ny = int(dj.group(1))

    values: List[float] = []
    for token in re.split(r"[,\s]+", m.group(1).strip()):
        if token:
            values.append(float(token))
    if len(values) != nx * ny:
        raise ValueError(f"zTop matrix size mismatch: got {len(values)}, expected {nx*ny}")

    rows: List[List[float]] = []
    it = iter(values)
    for _j in range(ny):
        rows.append([next(it) for _i in range(nx)])
    return nx, ny, rows


def cell_label(i: int, j: int, k: int, nx: int, ny: int) -> int:
    return i + nx * j + nx * ny * k


@dataclass(frozen=True)
class RootCell:
    i: int
    j: int
    k: int


def iter_veg_list_paths(veg_list_arg: str) -> Iterable[Path]:
    p = Path(veg_list_arg)
    if p.is_dir():
        listx = sorted(p.glob("*TreeList*.ListX"))
        if listx:
            yield from listx
            return
        yield from sorted(p.glob("*.VEG_list"))
    else:
        yield p


def read_root_cells_from_listx(path: Path) -> List[RootCell]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    roots: List[RootCell] = []
    for m in re.finditer(r"<Tree_Position>(.*?)</Tree_Position>", txt, flags=re.DOTALL):
        block = m.group(1)
        mi = re.search(r"<treeposi>\s*([-\d.]+)\s*</treeposi>", block)
        mj = re.search(r"<treeposj>\s*([-\d.]+)\s*</treeposj>", block)
        mk = re.search(r"<treeposk>\s*([-\d.]+)\s*</treeposk>", block)
        if not (mi and mj and mk):
            continue
        roots.append(RootCell(i=int(float(mi.group(1))), j=int(float(mj.group(1))), k=int(float(mk.group(1)))))
    return roots


def read_root_cells(paths: Iterable[Path]) -> List[RootCell]:
    roots: List[RootCell] = []
    for path in paths:
        if path.suffix.lower() == ".listx":
            roots.extend(read_root_cells_from_listx(path))
    return roots


def vegetation_cells(
    roots: List[RootCell],
    nx: int,
    ny: int,
    nz: int,
    in_dx: float,
    in_dy: float,
    in_dz: float,
    out_dx: float,
    out_dy: float,
    out_dz: float,
    z_base_structures: float,
    crown_radius_cells: int,
    crown_height_cells: int,
) -> Set[int]:
    labels: Set[int] = set()
    r = max(0, crown_radius_cells)
    h = max(1, crown_height_cells)
    for rc in roots:
        x = (rc.i + 0.5) * in_dx
        y = (rc.j + 0.5) * in_dy
        z = (rc.k + 0.5) * in_dz + z_base_structures
        ii0 = int(x // out_dx)
        jj0 = int(y // out_dy)
        kk0 = int(z // out_dz)
        for dj in range(-r, r + 1):
            jj = jj0 + dj
            if jj < 0 or jj >= ny:
                continue
            for di in range(-r, r + 1):
                ii = ii0 + di
                if ii < 0 or ii >= nx:
                    continue
                for kk in range(max(0, kk0), min(nz, kk0 + h)):
                    labels.add(cell_label(ii, jj, kk, nx, ny))
    return labels


def resample_ztop_to_coarse(
    ztop_fine: List[List[float]],
    in_nx: int,
    in_ny: int,
    in_dx: float,
    in_dy: float,
    out_nx: int,
    out_ny: int,
    out_dx: float,
    out_dy: float,
) -> List[List[float]]:
    coarse = [[0.0 for _ in range(out_nx)] for _ in range(out_ny)]
    for j in range(in_ny):
        y = (j + 0.5) * in_dy
        J = int(y // out_dy)
        if J < 0 or J >= out_ny:
            continue
        row = ztop_fine[j]
        for i in range(in_nx):
            z = row[i]
            if z <= 0:
                continue
            x = (i + 0.5) * in_dx
            I = int(x // out_dx)
            if I < 0 or I >= out_nx:
                continue
            if z > coarse[J][I]:
                coarse[J][I] = z
    return coarse


def building_cells(
    ztop: List[List[float]],
    nx: int,
    ny: int,
    nz: int,
    dz: float,
    zTopMode: str,
    mirror_y: bool,
    z_base_structures: float = 0.0,
    z_edges: List[float] | None = None,
) -> Set[int]:
    out: Set[int] = set()
    for j in range(ny):
        jj = (ny - 1 - j) if mirror_y else j
        for i in range(nx):
            z = ztop[j][i]
            if z <= 0:
                continue
            H = z if zTopMode == "value" else z * dz
            H_top = z_base_structures + H
            if H_top <= 0:
                continue
            if z_edges:
                z_arr = np.array(z_edges)
                k_base = int(np.searchsorted(z_arr, z_base_structures, side="right") - 1)
                k_top = int(np.searchsorted(z_arr, H_top, side="right") - 1)
                k_base = max(0, min(k_base, nz - 1))
                k_top = max(0, min(k_top, nz - 1))
            else:
                k_base = int(math.floor(z_base_structures / dz))
                k_top = int(math.ceil(H_top / dz)) - 1
                k_base = max(0, min(k_base, nz - 1))
                k_top = max(0, min(k_top, nz - 1))
            if k_top < k_base:
                continue
            for k in range(k_base, k_top + 1):
                out.add(cell_label(i, jj, k, nx, ny))
    return out


def parse_spacing_z(edx_path: Path) -> List[float]:
    txt = edx_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<spacing_z>\s*([^<]+?)\s*</spacing_z>", txt, flags=re.S)
    if not m:
        raise ValueError(f"Cannot find <spacing_z> in {edx_path}")
    vals = [v.strip() for v in m.group(1).split(",") if v.strip()]
    return [float(v) for v in vals]


def build_z_edges(spacing_z: List[float], nz: int) -> List[float]:
    dz = spacing_z[:nz]
    if len(dz) != nz:
        raise ValueError(f"spacing_z length {len(spacing_z)} < nz {nz}")
    edges = [0.0]
    s = 0.0
    for v in dz:
        s += float(v)
        edges.append(s)
    return edges


def base_layer_index(z_offset: float, dz: float, nz: int, z_edges: List[float] | None = None) -> int:
    if nz <= 0:
        return 0
    if z_edges:
        idx = int(np.searchsorted(np.array(z_edges), z_offset, side="right") - 1)
    else:
        idx = int(math.floor(z_offset / dz))
    return max(0, min(idx, nz - 1))


def layer_lower_z(k: int, dz: float, z_edges: List[float] | None = None) -> float:
    if z_edges:
        if k <= 0:
            return 0.0
        if k >= len(z_edges):
            return float(z_edges[-1])
        return float(z_edges[k])
    return float(k) * float(dz)


def write_topoSetDict(out_path: Path, labels_air: List[int], labels_bld: List[int], labels_gnd: List[int], labels_veg: List[int]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines += [
        "/*--------------------------------*- C++ -*----------------------------------*\\",
        "| =========                 |                                                 |",
        "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |",
        "|  \\\\    /   O peration     |                                                 |",
        "|   \\\\  /    A nd           |                                                 |",
        "|    \\\\/     M anipulation  |                                                 |",
        "\\*---------------------------------------------------------------------------*/",
        "FoamFile",
        "{",
        "    version     2.0;",
        "    format      ascii;",
        "    class       dictionary;",
        "    object      topoSetDict;",
        "}",
        "// Auto-generated by scripts/voxel_export_split_regions_topoSetDict.py",
        "",
        "actions",
        "(",
    ]

    def emit_set_only(set_name: str, labels: List[int]) -> None:
        lines.extend(
            [
                "    {",
                f"        name    {set_name};",
                "        type    cellSet;",
                "        action  new;",
                "        source  labelToCell;",
                "        sourceInfo",
                "        {",
                "            value",
                "            (",
            ]
        )
        for lab in labels:
            lines.append(f"                {lab}")
        lines.extend(["            );", "        }", "    }"])

    emit_set_only("air", labels_air)
    emit_set_only("buildings", labels_bld)
    emit_set_only("ground", labels_gnd)
    emit_set_only("vegetation", labels_veg)
    lines += [");", "", "// ************************************************************************* //", ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inx", required=True, type=Path)
    ap.add_argument(
        "--edx",
        type=Path,
        default=None,
        help="Optional ENVI AT EDX path; when provided, use its spacing_z for vertical mapping.",
    )
    ap.add_argument("--vegList", type=str, default="")
    ap.add_argument("--nx", required=True, type=int)
    ap.add_argument("--ny", required=True, type=int)
    ap.add_argument("--nz", required=True, type=int)
    ap.add_argument("--dx", required=True, type=float)
    ap.add_argument("--dy", required=True, type=float)
    ap.add_argument("--dz", required=True, type=float)
    ap.add_argument("--inDx", type=float, default=4.0)
    ap.add_argument("--inDy", type=float, default=4.0)
    ap.add_argument("--inDz", type=float, default=4.0)
    ap.add_argument("--zTopMode", choices=["value", "levels"], default="value")
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--mirrorY",
        dest="mirrorY",
        action="store_true",
        help="Mirror building Y index when mapping zTop rows to output labels: j -> (ny-1-j).",
    )
    g.add_argument(
        "--no-mirrorY",
        dest="mirrorY",
        action="store_false",
        help="Keep original building Y index mapping (default).",
    )
    ap.set_defaults(mirrorY=False)
    ap.add_argument("--groundLayers", type=int, default=1)
    ap.add_argument(
        "--stackStructuresOnGround",
        action="store_true",
        help="Place buildings/vegetation above groundLayers thickness instead of starting at base elevation.",
    )
    ap.add_argument("--zOffset", type=float, default=0.0, help="Global terrain/base elevation offset in meters.")
    ap.add_argument("--crownRadiusCells", type=int, default=1)
    ap.add_argument("--crownHeightCells", type=int, default=3)
    ap.add_argument("--dictOut", required=True, type=Path)
    args = ap.parse_args()

    z_edges = None
    if args.edx is not None:
        spacing_z = parse_spacing_z(args.edx)
        z_edges = build_z_edges(spacing_z, args.nz)

    in_nx, in_ny, ztop_fine = parse_zTop_matrix(args.inx)
    ztop = resample_ztop_to_coarse(
        ztop_fine,
        in_nx=in_nx,
        in_ny=in_ny,
        in_dx=args.inDx,
        in_dy=args.inDy,
        out_nx=args.nx,
        out_ny=args.ny,
        out_dx=args.dx,
        out_dy=args.dy,
    )
    k_base = base_layer_index(args.zOffset, args.dz, args.nz, z_edges=z_edges)
    k_struct = min(args.nz - 1, k_base + max(0, args.groundLayers)) if args.stackStructuresOnGround else k_base
    z_base_structures = layer_lower_z(k_struct, args.dz, z_edges=z_edges)

    bld = building_cells(
        ztop,
        args.nx,
        args.ny,
        args.nz,
        args.dz,
        args.zTopMode,
        args.mirrorY,
        z_base_structures=z_base_structures,
        z_edges=z_edges,
    )

    gnd: Set[int] = set()
    k_end = min(args.nz, k_base + max(0, args.groundLayers))
    for k in range(k_base, k_end):
        for j in range(args.ny):
            for i in range(args.nx):
                lab = cell_label(i, j, k, args.nx, args.ny)
                if lab not in bld:
                    gnd.add(lab)

    veg: Set[int] = set()
    if args.vegList:
        roots = read_root_cells(iter_veg_list_paths(args.vegList))
        veg = vegetation_cells(
            roots=roots,
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            in_dx=args.inDx,
            in_dy=args.inDy,
            in_dz=args.inDz,
            out_dx=args.dx,
            out_dy=args.dy,
            out_dz=args.dz,
            z_base_structures=z_base_structures,
            crown_radius_cells=args.crownRadiusCells,
            crown_height_cells=args.crownHeightCells,
        )
    veg = veg - bld - gnd

    total = args.nx * args.ny * args.nz
    air = set(range(total)) - bld - gnd - veg

    # Diagnostic: report region k-ranges and cell counts
    def k_range(labels, nx, ny):
        if not labels:
            return (-1, -1)
        ks = [lab // (nx * ny) for lab in labels]
        return (min(ks), max(ks))
    def k_dist(labels, nx, ny):
        if not labels:
            return []
        ks = [lab // (nx * ny) for lab in labels]
        return [(k, ks.count(k)) for k in sorted(set(ks))]
    print(f"=== Region assignment diagnostics ===")
    print(f"stackStructuresOnGround: {args.stackStructuresOnGround}")
    print(f"groundLayers: {args.groundLayers}")
    print(f"k_base: {k_base}, k_struct: {k_struct}, z_base_structures: {z_base_structures:.3f}")
    if z_edges:
        print(f"z_edges[0:4]: {[f'{v:.2f}' for v in z_edges[:4]]} ...")
        print(f"z_edges[{k_struct}]: {z_edges[k_struct]:.2f} (ground surface)")
    else:
        print(f"dz: {args.dz}")
    for name, labels in [("ground", gnd), ("buildings", bld), ("vegetation", veg), ("air", air)]:
        kr = k_range(labels, args.nx, args.ny)
        print(f"  {name}: {len(labels)} cells, k=[{kr[0]}, {kr[1]}]")
    print(f"  total: {len(gnd)+len(bld)+len(veg)+len(air)} / {total}")

    write_topoSetDict(
        args.dictOut,
        labels_air=sorted(air),
        labels_bld=sorted(bld),
        labels_gnd=sorted(gnd),
        labels_veg=sorted(veg),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

