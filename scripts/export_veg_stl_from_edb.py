#!/usr/bin/env python3
"""
Build vegetation STL from ENVI-met Plant3D sparse LAD in projectdatabase.edb + TreeList positions.

ENVI-met stores the *actual* 3D leaf-area distribution as a sparematrix-3D inside each <PLANT3D>
block (not in Plants3D.SLDX, which is only a style catalog).  Output VEG *.EDX references a
binary *.EDT file which is often not shipped with the project; the EDB template is the portable
geometry source for crown shape.

Coordinate convention (matches spot-check against legacy trees.stl vertices):
  - Tree root cell (ri, rj, rk) uses ENVI horizontal spacing in_dx, in_dy (default 4 m).
  - Plant template uses cellsize (m) and xy_cells; horizontal center of template column (4,4)
    aligns with cell center ((ri+0.5)*in_dx, (rj+0.5)*in_dy).
  - Vertical: plant layer index zl from LAD rows maps to physical band [zl*cellsize, (zl+1)*cellsize)
    above z = rk * in_dz (flat terrain, rk=0).

Outputs:
  - trees_envi_plant3d.stl   (union of all placed LAD voxels, 1 m cubes)
  - Optional JSON summary next to STL

Compare with voxel pipeline: scripts/report_veg_geometry_comparison.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Set, Tuple, TextIO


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


@dataclass(frozen=True)
class TreeInst:
    plant_id: str
    i: int
    j: int
    k: int


def parse_tree_list(listx_path: Path) -> List[TreeInst]:
    txt = listx_path.read_text(encoding="utf-8", errors="replace")
    out: List[TreeInst] = []
    for m in re.finditer(r"<Tree_Position>(.*?)</Tree_Position>", txt, flags=re.DOTALL):
        block = m.group(1)
        mid = re.search(r"<databaseid>\s*([^<]+?)\s*</databaseid>", block)
        mi = re.search(r"<treeposi>\s*([-\d.]+)\s*</treeposi>", block)
        mj = re.search(r"<treeposj>\s*([-\d.]+)\s*</treeposj>", block)
        mk = re.search(r"<treeposk>\s*([-\d.]+)\s*</treeposk>", block)
        if not (mid and mi and mj and mk):
            continue
        pid = mid.group(1).strip()
        out.append(
            TreeInst(
                plant_id=pid,
                i=int(float(mi.group(1))),
                j=int(float(mj.group(1))),
                k=int(float(mk.group(1))),
            )
        )
    return out


def extract_plant_block(edb_text: str, plant_id: str) -> str:
    pid = re.escape(plant_id.strip())
    m = re.search(rf"<PLANT3D>\s*<ID>\s*{pid}\s*</ID>(.*?)</PLANT3D>", edb_text, flags=re.S)
    if not m:
        raise ValueError(f"PLANT3D id={plant_id!r} not found in EDB")
    return m.group(1)


def parse_plant3d_lad(block: str) -> Tuple[float, int, int, List[Tuple[int, int, int, float]]]:
    xy_m = re.search(r"<xy_cells>\s*(\d+)\s*</xy_cells>", block)
    zc_m = re.search(r"<z_cells>\s*(\d+)\s*</z_cells>", block)
    cs_m = re.search(r"<cellsize>\s*([0-9.]+)\s*</cellsize>", block)
    if not (xy_m and zc_m and cs_m):
        raise ValueError("Missing xy_cells / z_cells / cellsize in PLANT3D block")
    xy_cells = int(xy_m.group(1))
    z_cells = int(zc_m.group(1))
    cellsize = float(cs_m.group(1))
    lad_m = re.search(r'<LAD-Profile[^>]*>(.*?)</LAD-Profile>', block, flags=re.S)
    if not lad_m:
        raise ValueError("Missing LAD-Profile in PLANT3D block")
    voxels: List[Tuple[int, int, int, float]] = []
    for line in lad_m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("<"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        pi, pj, pz, val = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
        voxels.append((pi, pj, pz, val))
    return cellsize, xy_cells, z_cells, voxels


def world_boxes_for_tree(
    tree: TreeInst,
    cellsize: float,
    xy_cells: int,
    voxels: List[Tuple[int, int, int, float]],
    in_dx: float,
    in_dy: float,
    in_dz: float,
    z_offset: float,
    lad_eps: float,
) -> List[Tuple[float, float, float, float, float, float]]:
    half = 0.5 * float(xy_cells) * cellsize
    cx = (tree.i + 0.5) * in_dx
    cy = (tree.j + 0.5) * in_dy
    z0_ground = tree.k * in_dz + z_offset
    boxes = []
    for pi, pj, pz, val in voxels:
        if val <= lad_eps:
            continue
        x0 = cx + (pi + 0.5) * cellsize - half
        y0 = cy + (pj + 0.5) * cellsize - half
        z0 = z0_ground + pz * cellsize
        x1 = x0 + cellsize
        y1 = y0 + cellsize
        z1 = z0 + cellsize
        boxes.append((x0, y0, z0, x1, y1, z1))
    return boxes


def write_stl_boxes(out_path: Path, solid_name: str, boxes: List[Tuple[float, float, float, float, float, float]]) -> int:
    n = 0
    with out_path.open("w", encoding="utf-8") as fp:
        fp.write(f"solid {solid_name}\n")
        for x0, y0, z0, x1, y1, z1 in boxes:
            write_box_stl_triangles(fp, x0, y0, z0, x1, y1, z1)
            n += 12
        fp.write(f"endsolid {solid_name}\n")
    return n


def write_surface_stl_boxes(
    out_path: Path,
    solid_name: str,
    boxes: List[Tuple[float, float, float, float, float, float]],
) -> int:
    def facet(fp: TextIO, nx: float, ny: float, nz: float, a, b, c) -> None:
        fp.write(f"facet normal {nx} {ny} {nz}\n")
        fp.write("  outer loop\n")
        for vx, vy, vz in (a, b, c):
            fp.write(f"      vertex {vx} {vy} {vz}\n")
        fp.write("  endloop\n")
        fp.write("endfacet\n")

    if not boxes:
        out_path.write_text(f"solid {solid_name}\nendsolid {solid_name}\n", encoding="utf-8")
        return 0

    dx = boxes[0][3] - boxes[0][0]
    dy = boxes[0][4] - boxes[0][1]
    dz = boxes[0][5] - boxes[0][2]
    cells = {(round(b[0], 6), round(b[1], 6), round(b[2], 6)): b for b in boxes}
    n = 0
    with out_path.open("w", encoding="utf-8") as fp:
        fp.write(f"solid {solid_name}\n")
        for x0, y0, z0, x1, y1, z1 in boxes:
            if (round(x0, 6), round(y0, 6), round(z0 - dz, 6)) not in cells:
                facet(fp, 0, 0, -1, (x0, y0, z0), (x1, y0, z0), (x1, y1, z0))
                facet(fp, 0, 0, -1, (x0, y0, z0), (x1, y1, z0), (x0, y1, z0))
                n += 2
            if (round(x0, 6), round(y0, 6), round(z0 + dz, 6)) not in cells:
                facet(fp, 0, 0, 1, (x0, y0, z1), (x0, y1, z1), (x1, y1, z1))
                facet(fp, 0, 0, 1, (x0, y0, z1), (x1, y1, z1), (x1, y0, z1))
                n += 2
            if (round(x0, 6), round(y0 - dy, 6), round(z0, 6)) not in cells:
                facet(fp, 0, -1, 0, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1))
                facet(fp, 0, -1, 0, (x0, y0, z0), (x1, y0, z1), (x1, y0, z0))
                n += 2
            if (round(x0, 6), round(y0 + dy, 6), round(z0, 6)) not in cells:
                facet(fp, 0, 1, 0, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1))
                facet(fp, 0, 1, 0, (x0, y1, z0), (x1, y1, z1), (x0, y1, z1))
                n += 2
            if (round(x0 - dx, 6), round(y0, 6), round(z0, 6)) not in cells:
                facet(fp, -1, 0, 0, (x0, y0, z0), (x0, y1, z0), (x0, y1, z1))
                facet(fp, -1, 0, 0, (x0, y0, z0), (x0, y1, z1), (x0, y0, z1))
                n += 2
            if (round(x0 + dx, 6), round(y0, 6), round(z0, 6)) not in cells:
                facet(fp, 1, 0, 0, (x1, y0, z0), (x1, y0, z1), (x1, y1, z1))
                facet(fp, 1, 0, 0, (x1, y0, z0), (x1, y1, z1), (x1, y1, z0))
                n += 2
        fp.write(f"endsolid {solid_name}\n")
    return n


def box_key(b: Tuple[float, float, float, float, float, float], prec: int = 3) -> Tuple[float, ...]:
    return tuple(round(v, prec) for v in b)


def _grid_ny_from_inx(inx: Path) -> int:
    import importlib.util

    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("vsr_ny", root / "voxel_export_split_regions_topoSetDict.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vsr_ny"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _nx, ny, _zt = mod.parse_zTop_matrix(inx)
    return ny


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edb", type=Path, required=True)
    ap.add_argument("--treeList", type=Path, required=True, help="*.ListX under vegetation/static")
    ap.add_argument(
        "--inx",
        type=Path,
        default=None,
        help="Optional AOTI.INX: read dataJ (ny) for mirrorY; recommended with --mirrorY.",
    )
    ap.add_argument("--gridNy", type=int, default=250, help="ny if --inx not set (default 250).")
    ap.add_argument("--outStl", type=Path, default=Path("case_voxel/constant/triSurface/trees_envi_plant3d.stl"))
    ap.add_argument("--outJson", type=Path, default=None, help="Optional summary JSON path")
    ap.add_argument("--inDx", type=float, default=4.0)
    ap.add_argument("--inDy", type=float, default=4.0)
    ap.add_argument("--inDz", type=float, default=4.0)
    ap.add_argument("--zOffset", type=float, default=0.0, help="Global base elevation offset in meters.")
    ap.add_argument("--ladEps", type=float, default=1e-6)
    ap.add_argument("--dedupe", action="store_true", help="Merge identical world voxels (overlapping crowns)")
    ap.add_argument(
        "--surfaceOnly",
        action="store_true",
        help="Write only exposed voxel faces, removing internal faces between adjacent LAD cells.",
    )
    ap.add_argument(
        "--mirrorY",
        action="store_true",
        help="Use treepos j'=(ny-1-j) so crowns align with buildings_envi_ztop.stl (same as --mirrorY there).",
    )
    args = ap.parse_args()

    edb_text = args.edb.read_text(encoding="utf-8", errors="replace")
    trees = parse_tree_list(args.treeList)
    if not trees:
        print("No trees in ListX", file=sys.stderr)
        return 1

    by_id: Dict[str, int] = {}
    for t in trees:
        by_id[t.plant_id] = by_id.get(t.plant_id, 0) + 1

    templates: Dict[str, Tuple[float, int, int, List[Tuple[int, int, int, float]]]] = {}
    for pid in sorted(by_id.keys()):
        block = extract_plant_block(edb_text, pid)
        templates[pid] = parse_plant3d_lad(block)

    ny = _grid_ny_from_inx(args.inx) if args.inx else args.gridNy

    all_boxes: List[Tuple[float, float, float, float, float, float]] = []
    per_id_counts: Dict[str, int] = {}

    for t in trees:
        cellsize, xy_cells, _zc, vox = templates[t.plant_id]
        tt = replace(t, j=ny - 1 - t.j) if args.mirrorY else t
        bx = world_boxes_for_tree(tt, cellsize, xy_cells, vox, args.inDx, args.inDy, args.inDz, args.zOffset, args.ladEps)
        all_boxes.extend(bx)
        per_id_counts[t.plant_id] = per_id_counts.get(t.plant_id, 0) + len(bx)

    n_before = len(all_boxes)
    if args.dedupe:
        seen: Set[Tuple[float, ...]] = set()
        deduped: List[Tuple[float, float, float, float, float, float]] = []
        for b in all_boxes:
            k = box_key(b)
            if k in seen:
                continue
            seen.add(k)
            deduped.append(b)
        all_boxes = deduped

    args.outStl.parent.mkdir(parents=True, exist_ok=True)
    if args.surfaceOnly:
        facets = write_surface_stl_boxes(args.outStl, "trees_envi_plant3d_surface", all_boxes)
        note = "Geometry from EDB LAD-Profile sparematrix-3D; only exposed faces of 1m LAD cells."
    else:
        facets = write_stl_boxes(args.outStl, "trees_envi_plant3d", all_boxes)
        note = "Geometry from EDB LAD-Profile sparematrix-3D; 1m cubes per occupied cell."

    summary = {
        "sources": {"edb": str(args.edb), "treeList": str(args.treeList)},
        "treeCount": len(trees),
        "plantIdCounts": by_id,
        "templateVoxelsNonzero": {pid: sum(1 for v in templates[pid][3] if v[3] > args.ladEps) for pid in templates},
        "worldBoxesWritten": len(all_boxes),
        "worldBoxesBeforeDedupe": n_before,
        "stlFacets": facets,
        "dedupe": args.dedupe,
        "surfaceOnly": args.surfaceOnly,
        "note": note,
        "mirrorY": args.mirrorY,
        "gridNy": ny,
        "zOffset": args.zOffset,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if args.outJson:
        args.outJson.parent.mkdir(parents=True, exist_ok=True)
        args.outJson.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
