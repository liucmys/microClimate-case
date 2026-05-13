#!/usr/bin/env python3
"""
Rebuild trees STL as ellipsoid crowns.

Two modes:
1. Mesh-component mode: infer one ellipsoid per connected/split STL component.
2. AOTI-direct mode: infer one ellipsoid per tree from TreeList + projectdatabase.edb.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


def component_to_ellipsoid(vertices: np.ndarray, subdivisions: int) -> trimesh.Trimesh | None:
    if vertices.shape[0] < 4:
        return None

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    ext = maxs - mins

    if np.any(ext <= 1e-9):
        return None

    center = 0.5 * (mins + maxs)
    radii = 0.5 * ext

    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    sphere.apply_scale(radii)
    sphere.apply_translation(center)
    return sphere


def split_vertices_by_xy_connectivity(
    vertices: np.ndarray,
    cell_size: float,
    merge_gap_cells: int,
) -> list[np.ndarray]:
    if vertices.shape[0] == 0:
        return []

    min_x = float(vertices[:, 0].min())
    min_y = float(vertices[:, 1].min())

    bins_to_vidx: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, v in enumerate(vertices):
        ix = int(math.floor((float(v[0]) - min_x) / cell_size))
        iy = int(math.floor((float(v[1]) - min_y) / cell_size))
        bins_to_vidx[(ix, iy)].append(i)

    occupied = set(bins_to_vidx.keys())
    visited: set[tuple[int, int]] = set()
    groups: list[np.ndarray] = []

    n = max(0, int(merge_gap_cells))
    neighbor_offsets = [
        (dx, dy)
        for dx in range(-1 - n, 2 + n)
        for dy in range(-1 - n, 2 + n)
        if not (dx == 0 and dy == 0)
    ]

    for start in occupied:
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        comp_bins = [start]
        while q:
            bx, by = q.popleft()
            for dx, dy in neighbor_offsets:
                nb = (bx + dx, by + dy)
                if nb in occupied and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
                    comp_bins.append(nb)

        idxs = []
        for b in comp_bins:
            idxs.extend(bins_to_vidx[b])
        groups.append(vertices[np.array(sorted(set(idxs)), dtype=np.int64)])

    return groups


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class TreeInst:
    plant_id: str
    i: int
    j: int
    k: int


def parse_grid_ny_from_inx(inx_path: Path) -> int:
    txt = read_text(inx_path)
    open_tag_m = re.search(r"<zTop[^>]*type=\"matrix-data\"[^>]*>", txt)
    if not open_tag_m:
        raise ValueError("Cannot find zTop matrix-data in INX")
    dj = re.search(r'dataJ="(\d+)"', open_tag_m.group(0))
    if not dj:
        raise ValueError("zTop tag missing dataJ")
    return int(dj.group(1))


def parse_tree_list(listx_path: Path, mirror_y: bool, grid_ny: int) -> list[TreeInst]:
    txt = read_text(listx_path)
    out: list[TreeInst] = []
    for m in re.finditer(r"<Tree_Position>(.*?)</Tree_Position>", txt, flags=re.DOTALL):
        block = m.group(1)
        mid = re.search(r"<databaseid>\s*([^<]+?)\s*</databaseid>", block)
        mi = re.search(r"<treeposi>\s*([-\d.]+)\s*</treeposi>", block)
        mj = re.search(r"<treeposj>\s*([-\d.]+)\s*</treeposj>", block)
        mk = re.search(r"<treeposk>\s*([-\d.]+)\s*</treeposk>", block)
        if not (mid and mi and mj and mk):
            continue
        j = int(float(mj.group(1)))
        if mirror_y:
            j = grid_ny - 1 - j
        out.append(
            TreeInst(
                plant_id=mid.group(1).strip(),
                i=int(float(mi.group(1))),
                j=j,
                k=int(float(mk.group(1))),
            )
        )
    return out


def extract_plant_dimensions(edb_text: str, plant_id: str) -> tuple[float, float]:
    pid = re.escape(plant_id.strip())
    m = re.search(rf"<PLANT3D>\s*<ID>\s*{pid}\s*</ID>(.*?)</PLANT3D>", edb_text, flags=re.S)
    if not m:
        raise ValueError(f"PLANT3D id={plant_id!r} not found in EDB")
    block = m.group(1)
    height_m = re.search(r"<Height>\s*([0-9.]+)\s*</Height>", block)
    width_m = re.search(r"<Width>\s*([0-9.]+)\s*</Width>", block)
    if not (height_m and width_m):
        raise ValueError(f"PLANT3D id={plant_id!r} missing Height/Width")
    return float(height_m.group(1)), float(width_m.group(1))


def build_from_aoti(args: argparse.Namespace) -> tuple[trimesh.Trimesh, dict]:
    grid_ny = parse_grid_ny_from_inx(args.inx) if args.inx is not None else args.gridNy
    trees = parse_tree_list(args.treeList, mirror_y=args.mirrorY, grid_ny=grid_ny)
    if not trees:
        raise RuntimeError("No trees found in TreeList")

    edb_text = read_text(args.edb)
    dims_cache: dict[str, tuple[float, float]] = {}
    ellipsoids = []
    species_counts: dict[str, int] = defaultdict(int)

    for tree in trees:
        if tree.plant_id not in dims_cache:
            dims_cache[tree.plant_id] = extract_plant_dimensions(edb_text, tree.plant_id)
        height, width = dims_cache[tree.plant_id]
        cx = (tree.i + 0.5) * args.inDx
        cy = (tree.j + 0.5) * args.inDy
        base_z = tree.k * args.inDz + args.zOffset
        center = np.array([cx, cy, base_z + 0.5 * height], dtype=np.float64)
        radii = np.array([0.5 * width, 0.5 * width, 0.5 * height], dtype=np.float64)
        sphere = trimesh.creation.icosphere(subdivisions=args.subdivisions, radius=1.0)
        sphere.apply_scale(radii)
        sphere.apply_translation(center)
        ellipsoids.append(sphere)
        species_counts[tree.plant_id] += 1

    out = trimesh.util.concatenate(ellipsoids)
    summary = {
        "mode": "aoti_direct",
        "sources": {
            "treeList": str(args.treeList),
            "edb": str(args.edb),
            "inx": str(args.inx) if args.inx is not None else None,
        },
        "tree_count": len(trees),
        "species_counts": dict(sorted(species_counts.items())),
        "grid_ny": grid_ny,
        "mirror_y": args.mirrorY,
        "spacing": {"inDx": args.inDx, "inDy": args.inDy, "inDz": args.inDz, "zOffset": args.zOffset},
        "dimensions_by_species": {
            pid: {"height": dims_cache[pid][0], "width": dims_cache[pid][1]}
            for pid in sorted(dims_cache)
        },
        "output_bounds": out.bounds.tolist(),
    }
    return out, summary


def build_from_mesh(args: argparse.Namespace) -> tuple[trimesh.Trimesh, dict]:
    mesh = trimesh.load_mesh(str(args.input), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)

    comps = mesh.split(only_watertight=False)
    comp_vertices: list[np.ndarray] = [c.vertices for c in comps if c.vertices.shape[0] > 0]
    if args.componentsGlob:
        comp_paths = sorted(Path(".").glob(args.componentsGlob))
        file_comps: list[np.ndarray] = []
        for p in comp_paths:
            m = trimesh.load_mesh(str(p), process=False)
            if not isinstance(m, trimesh.Trimesh):
                m = m.dump(concatenate=True)
            if m.vertices.shape[0] > 0:
                file_comps.append(m.vertices)
        if file_comps:
            comp_vertices = file_comps
    elif len(comp_vertices) <= 1:
        comp_vertices = split_vertices_by_xy_connectivity(mesh.vertices, args.xyCellSize, args.mergeGapCells)

    ellipsoids = []
    skipped = 0
    for verts in comp_vertices:
        if verts.shape[0] < args.minComponentVertices:
            skipped += 1
            continue
        e = component_to_ellipsoid(verts, args.subdivisions)
        if e is None:
            skipped += 1
            continue
        ellipsoids.append(e)

    if not ellipsoids:
        raise RuntimeError("No valid components converted to ellipsoids")

    out = trimesh.util.concatenate(ellipsoids)
    summary = {
        "mode": "mesh_components",
        "input": str(args.input),
        "components_total": len(comp_vertices),
        "components_converted": len(ellipsoids),
        "components_skipped": skipped,
        "input_faces": int(mesh.faces.shape[0]),
        "output_faces": int(out.faces.shape[0]),
        "subdivisions": args.subdivisions,
        "input_bounds": mesh.bounds.tolist(),
        "output_bounds": out.bounds.tolist(),
    }
    return out, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=None, help="Input trees STL")
    ap.add_argument("--output", type=Path, required=True, help="Output ellipsoid STL")
    ap.add_argument("--subdivisions", type=int, default=2, help="Icosphere subdivision level")
    ap.add_argument("--summary", type=Path, default=None, help="Optional JSON summary")
    ap.add_argument("--treeList", type=Path, default=None, help="AOTI TreeList.ListX")
    ap.add_argument("--edb", type=Path, default=None, help="AOTI projectdatabase.edb")
    ap.add_argument("--inx", type=Path, default=None, help="Optional AOTI.INX for mirrorY")
    ap.add_argument("--gridNy", type=int, default=250, help="Fallback ny when using --treeList")
    ap.add_argument("--mirrorY", action="store_true", help="Mirror tree j index using AOTI grid height")
    ap.add_argument("--inDx", type=float, default=4.0)
    ap.add_argument("--inDy", type=float, default=4.0)
    ap.add_argument("--inDz", type=float, default=4.0)
    ap.add_argument("--zOffset", type=float, default=0.0)
    ap.add_argument(
        "--componentsGlob",
        type=str,
        default=None,
        help="Optional glob for per-tree component meshes (eg. trees_repaired_*.obj)",
    )
    ap.add_argument(
        "--xyCellSize",
        type=float,
        default=2.0,
        help="XY grid size (m) for tree component splitting when componentsGlob is not provided.",
    )
    ap.add_argument(
        "--mergeGapCells",
        type=int,
        default=1,
        help="Merge neighboring XY components within this many grid cells.",
    )
    ap.add_argument(
        "--minComponentVertices",
        type=int,
        default=8,
        help="Minimum vertices in one XY component to generate an ellipsoid.",
    )
    args = ap.parse_args()

    if args.treeList is not None and args.edb is not None:
        out, summary = build_from_aoti(args)
    else:
        if args.input is None:
            raise RuntimeError("Either --input or both --treeList and --edb are required")
        out, summary = build_from_mesh(args)

    out.export(str(args.output))
    summary["output"] = str(args.output)
    summary["output_faces"] = int(out.faces.shape[0])
    print(json.dumps(summary, indent=2, ensure_ascii=True))

    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
