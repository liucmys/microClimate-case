#!/usr/bin/env python3
"""
Build forest STL from one simplified per-species template.

Workflow:
1. Parse AOTI TreeList + projectdatabase.edb
2. Build one surface-only voxel shell STL per PLANT3D species
3. Optionally simplify template mesh
4. Instance template at every tree position to assemble forest STL
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

try:
    import pymeshlab  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    pymeshlab = None


@dataclass(frozen=True)
class TreeInst:
    plant_id: str
    i: int
    j: int
    k: int


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_grid_ny_from_inx(inx: Path) -> int:
    txt = read_text(inx)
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


def extract_plant_block(edb_text: str, plant_id: str) -> str:
    pid = re.escape(plant_id.strip())
    m = re.search(rf"<PLANT3D>\s*<ID>\s*{pid}\s*</ID>(.*?)</PLANT3D>", edb_text, flags=re.S)
    if not m:
        raise ValueError(f"PLANT3D id={plant_id!r} not found in EDB")
    return m.group(1)


def parse_plant3d_lad(block: str) -> tuple[float, int, int, list[tuple[int, int, int, float]]]:
    xy_m = re.search(r"<xy_cells>\s*(\d+)\s*</xy_cells>", block)
    zc_m = re.search(r"<z_cells>\s*(\d+)\s*</z_cells>", block)
    cs_m = re.search(r"<cellsize>\s*([0-9.]+)\s*</cellsize>", block)
    if not (xy_m and zc_m and cs_m):
        raise ValueError("Missing xy_cells / z_cells / cellsize in PLANT3D block")
    lad_m = re.search(r'<LAD-Profile[^>]*>(.*?)</LAD-Profile>', block, flags=re.S)
    if not lad_m:
        raise ValueError("Missing LAD-Profile in PLANT3D block")

    voxels: list[tuple[int, int, int, float]] = []
    for line in lad_m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("<"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        voxels.append((int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])))
    return float(cs_m.group(1)), int(xy_m.group(1)), int(zc_m.group(1)), voxels


def surface_faces_from_voxels(
    cellsize: float,
    xy_cells: int,
    voxels: list[tuple[int, int, int, float]],
    lad_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    occupied = {(i, j, k) for i, j, k, val in voxels if val > lad_eps}
    half = 0.5 * float(xy_cells) * cellsize
    vertex_index: dict[tuple[float, float, float], int] = {}
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def vid(point: tuple[float, float, float]) -> int:
        key = tuple(round(c, 6) for c in point)
        if key not in vertex_index:
            vertex_index[key] = len(vertices)
            vertices.append(key)
        return vertex_index[key]

    def add_tri(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> None:
        faces.append((vid(a), vid(b), vid(c)))

    for i, j, k in sorted(occupied):
        x0 = (i * cellsize) - half
        y0 = (j * cellsize) - half
        z0 = k * cellsize
        x1 = x0 + cellsize
        y1 = y0 + cellsize
        z1 = z0 + cellsize

        if (i, j, k - 1) not in occupied:
            add_tri((x0, y0, z0), (x1, y0, z0), (x1, y1, z0))
            add_tri((x0, y0, z0), (x1, y1, z0), (x0, y1, z0))
        if (i, j, k + 1) not in occupied:
            add_tri((x0, y0, z1), (x0, y1, z1), (x1, y1, z1))
            add_tri((x0, y0, z1), (x1, y1, z1), (x1, y0, z1))
        if (i, j - 1, k) not in occupied:
            add_tri((x0, y0, z0), (x0, y0, z1), (x1, y0, z1))
            add_tri((x0, y0, z0), (x1, y0, z1), (x1, y0, z0))
        if (i, j + 1, k) not in occupied:
            add_tri((x0, y1, z0), (x1, y1, z0), (x1, y1, z1))
            add_tri((x0, y1, z0), (x1, y1, z1), (x0, y1, z1))
        if (i - 1, j, k) not in occupied:
            add_tri((x0, y0, z0), (x0, y1, z0), (x0, y1, z1))
            add_tri((x0, y0, z0), (x0, y1, z1), (x0, y0, z1))
        if (i + 1, j, k) not in occupied:
            add_tri((x1, y0, z0), (x1, y0, z1), (x1, y1, z1))
            add_tri((x1, y0, z0), (x1, y1, z1), (x1, y1, z0))

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def simplify_mesh_with_pymeshlab(mesh: trimesh.Trimesh, ratio: float) -> trimesh.Trimesh:
    if pymeshlab is None:
        raise RuntimeError("pymeshlab not available in current Python environment")
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "template_in.stl"
        dst = Path(tmpdir) / "template_out.stl"
        mesh.export(str(src))
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(str(src))
        faces_before = ms.current_mesh().face_number()
        target = max(4, int(faces_before * ratio))
        ms.apply_filter(
            "meshing_decimation_quadric_edge_collapse",
            targetfacenum=target,
            preservenormal=True,
            preserveboundary=True,
            boundaryweight=1.0,
            optimalplacement=True,
            planarquadric=True,
            qualitythr=0.3,
            autoclean=True,
            selected=False,
        )
        ms.apply_filter("meshing_remove_duplicate_faces")
        ms.apply_filter("meshing_remove_duplicate_vertices")
        ms.apply_filter("meshing_repair_non_manifold_edges")
        ms.save_current_mesh(str(dst), binary=False)
        simplified = trimesh.load_mesh(str(dst), process=False)
        if not isinstance(simplified, trimesh.Trimesh):
            simplified = simplified.dump(concatenate=True)
        return simplified


def instantiate_forest(
    template_mesh: trimesh.Trimesh,
    trees: list[TreeInst],
    in_dx: float,
    in_dy: float,
    in_dz: float,
    z_offset: float,
) -> trimesh.Trimesh:
    base_vertices = template_mesh.vertices.view(np.ndarray)
    base_faces = template_mesh.faces.view(np.ndarray)
    nv = len(base_vertices)

    vertices_all = np.empty((len(trees) * nv, 3), dtype=np.float64)
    faces_all = np.empty((len(trees) * len(base_faces), 3), dtype=np.int64)

    for idx, tree in enumerate(trees):
        translation = np.array(
            [(tree.i + 0.5) * in_dx, (tree.j + 0.5) * in_dy, tree.k * in_dz + z_offset],
            dtype=np.float64,
        )
        voff = idx * nv
        foff = idx * len(base_faces)
        vertices_all[voff : voff + nv] = base_vertices + translation
        faces_all[foff : foff + len(base_faces)] = base_faces + voff

    return trimesh.Trimesh(vertices=vertices_all, faces=faces_all, process=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edb", type=Path, required=True)
    ap.add_argument("--treeList", type=Path, required=True)
    ap.add_argument("--inx", type=Path, default=None)
    ap.add_argument("--gridNy", type=int, default=250)
    ap.add_argument("--mirrorY", action="store_true")
    ap.add_argument("--inDx", type=float, default=4.0)
    ap.add_argument("--inDy", type=float, default=4.0)
    ap.add_argument("--inDz", type=float, default=4.0)
    ap.add_argument("--zOffset", type=float, default=0.0)
    ap.add_argument("--ladEps", type=float, default=1e-6)
    ap.add_argument("--simplifyRatio", type=float, default=0.30)
    ap.add_argument("--templateDir", type=Path, required=True)
    ap.add_argument("--forestOut", type=Path, required=True)
    ap.add_argument("--forestSimplifiedOut", type=Path, required=True)
    ap.add_argument("--summaryOut", type=Path, default=None)
    args = ap.parse_args()

    grid_ny = parse_grid_ny_from_inx(args.inx) if args.inx is not None else args.gridNy
    trees = parse_tree_list(args.treeList, mirror_y=args.mirrorY, grid_ny=grid_ny)
    if not trees:
        raise RuntimeError("No trees found in TreeList")

    edb_text = read_text(args.edb)
    species_counts = Counter(tree.plant_id for tree in trees)
    args.templateDir.mkdir(parents=True, exist_ok=True)

    template_meshes: dict[str, trimesh.Trimesh] = {}
    simplified_meshes: dict[str, trimesh.Trimesh] = {}
    template_stats: dict[str, dict[str, object]] = {}

    for plant_id in sorted(species_counts):
        block = extract_plant_block(edb_text, plant_id)
        cellsize, xy_cells, z_cells, voxels = parse_plant3d_lad(block)
        vertices, faces = surface_faces_from_voxels(cellsize, xy_cells, voxels, args.ladEps)
        template = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        template_meshes[plant_id] = template

        template_path = args.templateDir / f"{plant_id}_template.stl"
        template.export(str(template_path))

        simplified = simplify_mesh_with_pymeshlab(template, args.simplifyRatio)
        simplified_meshes[plant_id] = simplified
        simplified_path = args.templateDir / f"{plant_id}_template_simplified.stl"
        simplified.export(str(simplified_path))

        template_stats[plant_id] = {
            "count": species_counts[plant_id],
            "cellsize": cellsize,
            "xy_cells": xy_cells,
            "z_cells": z_cells,
            "voxels_nonzero": sum(1 for _, _, _, val in voxels if val > args.ladEps),
            "template_faces": int(len(template.faces)),
            "template_vertices": int(len(template.vertices)),
            "template_faces_simplified": int(len(simplified.faces)),
            "template_vertices_simplified": int(len(simplified.vertices)),
            "template_file": str(template_path),
            "template_simplified_file": str(simplified_path),
        }

    forest_parts = []
    forest_simplified_parts = []
    for plant_id in sorted(species_counts):
        plant_trees = [tree for tree in trees if tree.plant_id == plant_id]
        forest_parts.append(
            instantiate_forest(template_meshes[plant_id], plant_trees, args.inDx, args.inDy, args.inDz, args.zOffset)
        )
        forest_simplified_parts.append(
            instantiate_forest(
                simplified_meshes[plant_id], plant_trees, args.inDx, args.inDy, args.inDz, args.zOffset
            )
        )

    forest = trimesh.util.concatenate(forest_parts)
    forest_simplified = trimesh.util.concatenate(forest_simplified_parts)
    args.forestOut.parent.mkdir(parents=True, exist_ok=True)
    args.forestSimplifiedOut.parent.mkdir(parents=True, exist_ok=True)
    forest.export(str(args.forestOut))
    forest_simplified.export(str(args.forestSimplifiedOut))

    summary = {
        "sources": {
            "edb": str(args.edb),
            "treeList": str(args.treeList),
            "inx": str(args.inx) if args.inx is not None else None,
        },
        "tree_count": len(trees),
        "species_counts": dict(sorted(species_counts.items())),
        "mirror_y": args.mirrorY,
        "grid_ny": grid_ny,
        "spacing": {"inDx": args.inDx, "inDy": args.inDy, "inDz": args.inDz, "zOffset": args.zOffset},
        "simplify_ratio": args.simplifyRatio,
        "templates": template_stats,
        "forest_faces": int(len(forest.faces)),
        "forest_vertices": int(len(forest.vertices)),
        "forest_faces_simplified": int(len(forest_simplified.faces)),
        "forest_vertices_simplified": int(len(forest_simplified.vertices)),
        "forest_out": str(args.forestOut),
        "forest_simplified_out": str(args.forestSimplifiedOut),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if args.summaryOut is not None:
        args.summaryOut.parent.mkdir(parents=True, exist_ok=True)
        args.summaryOut.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
