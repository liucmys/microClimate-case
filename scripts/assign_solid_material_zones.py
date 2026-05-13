#!/usr/bin/env python3
"""After splitMeshRegions: assign buildings wall/roof and multi-soil ground cellZones."""

from __future__ import annotations

import argparse
import json
import re
import sys
import bisect
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aoti_solid_zoning as asz  # noqa: E402


def matrix_counter(text: str, tag: str) -> Counter:
    m = re.search(fr"<{tag}[^>]*>(.*?)</{tag}>", text, flags=re.S)
    body = m.group(1) if m else ""
    vals = re.findall(r"[A-Za-z0-9_.-]+", body)
    return Counter(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--inx", type=Path, required=True)
    ap.add_argument(
        "--edx",
        type=Path,
        default=None,
        help="Optional ENVI AT EDX path; when provided, use its spacing_z for vertical mapping.",
    )
    ap.add_argument("--vegList", type=str, default="")
    ap.add_argument("--nx", type=int, required=True)
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--nz", type=int, required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dy", type=float, required=True)
    ap.add_argument("--dz", type=float, required=True)
    ap.add_argument("--inDx", type=float, default=4.0)
    ap.add_argument("--inDy", type=float, default=4.0)
    ap.add_argument("--inDz", type=float, default=4.0)
    ap.add_argument("--mirrorY", action="store_true")
    ap.add_argument("--groundLayers", type=int, default=1)
    ap.add_argument("--crownRadiusCells", type=int, default=2)
    ap.add_argument("--crownHeightCells", type=int, default=6)
    ap.add_argument("--zTopMode", choices=["value", "levels"], default="value")
    ap.add_argument("--zOffset", type=float, default=0.0, help="Global terrain/base elevation offset in meters.")
    ap.add_argument(
        "--stackStructuresOnGround",
        action="store_true",
        help="Place buildings/vegetation above groundLayers thickness.",
    )
    ap.add_argument("--metaOut", type=Path, default=None)
    args = ap.parse_args()

    case = args.case.resolve()
    vsr = asz.load_voxel_split_module(ROOT)

    inx_text = args.inx.read_text(encoding="utf-8", errors="replace")
    soil_counts = matrix_counter(inx_text, "ID_soilprofile")
    fallback_soil = asz.dominant_non_placeholder_soil(soil_counts)

    bld, gnd, ztop, soil_coarse = asz.compute_voxel_region_sets(
        vsr,
        args.inx,
        args.vegList,
        args.nx,
        args.ny,
        args.nz,
        args.dx,
        args.dy,
        args.dz,
        args.inDx,
        args.inDy,
        args.inDz,
        args.mirrorY,
        args.groundLayers,
        args.crownRadiusCells,
        args.crownHeightCells,
        args.zTopMode,
        args.zOffset,
        args.stackStructuresOnGround,
        z_edges=vsr.build_z_edges(vsr.parse_spacing_z(args.edx), args.nz) if args.edx else None,
    )

    b_mesh = case / "constant/buildings/polyMesh"
    g_mesh = case / "constant/ground/polyMesh"
    b_addr = b_mesh / "cellRegionAddressing"
    g_addr = g_mesh / "cellRegionAddressing"

    # Build z_edges once (used by both label-based and XYZ-based paths)
    z_edges = vsr.build_z_edges(vsr.parse_spacing_z(args.edx), args.nz) if args.edx else None
    if z_edges:
        ground_k_base = max(0, min(int(bisect.bisect_right(z_edges, args.zOffset) - 1), args.nz - 1))
    else:
        ground_k_base = max(0, min(int(args.zOffset // args.dz), args.nz - 1))

    b_addr_gz = b_mesh / "cellRegionAddressing.gz"
    g_addr_gz = g_mesh / "cellRegionAddressing.gz"
    if b_addr.exists() or b_addr_gz.exists() and g_addr.exists() or g_addr_gz.exists():
        # --- Label-based path (voxel splitMeshRegions) ---
        b_list = asz.read_label_list(b_addr)
        g_list = asz.read_label_list(g_addr)

        for li, g in enumerate(b_list):
            if g not in bld:
                raise SystemExit(f"buildings region cell {li} (global {g}) is not in ENVI building set")
        for li, g in enumerate(g_list):
            if g not in gnd:
                raise SystemExit(f"ground region cell {li} (global {g}) is not in ENVI ground set")

        wall, roof = asz.classify_buildings_wall_roof(
            b_list, bld, args.nx, args.ny, args.nz, args.dz,
            ztop, args.mirrorY, args.zTopMode, args.zOffset,
            args.groundLayers, args.stackStructuresOnGround, z_edges=z_edges,
        )
        g_zones = asz.classify_ground_by_soil(
            g_list, gnd, args.nx, args.ny, args.groundLayers,
            ground_k_base, soil_coarse, fallback_soil,
        )
        used_soils = asz.soil_ids_for_region_addressing(
            g_list, args.nx, args.ny, args.groundLayers, ground_k_base, soil_coarse, fallback_soil
        )
        n_b = len(b_list)
        n_g = len(g_list)
        if len(wall) + len(roof) != n_b:
            raise SystemExit(
                f"buildings wall+roof ({len(wall)}+{len(roof)}) != mesh cells ({n_b})"
            )
        g_total = sum(len(v) for v in g_zones.values())
        if g_total != n_g:
            raise SystemExit(f"ground soil cells {g_total} != mesh {n_g} zones={list(g_zones.keys())}")
    else:
        # --- XYZ-based path (extrudeMesh / snappyHexMesh) ---
        print("cellRegionAddressing not found, using XYZ-based cell classification")
        b_centers = asz.compute_cell_centers(b_mesh)
        g_centers = asz.compute_cell_centers(g_mesh)

        # Convert cell centers to equivalent global labels
        def to_label(xyz):
            return asz.xyz_to_global_label(
                xyz[0], xyz[1], xyz[2],
                args.nx, args.ny, args.nz, args.dx, args.dy, args.dz,
                args.mirrorY, args.zOffset, z_edges=z_edges,
            )

        b_list = [to_label(c) for c in b_centers]
        g_list = [to_label(c) for c in g_centers]

        wall, roof = asz.classify_buildings_wall_roof(
            b_list, bld, args.nx, args.ny, args.nz, args.dz,
            ztop, args.mirrorY, args.zTopMode, args.zOffset,
            args.groundLayers, args.stackStructuresOnGround, z_edges=z_edges,
        )
        g_zones = asz.classify_ground_by_soil(
            g_list, gnd, args.nx, args.ny, args.groundLayers,
            ground_k_base, soil_coarse, fallback_soil,
        )
        used_soils = asz.soil_ids_for_region_addressing(
            g_list, args.nx, args.ny, args.groundLayers, ground_k_base, soil_coarse, fallback_soil
        )
        n_b = len(b_list)
        n_g = len(g_list)
        # Verify wall+roof covers all cells (voxel path always passes)
        if len(wall) + len(roof) != n_b:
            # XYZ path: some cells may not map cleanly; assign unclassified to wall
            classified = set(wall) | set(roof)
            for idx in range(n_b):
                if idx not in classified:
                    wall.append(idx)
            wall.sort()
            print(f"  Note: {n_b - len(classified)} building cells unclassified, assigned to wall")
    # One material cellZone per cell: wall and roof partition buildings; do not add a
    # parent "buildings" zone (solver rejects cells in multiple material zones).
    asz.write_cellzones_gz(
        case,
        b_mesh,
        [
            ("buildings_wall", wall),
            ("buildings_roof", roof),
        ],
    )

    # Same for ground: only per-soil zones (transportProperties has no umbrella "ground").
    g_order = [(zname, g_zones[zname]) for zname in sorted(g_zones.keys())]
    asz.write_cellzones_gz(case, g_mesh, g_order)

    meta = {
        "buildings": {"nCells": n_b, "nWall": len(wall), "nRoof": len(roof)},
        "ground": {"nCells": n_g, "soilZoneCells": {k: len(v) for k, v in g_zones.items()}},
        "fallbackSoilId": fallback_soil,
        "soilIdsUsedOnGround": used_soils,
    }
    meta_path = args.metaOut or (case / "constant/solid_material_zones_meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
