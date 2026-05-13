#!/usr/bin/env python3
"""Create ground_soil_* cellZones for extruded ground mesh using INX soil mapping.

Reads the extruded ground polyMesh, maps each cell's (x,y) center to the INX
soil profile grid, and writes cellZones.gz with one zone per soil type.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path


def parse_inx_soil(inx_path: Path):
    """Return (nx, ny, in_dx, in_dy, rows[ny][nx]) from INX ID_soilprofile matrix."""
    txt = inx_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"<ID_soilprofile[^>]*type=\"matrix-data\"[^>]*>(.*?)</ID_soilprofile>",
        txt,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError("Cannot find ID_soilprofile matrix-data in INX")
    open_tag = re.search(r"<ID_soilprofile[^>]*type=\"matrix-data\"[^>]*>", txt)
    assert open_tag
    di = int(re.search(r'dataI="(\d+)"', open_tag.group(0)).group(1))
    dj = int(re.search(r'dataJ="(\d+)"', open_tag.group(0)).group(1))
    tokens = [t.strip() for t in re.split(r"[,\s]+", m.group(1).strip()) if t.strip()]
    if len(tokens) != di * dj:
        raise ValueError(f"ID_soilprofile size mismatch: {len(tokens)} vs {di*dj}")
    rows = []
    it = iter(tokens)
    for _ in range(dj):
        rows.append([next(it) for _ in range(di)])
    return di, dj, 4.0, 4.0, rows  # INX grid is 4m resolution


def poly_cell_centers(mesh_dir: Path):
    """Return list of (x, y, z) cell centers from polyMesh."""
    points_path = mesh_dir / "points.gz"
    if not points_path.exists():
        points_path = mesh_dir / "points"
    faces_path = mesh_dir / "faces.gz"
    if not faces_path.exists():
        faces_path = mesh_dir / "faces"
    owner_path = mesh_dir / "owner.gz"
    if not owner_path.exists():
        owner_path = mesh_dir / "owner"

    def read_gz_or_text(p: Path) -> str:
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
                return f.read()
        return p.read_text(encoding="utf-8", errors="replace")

    ptxt = read_gz_or_text(points_path)
    ftxt = read_gz_or_text(faces_path)
    otxt = read_gz_or_text(owner_path)

    n_points = int(re.search(r"\n\s*(\d+)\s*\n\s*\(", ptxt).group(1))
    pts = []
    for m in re.finditer(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", ptxt):
        pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
        if len(pts) == n_points:
            break

    n_faces = int(re.search(r"\n\s*(\d+)\s*\n\s*\(", ftxt).group(1))
    faces = []
    for m in re.finditer(r"(\d+)\(([^)]*)\)", ftxt):
        faces.append([int(i) for i in m.group(2).split()])
        if len(faces) == n_faces:
            break

    n_cells = int(re.search(r"\n\s*(\d+)\s*\n\s*\(", otxt).group(1))
    # Build cell → faces mapping from owner
    cell_faces = defaultdict(list)
    for fi, own in enumerate(re.findall(r"\d+", otxt)):
        if fi >= n_faces:
            break
        cell_faces[int(own)].append(fi)

    centers = []
    for ci in range(n_cells):
        cfaces = cell_faces.get(ci, [])
        # Collect all points from all faces of this cell
        cell_pts = set()
        for fi in cfaces:
            if fi < len(faces):
                for pi in faces[fi]:
                    cell_pts.add(pi)
        if cell_pts:
            xs = sum(pts[p][0] for p in cell_pts) / len(cell_pts)
            ys = sum(pts[p][1] for p in cell_pts) / len(cell_pts)
            zs = sum(pts[p][2] for p in cell_pts) / len(cell_pts)
            centers.append((xs, ys, zs))
        else:
            centers.append((0.0, 0.0, 0.0))

    return centers


def main():
    ap = argparse.ArgumentParser(
        description="Create ground soil cellZones from extruded mesh + INX soil data"
    )
    ap.add_argument("--case", type=Path, required=True, help="Case directory")
    ap.add_argument("--inx", type=Path, required=True, help="Path to AOTI.INX")
    ap.add_argument("--mirrorY", action="store_true", help="Mirror Y coordinates (same as voxel scripts)")
    ap.add_argument(
        "--inDx", type=float, default=4.0, help="INX fine-grid dx (default 4m)"
    )
    ap.add_argument(
        "--inDy", type=float, default=4.0, help="INX fine-grid dy (default 4m)"
    )
    args = ap.parse_args()

    case_dir = args.case.resolve()
    mesh_dir = case_dir / "constant/ground/polyMesh"
    if not mesh_dir.exists():
        print(f"ERROR: ground polyMesh not found at {mesh_dir}", file=sys.stderr)
        sys.exit(1)

    inx_nx, inx_ny, inx_dx, inx_dy, soil_rows = parse_inx_soil(args.inx)
    in_dx = args.inDx
    in_dy = args.inDy

    centers = poly_cell_centers(mesh_dir)
    print(f"Read {len(centers)} ground cell centers")

    # Map each cell to soil ID
    cell_soil = {}
    for ci, (cx, cy, cz) in enumerate(centers):
        # Map (cx, cy) to INX fine-grid index
        inx_i = int(cx / in_dx)
        inx_j = int(cy / in_dy)
        if args.mirrorY:
            inx_j = inx_ny - 1 - inx_j
        inx_i = max(0, min(inx_i, inx_nx - 1))
        inx_j = max(0, min(inx_j, inx_ny - 1))
        soil_id = soil_rows[inx_j][inx_i]
        if soil_id == "000000":  # placeholder → use fallback
            # Find most common non-placeholder neighbor or global dominant
            soil_id = "0000GG"
        cell_soil[ci] = soil_id

    # Group cells by soil ID
    soil_cells = defaultdict(list)
    for ci, sid in cell_soil.items():
        soil_cells[sid].append(ci)

    # Remove old cellZones if exists
    cz_path = mesh_dir / "cellZones.gz"
    plain_cz = mesh_dir / "cellZones"
    for p in (cz_path, plain_cz):
        if p.exists():
            p.unlink()

    # Write cellZones
    n_zones = len(soil_cells)
    zone_names = sorted(soil_cells.keys())

    lines = [
        "/*--------------------------------*- C++ -*----------------------------------*\\",
        "FoamFile",
        "{",
        "    version     2.0;",
        "    format      ascii;",
        "    class       regIOobject;",
        '    location    "constant/ground/polyMesh";',
        "    object      cellZones;",
        "}",
        f"{n_zones}",
        "(",
    ]
    for sid in zone_names:
        cells = soil_cells[sid]
        zone_name = f"ground_soil_{sid}"
        lines.append(zone_name)
        lines.append("{")
        lines.append("    type cellZone;")
        lines.append(f"    cellLabels      List<int>")
        lines.append(f"    {len(cells)}")
        lines.append("    (")
        for c in cells:
            lines.append(f"        {c}")
        lines.append("    )")
        lines.append("    ;")
        lines.append("}")

    lines.append(")")
    lines.append("")

    with gzip.open(cz_path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines))

    used = sorted(soil_cells.keys())
    print(f"Created {n_zones} ground soil cellZones: {used}")
    for sid in zone_names:
        print(f"  ground_soil_{sid}: {len(soil_cells[sid])} cells")

    # Also output used soil IDs for transportProperties update
    soil_json = case_dir / "constant/ground_soil_zones_meta.json"
    soil_json.write_text(
        __import__("json").dumps(
            {"soilIds": used, "cellCounts": {sid: len(soil_cells[sid]) for sid in zone_names}},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
