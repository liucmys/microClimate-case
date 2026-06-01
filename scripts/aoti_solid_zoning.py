#!/usr/bin/env python3
"""Shared ENVI AOTI ↔ voxel OpenFOAM helpers: coarse zTop/soil, wall/roof split, zone names."""

from __future__ import annotations

import importlib.util
import bisect
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


def load_voxel_split_module(repo_root: Path):
    import sys

    path = repo_root / "scripts/voxel_export_split_regions_topoSetDict.py"
    name = "voxel_export_split_regions_for_zoning"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_id_soilprofile_matrix(inx_path: Path) -> Tuple[int, int, List[List[str]]]:
    txt = inx_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<ID_soilprofile[^>]*type=\"matrix-data\"[^>]*>(.*?)</ID_soilprofile>", txt, flags=re.DOTALL)
    if not m:
        raise ValueError("Cannot find <ID_soilprofile type=\"matrix-data\"> in INX")
    open_tag_m = re.search(r"<ID_soilprofile[^>]*type=\"matrix-data\"[^>]*>", txt)
    if not open_tag_m:
        raise ValueError("Cannot find ID_soilprofile opening tag")
    open_tag = open_tag_m.group(0)
    di = re.search(r'dataI="(\d+)"', open_tag)
    dj = re.search(r'dataJ="(\d+)"', open_tag)
    if not di or not dj:
        raise ValueError("ID_soilprofile tag missing dataI/dataJ")
    nx = int(di.group(1))
    ny = int(dj.group(1))
    tokens = [t.strip() for t in re.split(r"[,\s]+", m.group(1).strip()) if t.strip()]
    if len(tokens) != nx * ny:
        raise ValueError(f"ID_soilprofile size mismatch: got {len(tokens)}, expected {nx*ny}")
    rows: List[List[str]] = []
    it = iter(tokens)
    for _j in range(ny):
        rows.append([next(it) for _i in range(nx)])
    return nx, ny, rows


def resample_soil_to_coarse(
    soil_fine: List[List[str]],
    in_nx: int,
    in_ny: int,
    in_dx: float,
    in_dy: float,
    out_nx: int,
    out_ny: int,
    out_dx: float,
    out_dy: float,
) -> List[List[str]]:
    buckets: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    for j in range(in_ny):
        y = (j + 0.5) * in_dy
        J = int(y // out_dy)
        if J < 0 or J >= out_ny:
            continue
        row = soil_fine[j]
        for i in range(in_nx):
            sid = row[i].strip()
            x = (i + 0.5) * in_dx
            I = int(x // out_dx)
            if I < 0 or I >= out_nx:
                continue
            buckets[(I, J)][sid] += 1
    coarse = [["000000" for _ in range(out_nx)] for _ in range(out_ny)]
    for (I, J), ctr in buckets.items():
        coarse[J][I] = ctr.most_common(1)[0][0]
    return coarse


def global_label_to_ijk(label: int, nx: int, ny: int) -> Tuple[int, int, int]:
    k = label // (nx * ny)
    rem = label % (nx * ny)
    j = rem // nx
    i = rem % nx
    return i, j, k


def compute_cell_centers(poly_mesh_dir: Path) -> List[Tuple[float, float, float]]:
    """Read points/faces/owner from polyMesh and return cell center (x,y,z) for each cell.

    Works with any OpenFOAM mesh (voxel, snappy, extrudeMesh).
    """
    import gzip
    import numpy as np

    def _read_of(fp) -> str:
        if fp.suffix == ".gz":
            with gzip.open(fp, "rt", encoding="ascii", errors="replace") as f:
                return f.read()
        return fp.read_text(encoding="ascii", errors="replace")

    def _parse_vector_list(raw: str):
        m = re.search(r"(\d+)\s*\n\s*\(", raw)
        if not m:
            raise ValueError("Cannot parse vector list")
        n = int(m.group(1))
        start = raw.find("(", m.start()) + 1
        depth = 1
        end = start
        for i in range(start, len(raw)):
            if raw[i] == "(":
                depth += 1
            elif raw[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = raw[start:end]
        body_clean = body.replace("\n", " ").replace("(", "").replace(")", "")
        vals = [float(x) for x in body_clean.split() if x]
        if len(vals) != n * 3:
            raise ValueError(f"Expected {n*3} values, got {len(vals)}")
        return np.array(vals, dtype=np.float64).reshape(n, 3)

    def _extract_list_body(raw: str) -> Tuple[int, str]:
        m = re.search(r"\n\s*(\d+)\s*\n", raw)
        if not m:
            raise ValueError("Cannot parse list count")
        n = int(m.group(1))
        open_idx = raw.find("(", m.end())
        if open_idx < 0:
            raise ValueError("Cannot find list opening '('")
        depth = 0
        close_idx = -1
        for i in range(open_idx, len(raw)):
            ch = raw[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_idx = i
                    break
        if close_idx < 0:
            raise ValueError("Cannot find list closing ')'")
        return n, raw[open_idx + 1 : close_idx]

    def _parse_label_list(raw: str) -> List[int]:
        n, body_raw = _extract_list_body(raw)
        body = body_raw.strip()
        if not body:
            return []
        vals = [int(x) for x in re.findall(r"-?\d+", body)]
        if len(vals) != n:
            raise ValueError(f"label list size {len(vals)} != {n}")
        return vals

    def _parse_face_list(raw: str) -> List[List[int]]:
        """Parse OpenFOAM faceList from faces(.gz).

        Supports compact entries like `4(1 2 3 4)` and whitespace-separated variants.
        """
        n, body = _extract_list_body(raw)
        faces: List[List[int]] = []
        for fm in re.finditer(r"(\d+)\s*\(([^)]*)\)", body):
            n_pts = int(fm.group(1))
            ids = [int(x) for x in re.findall(r"-?\d+", fm.group(2))]
            if len(ids) == n_pts:
                faces.append(ids)
        if len(faces) != n:
            raise ValueError(f"face list size {len(faces)} != {n}")
        return faces

    points = _parse_vector_list(_read_of(poly_mesh_dir / "points.gz"))
    faces = _parse_face_list(_read_of(poly_mesh_dir / "faces.gz"))
    owner = _parse_label_list(_read_of(poly_mesh_dir / "owner.gz"))

    n_cells = max(owner) + 1
    cell_centers = np.zeros((n_cells, 3), dtype=np.float64)
    cell_face_counts = np.zeros(n_cells, dtype=np.int32)

    for face_idx, pt_ids in enumerate(faces):
        face_pts = points[pt_ids]
        centroid = face_pts.mean(axis=0)
        cell_id = owner[face_idx]
        cell_centers[cell_id] += centroid
        cell_face_counts[cell_id] += 1

    for c in range(n_cells):
        if cell_face_counts[c] > 0:
            cell_centers[c] /= cell_face_counts[c]

    return [(float(c[0]), float(c[1]), float(c[2])) for c in cell_centers]


def compute_cell_z_extents(poly_mesh_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-cell (z_min, z_max) from polyMesh points/faces/owner."""
    import gzip
    import numpy as np

    def _read_of(fp: Path) -> str:
        if fp.suffix == ".gz":
            with gzip.open(fp, "rt", encoding="ascii", errors="replace") as f:
                return f.read()
        return fp.read_text(encoding="ascii", errors="replace")

    def _parse_vector_list(raw: str):
        m = re.search(r"(\d+)\s*\n\s*\(", raw)
        if not m:
            raise ValueError("Cannot parse vector list")
        n = int(m.group(1))
        start = raw.find("(", m.start()) + 1
        depth = 1
        end = start
        for i in range(start, len(raw)):
            if raw[i] == "(":
                depth += 1
            elif raw[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = raw[start:end]
        body_clean = body.replace("\n", " ").replace("(", "").replace(")", "")
        vals = [float(x) for x in body_clean.split() if x]
        return np.array(vals, dtype=np.float64).reshape(n, 3)

    def _extract_list_body(raw: str) -> Tuple[int, str]:
        m = re.search(r"\n\s*(\d+)\s*\n", raw)
        if not m:
            raise ValueError("Cannot parse list count")
        n = int(m.group(1))
        open_idx = raw.find("(", m.end())
        depth = 0
        close_idx = -1
        for i in range(open_idx, len(raw)):
            if raw[i] == "(":
                depth += 1
            elif raw[i] == ")":
                depth -= 1
                if depth == 0:
                    close_idx = i
                    break
        return n, raw[open_idx + 1 : close_idx]

    def _parse_label_list(raw: str) -> List[int]:
        n, body_raw = _extract_list_body(raw)
        vals = [int(x) for x in re.findall(r"-?\d+", body_raw.strip())]
        if len(vals) != n:
            raise ValueError(f"label list size {len(vals)} != {n}")
        return vals

    def _parse_face_list(raw: str) -> List[List[int]]:
        n, body = _extract_list_body(raw)
        faces: List[List[int]] = []
        for fm in re.finditer(r"(\d+)\s*\(([^)]*)\)", body):
            n_pts = int(fm.group(1))
            ids = [int(x) for x in re.findall(r"-?\d+", fm.group(2))]
            if len(ids) == n_pts:
                faces.append(ids)
        if len(faces) != n:
            raise ValueError(f"face list size {len(faces)} != {n}")
        return faces

    points = _parse_vector_list(_read_of(poly_mesh_dir / "points.gz"))
    faces = _parse_face_list(_read_of(poly_mesh_dir / "faces.gz"))
    owner = _parse_label_list(_read_of(poly_mesh_dir / "owner.gz"))

    n_cells = max(owner) + 1
    z_min = np.full(n_cells, np.inf, dtype=np.float64)
    z_max = np.full(n_cells, -np.inf, dtype=np.float64)
    for face_idx, pt_ids in enumerate(faces):
        cell_id = owner[face_idx]
        zs = points[pt_ids, 2]
        z_min[cell_id] = min(z_min[cell_id], float(zs.min()))
        z_max[cell_id] = max(z_max[cell_id], float(zs.max()))
    return z_min, z_max


def xyz_to_ijk(
    x: float,
    y: float,
    z: float,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    mirror_y: bool,
    z_edges: List[float] | None = None,
) -> Tuple[int, int, int]:
    """Map world XYZ coordinate to coarse grid (i,j,k) indices.

    Returns (i,j,k) clamped to valid range. Negative coords map to 0.
    Domain ground is at z=0.
    """
    i = max(0, min(int(x / dx), nx - 1))
    j_raw = max(0, min(int(y / dy), ny - 1))
    j = (ny - 1 - j_raw) if mirror_y else j_raw
    if z_edges:
        k = max(0, min(int(__import__('bisect').bisect_right(z_edges, z) - 1), nz - 1))
    else:
        k = max(0, min(int(z / dz), nz - 1))
    return i, j, k


def xyz_to_global_label(
    x: float,
    y: float,
    z: float,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    mirror_y: bool,
    z_edges: List[float] | None = None,
) -> int:
    """Convert world XYZ to equivalent voxel global cell label."""
    i, j, k = xyz_to_ijk(x, y, z, nx, ny, nz, dx, dy, dz, mirror_y, z_edges)
    return i + nx * j + nx * ny * k


def building_column_top_k(
    i: int,
    j_mesh: int,
    nx: int,
    ny: int,
    nz: int,
    dz: float,
    ztop_coarse: List[List[float]],
    mirror_y: bool,
    z_top_mode: str,
    ground_layers: int = 0,
    stack_structures_on_ground: bool = False,
    z_edges: List[float] | None = None,
) -> int | None:
    j_z = (ny - 1 - j_mesh) if mirror_y else j_mesh
    z = ztop_coarse[j_z][i]
    if z <= 0:
        return None
    H = z if z_top_mode == "value" else z * dz
    k_base = 0
    if z_edges:
        k_struct = min(nz - 1, k_base + max(0, ground_layers)) if stack_structures_on_ground else k_base
        z_base = float(z_edges[k_struct]) if k_struct < len(z_edges) else float(z_edges[-1])
    else:
        k_struct = min(nz - 1, k_base + max(0, ground_layers)) if stack_structures_on_ground else k_base
        z_base = float(k_struct) * float(dz)
    H_top = z_base + H
    if H_top <= 0:
        return None
    if z_edges:
        # z_edges length = nz+1
        idx = bisect.bisect_right(z_edges, H_top) - 1
        if idx <= 0:
            return None
        return min(idx - 1, nz - 1)
    else:
        k_top = int(math.ceil(H_top / dz))
        k_top_m = min(k_top, nz)
        if k_top_m <= 0:
            return None
        return k_top_m - 1


def dominant_non_placeholder_soil(soil_counts: Counter) -> str:
    if not soil_counts:
        return "000000"
    mc = soil_counts.most_common()
    if mc[0][0] == "000000" and len(mc) > 1:
        return mc[1][0]
    return mc[0][0]


def ground_soil_zone_name(soil_id: str) -> str:
    return f"ground_soil_{soil_id.strip()}"


def compute_voxel_region_sets(
    vsr,
    inx_path: Path,
    veg_list: str,
    nx: int,
    ny: int,
    nz: int,
    out_dx: float,
    out_dy: float,
    out_dz: float,
    in_dx: float,
    in_dy: float,
    in_dz: float,
    mirror_y: bool,
    ground_layers: int,
    crown_radius: int,
    crown_height: int,
    z_top_mode: str,
    stack_structures_on_ground: bool = False,
    z_edges: List[float] | None = None,
) -> Tuple[Set[int], Set[int], List[List[float]], List[List[str]]]:
    in_nx, in_ny, ztop_fine = vsr.parse_zTop_matrix(inx_path)
    ztop = vsr.resample_ztop_to_coarse(
        ztop_fine,
        in_nx=in_nx,
        in_ny=in_ny,
        in_dx=in_dx,
        in_dy=in_dy,
        out_nx=nx,
        out_ny=ny,
        out_dx=out_dx,
        out_dy=out_dy,
    )
    k_base = 0
    if z_edges:
        k_struct = min(nz - 1, k_base + max(0, ground_layers)) if stack_structures_on_ground else k_base
        z_base_structures = float(z_edges[k_struct]) if k_struct < len(z_edges) else float(z_edges[-1])
    else:
        k_struct = min(nz - 1, k_base + max(0, ground_layers)) if stack_structures_on_ground else k_base
        z_base_structures = float(k_struct) * float(out_dz)
    bld = vsr.building_cells(
        ztop, nx, ny, nz, out_dz, z_top_mode, mirror_y, z_base_structures=z_base_structures, z_edges=z_edges
    )
    gnd: Set[int] = set()
    k_end = min(nz, k_base + max(0, ground_layers))
    for k in range(k_base, k_end):
        for j in range(ny):
            for i in range(nx):
                lab = vsr.cell_label(i, j, k, nx, ny)
                if lab not in bld:
                    gnd.add(lab)
    veg: Set[int] = set()
    if veg_list:
        roots = vsr.read_root_cells(vsr.iter_veg_list_paths(veg_list))
        veg = vsr.vegetation_cells(
            roots=roots,
            nx=nx,
            ny=ny,
            nz=nz,
            in_dx=in_dx,
            in_dy=in_dy,
            in_dz=in_dz,
            out_dx=out_dx,
            out_dy=out_dy,
            out_dz=out_dz,
            z_base_structures=z_base_structures,
            crown_radius_cells=crown_radius,
            crown_height_cells=crown_height,
        )
    veg = veg - bld - gnd

    snx, sny, soil_fine = parse_id_soilprofile_matrix(inx_path)
    if snx != in_nx or sny != in_ny:
        raise ValueError(f"ID_soilprofile grid {snx}x{sny} != zTop grid {in_nx}x{in_ny}")
    soil_coarse = resample_soil_to_coarse(
        soil_fine, in_nx, in_ny, in_dx, in_dy, nx, ny, out_dx, out_dy
    )
    return bld, gnd, ztop, soil_coarse


def classify_buildings_wall_roof(
    addressing: List[int],
    bld: Set[int],
    nx: int,
    ny: int,
    nz: int,
    dz: float,
    ztop_coarse: List[List[float]],
    mirror_y: bool,
    z_top_mode: str,
    ground_layers: int = 0,
    stack_structures_on_ground: bool = False,
    z_edges: List[float] | None = None,
) -> Tuple[List[int], List[int]]:
    wall: List[int] = []
    roof: List[int] = []
    for local_id, g in enumerate(addressing):
        if g not in bld:
            continue
        i, j, k = global_label_to_ijk(g, nx, ny)
        top_k = building_column_top_k(
            i,
            j,
            nx,
            ny,
            nz,
            dz,
            ztop_coarse,
            mirror_y,
            z_top_mode,
            ground_layers=ground_layers,
            stack_structures_on_ground=stack_structures_on_ground,
            z_edges=z_edges,
        )
        if top_k is None:
            continue
        if k == top_k:
            roof.append(local_id)
        else:
            wall.append(local_id)
    wall.sort()
    roof.sort()
    return wall, roof


def classify_ground_by_soil(
    addressing: List[int],
    gnd: Set[int],
    nx: int,
    ny: int,
    ground_layers: int,
    ground_k_base: int,
    soil_coarse: List[List[str]],
    fallback_soil: str,
) -> Dict[str, List[int]]:
    zones: Dict[str, List[int]] = defaultdict(list)
    for local_id, g in enumerate(addressing):
        if g not in gnd:
            continue
        i, j, k = global_label_to_ijk(g, nx, ny)
        if k < ground_k_base or k >= (ground_k_base + ground_layers):
            continue
        sid = soil_coarse[j][i].strip()
        if sid == "000000":
            sid = fallback_soil
        zones[ground_soil_zone_name(sid)].append(local_id)
    for labels in zones.values():
        labels.sort()
    return dict(zones)


def read_label_list(path: Path) -> List[int]:
    import gzip

    raw: str | None = None
    if path.exists():
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
                raw = f.read()
        else:
            raw = path.read_text(encoding="ascii", errors="replace")
    gz = path.parent / (path.name + ".gz")
    if raw is None and gz.exists():
        with gzip.open(gz, "rt", encoding="ascii", errors="replace") as f:
            raw = f.read()
    if raw is None:
        raise FileNotFoundError(path)
    m = re.search(r"\n\s*(\d+)\s*\n\s*\(\s*([\s\S]*?)\s*\)\s*;?\s*\n", raw)
    if not m:
        raise ValueError(f"Cannot parse labelList in {path}")
    n = int(m.group(1))
    body = m.group(2).strip()
    if not body:
        if n != 0:
            raise ValueError(f"labelList claims {n} entries but body empty")
        return []
    vals = [int(x) for x in re.findall(r"-?\d+", body)]
    if len(vals) != n:
        raise ValueError(f"labelList size {len(vals)} != {n}")
    return vals


def write_cellzones_gz(case_dir: Path, poly_mesh_dir: Path, zone_order: List[Tuple[str, List[int]]]) -> None:
    import gzip

    rel_loc = poly_mesh_dir.relative_to(case_dir)
    lines: List[str] = [
        "/*--------------------------------*- C++ -*----------------------------------*\\",
        "  =========                 |",
        "  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox",
        "   \\\\    /   O peration     | Website:  https://openfoam.org",
        "    \\\\  /    A nd           | Version:  8",
        "     \\\\/     M anipulation  |",
        "\\*---------------------------------------------------------------------------*/",
        "FoamFile",
        "{",
        "    version     2.0;",
        "    format      ascii;",
        "    class       regIOobject;",
        f'    location    "{rel_loc.as_posix()}";',
        "    object      cellZones;",
        "}",
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //",
        "",
        str(len(zone_order)),
        "(",
    ]
    for zname, labels in zone_order:
        lines.append(zname)
        lines.append("{")
        lines.append("    type cellZone;")
        lines.append("cellLabels      List<label>")
        lines.append(str(len(labels)))
        lines.append("(")
        lines.extend(str(x) for x in labels)
        lines.append(");")
        lines.append("}")
    lines.append(");")
    lines.append("")
    lines.append("// ************************************************************************* //")
    lines.append("")
    out = poly_mesh_dir / "cellZones.gz"
    data = "\n".join(lines).encode("ascii")
    with gzip.open(out, "wb", compresslevel=6) as f:
        f.write(data)
    # Remove uncompressed cellZones if present
    plain = poly_mesh_dir / "cellZones"
    if plain.exists():
        plain.unlink()


def unique_soil_ids_from_coarse(soil_coarse: List[List[str]]) -> List[str]:
    s: Set[str] = set()
    for row in soil_coarse:
        for v in row:
            t = v.strip()
            if t:
                s.add(t)
    return sorted(s)


def soil_ids_on_ground_cells(
    gnd: Set[int],
    nx: int,
    ny: int,
    ground_layers: int,
    ground_k_base: int,
    soil_coarse: List[List[str]],
    fallback_soil: str,
) -> List[str]:
    """Soil profile IDs on ENVI ground set (may differ from split ground after vegFromStl)."""
    ids: Set[str] = set()
    for g in gnd:
        i, j, k = global_label_to_ijk(g, nx, ny)
        if k < ground_k_base or k >= (ground_k_base + ground_layers):
            continue
        sid = soil_coarse[j][i].strip()
        if sid == "000000":
            sid = fallback_soil
        ids.add(sid)
    return sorted(ids)


def soil_ids_for_region_addressing(
    global_cell_labels: List[int],
    nx: int,
    ny: int,
    ground_layers: int,
    ground_k_base: int,
    soil_coarse: List[List[str]],
    fallback_soil: str,
) -> List[str]:
    """Soil IDs on cells in the splitMesh ground region (authoritative for transportProperties)."""
    ids: Set[str] = set()
    for g in global_cell_labels:
        i, j, k = global_label_to_ijk(g, nx, ny)
        if k < ground_k_base or k >= (ground_k_base + ground_layers):
            continue
        sid = soil_coarse[j][i].strip()
        if sid == "000000":
            sid = fallback_soil
        ids.add(sid)
    return sorted(ids)

