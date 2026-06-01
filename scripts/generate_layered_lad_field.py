#!/usr/bin/env python3
"""Generate case-local LAD field from STL masks, cached reference inputs, or canopy layout."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_solid_zoning import compute_cell_centers, compute_cell_z_extents
from scripts.case_input_utils import load_canopy_layout, load_canopy_model, parse_blockmesh_bounds

EXIT_FALLBACK_SET_FIELDS = 20


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--canopy-model", type=Path, required=True)
    ap.add_argument("--canopy-layout", type=Path, required=True)
    ap.add_argument("--start-time", default="25200")
    ap.add_argument("--grid-dx", type=float, default=4.0)
    ap.add_argument("--grid-dy", type=float, default=4.0)
    ap.add_argument("--tree-list", type=Path, default=None)
    ap.add_argument("--edb", type=Path, default=None)
    ap.add_argument("--inx", type=Path, default=None)
    ap.add_argument("--tree-stl", type=Path, default=None)
    ap.add_argument("--grass-stl", type=Path, default=None)
    ap.add_argument("--grass-z1", type=float, default=None)
    ap.add_argument("--grass-lad", type=float, default=None)
    ap.add_argument(
        "--lad-source",
        choices=("stl", "reference", "layout"),
        default=None,
        help="LAD source mode (default: LAD_SOURCE_MODE or USE_STL_VEG from case_config.env)",
    )
    return ap.parse_args()


def resolve_lad_source_mode(args: argparse.Namespace) -> str:
    if args.lad_source is not None:
        return args.lad_source
    env_mode = os.environ.get("LAD_SOURCE_MODE", "").strip().lower()
    if env_mode in {"stl", "reference", "layout"}:
        return env_mode
    if os.environ.get("USE_STL_VEG", "0").strip() in {"1", "true", "yes"}:
        return "stl"
    return "reference"


def replace_veg_coeff_value(text: str, key: str, value: float) -> str:
    return re.sub(
        rf"(^\s*{re.escape(key)}\s+{re.escape(key)}\s+\[[^\]]+\]\s+)([0-9.eE+-]+)(;)",
        rf"\g<1>{value:.3f}\g<3>",
        text,
        flags=re.M,
    )


def update_vegetation_properties(path: Path, model: dict) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    text = replace_veg_coeff_value(text, "H", float(model["H"]))
    text = replace_veg_coeff_value(text, "kc", float(model["kc"]))
    path.write_text(text, encoding="utf-8")


def update_setfields_fallback(path: Path, fallback_lad: float) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    updated = re.sub(
        r"(zone\s+trees\s*;\s*fieldValues\s*\(\s*volScalarFieldValue\s+LAD\s+)([0-9.]+)",
        rf"\g<1>{fallback_lad:.3f}",
        text,
        count=1,
        flags=re.S,
    )
    if updated != text:
        path.write_text(updated, encoding="utf-8")


def write_internal_nonuniform_scalar(path: Path, values: np.ndarray) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    body = "\n".join(f"{float(v):.9g}" for v in values)
    repl = f"internalField   nonuniform List<scalar>\n{values.size}\n(\n{body}\n)\n;"
    text, count = re.subn(
        r"internalField\s+(?:uniform\s+[^;]+|nonuniform\s+List<scalar>\s+\d+\s*\(.*?\)\s*)\s*;",
        repl,
        text,
        count=1,
        flags=re.S,
    )
    if count == 0:
        raise ValueError(f"Failed to replace internalField in {path}")
    path.write_text(text, encoding="utf-8")


def sync_start_time_lad(case_dir: Path, start_time: str) -> None:
    start_air = case_dir / start_time / "air"
    start_air.mkdir(parents=True, exist_ok=True)
    shutil.copy2(case_dir / "0" / "air" / "LAD", start_air / "LAD")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def auto_reference_paths(case_dir: Path) -> dict[str, Path | None]:
    ref_dir = case_dir / "constant" / "case_inputs" / "reference"
    veg_dir = ref_dir / "vegetation_static"
    tree_list = next(iter(sorted(veg_dir.glob("*.ListX"))), None) if veg_dir.exists() else None
    return {
        "inx": (ref_dir / "AOTI.INX") if (ref_dir / "AOTI.INX").exists() else None,
        "edb": (ref_dir / "projectdatabase.edb") if (ref_dir / "projectdatabase.edb").exists() else None,
        "tree_list": tree_list,
    }


def parse_tree_entries(path: Path) -> list[dict[str, int | str]]:
    text = read_text(path)
    ids = [item.strip() for item in re.findall(r"<databaseid>\s*([^<\s]+)\s*</databaseid>", text)]
    is_ = [int(value) for value in re.findall(r"<treeposi>\s*(\d+)\s*</treeposi>", text)]
    js = [int(value) for value in re.findall(r"<treeposj>\s*(\d+)\s*</treeposj>", text)]
    if not (len(ids) == len(is_) == len(js)):
        raise RuntimeError("TreeList databaseid/treeposi/treeposj count mismatch")
    return [{"species": species, "i": i_val, "j": j_val} for species, i_val, j_val in zip(ids, is_, js)]


def extract_plant_block(edb_text: str, plant_id: str) -> str:
    match = re.search(
        fr"<PLANT3D>\s*<ID>\s*{re.escape(plant_id)}\s*</ID>(.*?)</PLANT3D>",
        edb_text,
        flags=re.S,
    )
    if not match:
        raise RuntimeError(f"PLANT3D block not found for species {plant_id}")
    return match.group(0)


def parse_sparse_runs(block: str) -> tuple[float, dict[int, list[tuple[int, int, int, float]]]]:
    xy_cells = int(re.search(r"<xy_cells>\s*(\d+)\s*</xy_cells>", block).group(1))
    local_center = (xy_cells - 1) / 2.0
    match = re.search(r"<LAD-Profile[^>]*>(.*?)</LAD-Profile>", block, flags=re.S)
    if not match:
        raise RuntimeError("LAD-Profile missing")
    rows: dict[int, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        i_str, j_str, k_str, value_str = [part.strip() for part in line.split(",")]
        rows[int(k_str)][int(j_str)].append((int(i_str), float(value_str)))

    runs_by_layer: dict[int, list[tuple[int, int, int, float]]] = {}
    for k_val, by_row in rows.items():
        layer_runs: list[tuple[int, int, int, float]] = []
        for j_val in sorted(by_row):
            vals = sorted(by_row[j_val], key=lambda item: item[0])
            start_i = vals[0][0]
            prev_i = vals[0][0]
            run_val = vals[0][1]
            for i_val, lad_val in vals[1:]:
                if i_val == prev_i + 1 and abs(lad_val - run_val) < 1.0e-12:
                    prev_i = i_val
                    continue
                layer_runs.append((j_val, start_i, prev_i, run_val))
                start_i = prev_i = i_val
                run_val = lad_val
            layer_runs.append((j_val, start_i, prev_i, run_val))
        runs_by_layer[k_val] = layer_runs
    return local_center, runs_by_layer


def parse_simple_plants_runs(path: Path, target_code: str) -> list[tuple[int, int, int]]:
    text = read_text(path)
    match = re.search(
        r"<simpleplants2D>\s*<ID_plants1D[^>]*dataI=\"(\d+)\"[^>]*dataJ=\"(\d+)\"[^>]*>(.*?)</ID_plants1D>\s*</simpleplants2D>",
        text,
        flags=re.S,
    )
    if not match:
        return []
    data_i = int(match.group(1))
    data_j = int(match.group(2))
    raw_lines = [line.strip() for line in match.group(3).splitlines() if line.strip()]
    matrix: list[list[str]] = []
    for line in raw_lines:
        cols = [item.strip() for item in line.split(",")]
        if len(cols) != data_i:
            raise RuntimeError(f"simpleplants2D column mismatch: expected {data_i}, got {len(cols)}")
        matrix.append(cols)
    if len(matrix) != data_j:
        raise RuntimeError(f"simpleplants2D row mismatch: expected {data_j}, got {len(matrix)}")

    runs: list[tuple[int, int, int]] = []
    for j_idx, row in enumerate(matrix):
        start_i: int | None = None
        prev_i: int | None = None
        for i_idx, code in enumerate(row):
            if code == target_code:
                if start_i is None:
                    start_i = prev_i = i_idx
                elif i_idx == prev_i + 1:
                    prev_i = i_idx
                else:
                    runs.append((j_idx, start_i, prev_i))
                    start_i = prev_i = i_idx
            elif start_i is not None:
                runs.append((j_idx, start_i, prev_i))
                start_i = prev_i = None
        if start_i is not None:
            runs.append((j_idx, start_i, prev_i))
    return runs


def build_stl_band_mask(
    stl_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bands: list[tuple[float, float]],
    dx: float,
    dy: float,
    *,
    z_min: np.ndarray | None = None,
    z_max: np.ndarray | None = None,
) -> dict[tuple[float, float], np.ndarray]:
    mesh = trimesh.load_mesh(stl_path, process=False)
    verts = np.asarray(mesh.vertices)
    masks: dict[tuple[float, float], np.ndarray] = {}
    for z0, z1 in bands:
        vz = verts[(verts[:, 2] >= z0) & (verts[:, 2] < z1)]
        mask = np.zeros_like(x, dtype=bool)
        if vz.size == 0:
            masks[(z0, z1)] = mask
            continue
        occupied = {
            (int(i_val), int(j_val))
            for i_val, j_val in zip(np.floor(vz[:, 0] / dx).astype(int), np.floor(vz[:, 1] / dy).astype(int))
        }
        cell_ix = np.floor(x / dx).astype(int)
        cell_iy = np.floor(y / dy).astype(int)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                halo = {(i_val + di, j_val + dj) for i_val, j_val in occupied}
                mask |= np.array([(i_val, j_val) in halo for i_val, j_val in zip(cell_ix, cell_iy)], dtype=bool)
        if z_min is not None and z_max is not None:
            mask &= cells_intersecting_z_band(z_min, z_max, z0, z1)
        else:
            mask &= (z >= z0) & (z < z1)
        masks[(z0, z1)] = mask
    return masks


def build_stl_xy_occupied(
    stl_path: Path,
    z0: float,
    z1: float,
    dx: float,
    dy: float,
) -> set[tuple[int, int]]:
    """Horizontal footprint from STL vertices whose z lies in [z0, z1)."""
    mesh = trimesh.load_mesh(stl_path, process=False)
    verts = np.asarray(mesh.vertices)
    vz = verts[(verts[:, 2] >= z0) & (verts[:, 2] < z1)]
    if vz.size == 0:
        return set()
    occupied = {
        (int(i_val), int(j_val))
        for i_val, j_val in zip(np.floor(vz[:, 0] / dx).astype(int), np.floor(vz[:, 1] / dy).astype(int))
    }
    halo: set[tuple[int, int]] = set()
    for i_val, j_val in occupied:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                halo.add((i_val + di, j_val + dj))
    return halo


def mask_cells_from_xy_occupied(
    x: np.ndarray,
    y: np.ndarray,
    occupied: set[tuple[int, int]],
    dx: float,
    dy: float,
) -> np.ndarray:
    if not occupied:
        return np.zeros_like(x, dtype=bool)
    cell_ix = np.floor(x / dx).astype(int)
    cell_iy = np.floor(y / dy).astype(int)
    return np.array([(i_val, j_val) in occupied for i_val, j_val in zip(cell_ix, cell_iy)], dtype=bool)


def cells_intersecting_z_band(
    z_min: np.ndarray,
    z_max: np.ndarray,
    z0: float,
    z1: float,
) -> np.ndarray:
    """True where the cell span overlaps [z0, z1)."""
    return (z_max > z0) & (z_min < z1)


def build_grass_stl_cell_mask(
    grass_stl: Path,
    x: np.ndarray,
    y: np.ndarray,
    z_min: np.ndarray,
    z_max: np.ndarray,
    z0: float,
    z1: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Grass STL XY footprint + vertical intersection (snappy-safe, no INX)."""
    occupied = build_stl_xy_occupied(grass_stl, z0, z1, dx, dy)
    xy = mask_cells_from_xy_occupied(x, y, occupied, dx, dy)
    return xy & cells_intersecting_z_band(z_min, z_max, z0, z1)


def build_lad_values_from_reference(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    tree_entries: list[dict[str, int | str]],
    species_runs: dict[str, tuple[float, dict[int, list[tuple[int, int, int, float]]]]],
    grass_runs: list[tuple[int, int, int]],
    grass_z1: float,
    grass_lad: float,
    dx: float,
    dy: float,
    tree_stl: Path | None,
    grass_stl: Path | None,
) -> tuple[np.ndarray, dict]:
    lad_sum = np.zeros_like(x, dtype=float)
    lad_wgt = np.zeros_like(x, dtype=float)

    x0_cell = x - 0.5 * dx
    x1_cell = x + 0.5 * dx
    y0_cell = y - 0.5 * dy
    y1_cell = y + 0.5 * dy

    all_tree_bands = sorted(
        {
            (float(k_val), float(k_val + 1))
            for _species, (_local_center, runs_by_layer) in species_runs.items()
            for k_val in runs_by_layer
        }
    )
    tree_masks = (
        build_stl_band_mask(tree_stl, x, y, z, all_tree_bands, dx, dy)
        if tree_stl is not None and tree_stl.exists() and all_tree_bands
        else {}
    )
    grass_band = (0.0, float(grass_z1))
    grass_masks = (
        build_stl_band_mask(grass_stl, x, y, z, [grass_band], dx, dy)
        if grass_stl is not None and grass_stl.exists()
        else {}
    )

    x_offset = 0.5 * dx
    y_offset = 0.5 * dy
    grass_y_mirror = 1000.0

    for entry in tree_entries:
        species = str(entry["species"]).strip()
        if species not in species_runs:
            continue
        local_center, runs_by_layer = species_runs[species]
        xc = int(entry["i"]) * dx + x_offset
        yc = int(entry["j"]) * dy + y_offset
        for k_val, runs in runs_by_layer.items():
            z0 = float(k_val)
            z1 = float(k_val + 1)
            zmask = (z >= z0) & (z < z1)
            if (z0, z1) in tree_masks:
                zmask &= tree_masks[(z0, z1)]
            if not np.any(zmask):
                continue
            for row_j, i0, i1, run_val in runs:
                xmin = xc + (i0 - local_center - 0.5)
                xmax = xc + (i1 - local_center + 0.5)
                ymin = yc + (row_j - local_center - 0.5)
                ymax = yc + (row_j - local_center + 0.5)
                cand = zmask & (x1_cell > xmin) & (x0_cell < xmax) & (y1_cell > ymin) & (y0_cell < ymax)
                if not np.any(cand):
                    continue
                idx = np.where(cand)[0]
                ox = np.minimum(x1_cell[idx], xmax) - np.maximum(x0_cell[idx], xmin)
                oy = np.minimum(y1_cell[idx], ymax) - np.maximum(y0_cell[idx], ymin)
                overlap = np.clip(ox, 0.0, None) * np.clip(oy, 0.0, None)
                good = overlap > 0.0
                if np.any(good):
                    idx2 = idx[good]
                    weights = overlap[good]
                    lad_sum[idx2] += run_val * weights
                    lad_wgt[idx2] += weights

    lad = np.zeros_like(x, dtype=float)
    nonzero = lad_wgt > 0.0
    lad[nonzero] = lad_sum[nonzero] / lad_wgt[nonzero]

    for j_idx, i0, i1 in grass_runs:
        xmin = i0 * dx
        xmax = (i1 + 1) * dx
        ymin = grass_y_mirror - (j_idx + 1) * dy
        ymax = grass_y_mirror - j_idx * dy
        cand = (
            (z >= 0.0)
            & (z < grass_z1)
            & (x1_cell > xmin)
            & (x0_cell < xmax)
            & (y1_cell > ymin)
            & (y0_cell < ymax)
            & (lad <= 1.0e-12)
        )
        if grass_band in grass_masks:
            cand &= grass_masks[grass_band]
        if np.any(cand):
            lad[cand] = grass_lad

    meta = {
        "mode": "reference_overlap",
        "n_nonzero": int(np.count_nonzero(lad > 1.0e-9)),
        "mean_nonzero": float(lad[lad > 1.0e-9].mean()) if np.any(lad > 1.0e-9) else 0.0,
        "max": float(lad.max()) if lad.size else 0.0,
        "tree_overlap_cells": int(np.count_nonzero(nonzero)),
        "tree_stl_masked_cells": int(np.count_nonzero(np.logical_or.reduce(list(tree_masks.values())))) if tree_masks else 0,
        "grass_stl_masked_cells": int(np.count_nonzero(grass_masks[grass_band])) if grass_band in grass_masks else 0,
        "tree_species_counts": Counter(str(entry["species"]).strip() for entry in tree_entries),
        "grass_run_count": len(grass_runs),
        "runs_by_layer": {
            species: {str(k_val): len(runs) for k_val, runs in runs_by_layer.items()}
            for species, (_local_center, runs_by_layer) in species_runs.items()
        },
    }
    return lad, meta


def build_lad_values_from_stl(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    z_min: np.ndarray,
    z_max: np.ndarray,
    model: dict,
    tree_stl: Path,
    grass_stl: Path | None,
    grass_z1: float,
    grass_lad: float,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, dict]:
    """Assign LAD from STL occupancy per vertical layer defined in canopy_model."""
    tree_layers = model.get("aggregateTreeLadReferenceLayers") or []
    if not tree_layers:
        raise RuntimeError("canopy_model.json missing aggregateTreeLadReferenceLayers for STL mode")

    lad = np.zeros_like(x, dtype=float)
    tree_band_stats: list[dict[str, float | str]] = []
    tree_masked_total = 0

    if not tree_stl.exists():
        raise FileNotFoundError(f"Tree STL required for STL LAD mode: {tree_stl}")

    bands = [(float(layer["z0_m"]), float(layer["z1_m"])) for layer in tree_layers]
    tree_masks = build_stl_band_mask(
        tree_stl, x, y, z, bands, dx, dy, z_min=z_min, z_max=z_max
    )
    for layer in tree_layers:
        z0 = float(layer["z0_m"])
        z1 = float(layer["z1_m"])
        lad_val = float(layer["lad"])
        mask = tree_masks.get((z0, z1), np.zeros_like(x, dtype=bool))
        n_cells = int(np.count_nonzero(mask))
        tree_masked_total += n_cells
        if n_cells:
            lad[mask] = lad_val
        tree_band_stats.append({"z0_m": z0, "z1_m": z1, "lad": lad_val, "cells": n_cells})

    grass_z0 = 0.0
    grass_masked = 0
    if grass_stl is not None and grass_stl.exists():
        grass_mask = build_grass_stl_cell_mask(
            grass_stl, x, y, z_min, z_max, grass_z0, float(grass_z1), dx, dy
        )
        grass_mask &= lad <= 1.0e-12
        grass_masked = int(np.count_nonzero(grass_mask))
        if grass_masked:
            lad[grass_mask] = grass_lad

    nonzero = lad > 1.0e-9
    meta = {
        "mode": "stl_layers",
        "n_nonzero": int(np.count_nonzero(nonzero)),
        "mean_nonzero": float(lad[nonzero].mean()) if np.any(nonzero) else 0.0,
        "max": float(lad.max()) if lad.size else 0.0,
        "tree_stl_masked_cells": tree_masked_total,
        "grass_stl_masked_cells": grass_masked,
        "tree_layers": tree_band_stats,
        "grass_z1_m": grass_z1,
        "grass_lad": grass_lad,
    }
    return lad, meta


def build_lad_values_from_layout(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    layout_rows: list[dict[str, float | str]],
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
) -> tuple[np.ndarray, dict]:
    if not layout_rows:
        return np.zeros_like(x, dtype=float), {"mode": "layout_fallback", "n_nonzero": 0, "mean_nonzero": 0.0, "max": 0.0}

    layer_keys = sorted({(float(row["z0_m"]), float(row["z1_m"])) for row in layout_rows})
    layer_to_index = {key: idx for idx, key in enumerate(layer_keys)}
    grids = np.zeros((len(layer_keys), ny, nx), dtype=float)
    tag_counts: dict[str, int] = {}

    for row in layout_rows:
        ix = int(round((float(row["x_m"]) - x_min) / dx - 0.5))
        iy = int(round((float(row["y_m"]) - y_min) / dy - 0.5))
        if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
            continue
        key = (float(row["z0_m"]), float(row["z1_m"]))
        grids[layer_to_index[key], iy, ix] = float(row["lad"])
        tag = str(row["tag"])
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    ix = np.clip(np.floor((x - x_min) / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((y - y_min) / dy).astype(int), 0, ny - 1)
    lad = np.zeros_like(x, dtype=float)

    for layer_idx, (z0_m, z1_m) in enumerate(layer_keys):
        mask = (z >= z0_m) & (z < z1_m)
        if np.any(mask):
            lad[mask] = grids[layer_idx, iy[mask], ix[mask]]

    nonzero = lad > 1.0e-9
    meta = {
        "mode": "layout_fallback",
        "n_nonzero": int(np.count_nonzero(nonzero)),
        "mean_nonzero": float(lad[nonzero].mean()) if np.any(nonzero) else 0.0,
        "max": float(lad.max()) if lad.size else 0.0,
        "tag_counts": tag_counts,
        "n_layers": len(layer_keys),
    }
    return lad, meta


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    model = load_canopy_model(args.canopy_model.resolve())
    fallback_lad = float(model.get("fallbackUniformLad", 0.0))

    update_vegetation_properties(case_dir / "constant" / "air" / "vegetationProperties", model)
    update_setfields_fallback(case_dir / "system" / "air" / "setFieldsDict", fallback_lad)

    grass_defaults = model.get("grassDefaults", {})
    grass_code = str(grass_defaults.get("code", "0100XX")).strip()
    grass_z1 = float(args.grass_z1 if args.grass_z1 is not None else grass_defaults.get("z1_m", 0.5))
    grass_lad = float(args.grass_lad if args.grass_lad is not None else grass_defaults.get("lad", 0.3))

    ref_paths = auto_reference_paths(case_dir)
    tree_list_path = args.tree_list.resolve() if args.tree_list is not None else ref_paths["tree_list"]
    edb_path = args.edb.resolve() if args.edb is not None else ref_paths["edb"]
    inx_path = args.inx.resolve() if args.inx is not None else ref_paths["inx"]
    tree_stl = args.tree_stl.resolve() if args.tree_stl is not None else case_dir / "constant" / "triSurface" / "trees_simplified.stl"
    grass_stl = (
        args.grass_stl.resolve()
        if args.grass_stl is not None
        else case_dir / "constant" / "triSurface" / f"grass_simpleplants_{grass_code}_{str(grass_z1).replace('.', 'p')}m.stl"
    )

    air_mesh = case_dir / "constant" / "air" / "polyMesh"
    centers = np.asarray(compute_cell_centers(air_mesh), dtype=float)
    z_min, z_max = compute_cell_z_extents(air_mesh)
    x = centers[:, 0]
    y = centers[:, 1]
    z = centers[:, 2]

    lad_source = resolve_lad_source_mode(args)
    meta_payload: dict[str, object] = {
        "schema": "microClimate_v1.layered_lad_meta/v2",
        "canopyModel": str(args.canopy_model.resolve()),
        "canopyLayout": str(args.canopy_layout.resolve()),
        "fallbackUniformLad": fallback_lad,
        "ladSource": lad_source,
    }

    if lad_source == "stl":
        lad_values, meta = build_lad_values_from_stl(
            x,
            y,
            z,
            z_min,
            z_max,
            model,
            tree_stl,
            grass_stl if grass_stl.exists() else None,
            grass_z1,
            grass_lad,
            args.grid_dx,
            args.grid_dy,
        )
        meta_payload.update(
            {
                "treeModelStl": str(tree_stl),
                "grassModelStl": str(grass_stl) if grass_stl.exists() else None,
                "grassCode": grass_code,
                "grassZ1": grass_z1,
                "grassLad": grass_lad,
                **meta,
            }
        )
    elif lad_source == "layout":
        if not args.canopy_layout.exists():
            print("[INFO] canopy_layout.csv missing, falling back to setFields uniform LAD")
            return EXIT_FALLBACK_SET_FIELDS
        layout_rows = load_canopy_layout(args.canopy_layout.resolve())
        if not layout_rows:
            print("[INFO] canopy_layout.csv empty, falling back to setFields uniform LAD")
            return EXIT_FALLBACK_SET_FIELDS
        bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
        nx = int(round((bounds["xMax"] - bounds["xMin"]) / args.grid_dx))
        ny = int(round((bounds["yMax"] - bounds["yMin"]) / args.grid_dy))
        lad_values, meta = build_lad_values_from_layout(
            x,
            y,
            z,
            layout_rows,
            bounds["xMin"],
            bounds["yMin"],
            args.grid_dx,
            args.grid_dy,
            nx,
            ny,
        )
        meta_payload.update(meta)
    elif tree_list_path and edb_path and inx_path and tree_list_path.exists() and edb_path.exists() and inx_path.exists():
        tree_entries = parse_tree_entries(tree_list_path)
        edb_text = read_text(edb_path)
        species_runs: dict[str, tuple[float, dict[int, list[tuple[int, int, int, float]]]]] = {}
        for species in sorted({str(entry["species"]).strip() for entry in tree_entries}):
            species_runs[species] = parse_sparse_runs(extract_plant_block(edb_text, species))
        grass_runs = parse_simple_plants_runs(inx_path, grass_code)
        lad_values, meta = build_lad_values_from_reference(
            x,
            y,
            z,
            tree_entries,
            species_runs,
            grass_runs,
            grass_z1,
            grass_lad,
            args.grid_dx,
            args.grid_dy,
            tree_stl if tree_stl.exists() else None,
            grass_stl if grass_stl.exists() else None,
        )
        meta_payload.update(
            {
                "treeList": str(tree_list_path),
                "edb": str(edb_path),
                "inx": str(inx_path),
                "treeModelStl": str(tree_stl) if tree_stl.exists() else None,
                "grassModelStl": str(grass_stl) if grass_stl.exists() else None,
                "grassCode": grass_code,
                "grassZ1": grass_z1,
                "grassLad": grass_lad,
                **meta,
            }
        )
    else:
        print(
            "[ERROR] reference LAD mode requires TreeList+EDB+INX in constant/case_inputs/reference/ "
            "or set LAD_SOURCE_MODE=stl"
        )
        return 1

    zero_lad = case_dir / "0" / "air" / "LAD"
    write_internal_nonuniform_scalar(zero_lad, lad_values)
    sync_start_time_lad(case_dir, args.start_time)

    meta_path = case_dir / "constant" / "layered_lad_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"[OK] wrote case-local LAD to {zero_lad}")
    print(f"[OK] metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
