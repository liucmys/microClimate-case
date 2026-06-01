#!/usr/bin/env python3
"""Import AOTI reference data into case-local runtime inputs."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.case_input_utils import (
    load_export_env_file,
    parse_blockmesh_bounds,
    write_anomaly_csv,
    write_canopy_layout,
    write_canopy_model,
    write_profile_csv,
)
from scripts.compare_openfoam_envimet_10m import _extract_float_list, _extract_int, _extract_var_names
from scripts.meteo_utils import find_inflow_files_for_date, read_inflow_profile, sec_of_day, simx_start_datetime


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--reference-env", type=Path, default=None)
    ap.add_argument("--simx", type=Path, default=None)
    ap.add_argument("--fox", type=Path, default=None)
    ap.add_argument("--inx", type=Path, default=None)
    ap.add_argument("--edb", type=Path, default=None)
    ap.add_argument("--tree-list", type=Path, default=None)
    ap.add_argument("--veg-list-dir", type=Path, default=None)
    ap.add_argument("--at-init-edx", type=Path, default=None)
    ap.add_argument("--at-init-edt", type=Path, default=None)
    ap.add_argument("--inflow", type=Path, default=None)
    ap.add_argument("--grid-dx", type=float, default=4.0)
    ap.add_argument("--grid-dy", type=float, default=4.0)
    ap.add_argument("--grass-z1", type=float, default=0.5)
    ap.add_argument("--grass-lad", type=float, default=0.30)
    return ap.parse_args()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def matrix_counter(text: str, tag: str) -> Counter:
    match = re.search(fr"<{tag}[^>]*>(.*?)</{tag}>", text, flags=re.S)
    body = match.group(1) if match else ""
    vals = re.findall(r"[A-Za-z0-9_.-]+", body)
    return Counter(vals)


def dominant_non_placeholder(counter: Counter, default: str) -> str:
    placeholders = {"", "0", "000000", "null", "none", "nan", "-999", "-9999"}
    for code, _count in counter.most_common():
        if code.strip().lower() not in placeholders:
            return code
    return default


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


def extract_plant_meta(block: str, plant_id: str) -> dict:
    albedo = float(re.search(r"<Albedo>\s*([0-9.]+)\s*</Albedo>", block).group(1))
    emissivity = float(re.search(r"<Eps>\s*([0-9.]+)\s*</Eps>", block).group(1))
    trans = float(re.search(r"<Transmittance>\s*([0-9.]+)\s*</Transmittance>", block).group(1))
    height = float(re.search(r"<Height>\s*([0-9.]+)\s*</Height>", block).group(1))
    lad_vals = []
    lad_match = re.search(r"<LAD-Profile[^>]*>(.*?)</LAD-Profile>", block, flags=re.S)
    if lad_match:
        for line in lad_match.group(1).splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 4:
                continue
            lad_vals.append(float(parts[3]))
    non_zero = [value for value in lad_vals if value > 0.0]
    lad_mean = sum(non_zero) / len(non_zero) if non_zero else 0.0
    lad_max = max(non_zero) if non_zero else 0.0
    kc = min(max(-math.log(min(max(trans, 1.0e-4), 0.9999)) / max(height, 0.5), 0.05), 2.0)
    return {
        "id": plant_id,
        "albedo": albedo,
        "emissivity": emissivity,
        "transmittance": trans,
        "height_m": height,
        "lad_mean_nonzero": lad_mean,
        "lad_max": lad_max,
        "kc": kc,
    }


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


def layer_reference_from_runs(runs_by_layer: dict[int, list[tuple[int, int, int, float]]]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for k_val in sorted(runs_by_layer):
        total_weight = 0.0
        total_lad = 0.0
        for _row_j, i0, i1, run_val in runs_by_layer[k_val]:
            width = float(i1 - i0 + 1)
            total_weight += width
            total_lad += width * run_val
        if total_weight <= 0.0:
            continue
        rows.append(
            {
                "z0_m": float(k_val),
                "z1_m": float(k_val + 1),
                "lad": total_lad / total_weight,
            }
        )
    return rows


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


def resolve_inputs(args: argparse.Namespace, case_dir: Path) -> dict[str, Path | None]:
    env = {"FOAM_CASE": str(case_dir.resolve())}
    env = load_export_env_file(case_dir / "reference_sources.env", env)
    if args.reference_env is not None:
        env = load_export_env_file(args.reference_env.resolve(), env)

    resolved = {
        "simx": args.simx.resolve() if args.simx else Path(env["AOTI_SIMX"]).resolve() if env.get("AOTI_SIMX") else None,
        "fox": args.fox.resolve() if args.fox else Path(env["AOTI_FOX"]).resolve() if env.get("AOTI_FOX") else None,
        "inx": args.inx.resolve() if args.inx else Path(env["AOTI_INX"]).resolve() if env.get("AOTI_INX") else None,
        "edb": args.edb.resolve() if args.edb else Path(env["AOTI_EDB"]).resolve() if env.get("AOTI_EDB") else None,
        "tree_list": args.tree_list.resolve() if args.tree_list else Path(env["AOTI_TREE_LIST"]).resolve() if env.get("AOTI_TREE_LIST") else None,
        "veg_list_dir": args.veg_list_dir.resolve() if args.veg_list_dir else Path(env["AOTI_VEG_LIST"]).resolve() if env.get("AOTI_VEG_LIST") else None,
        "at_init_edx": args.at_init_edx.resolve() if args.at_init_edx else Path(env["AOTI_AT_INIT_EDX"]).resolve() if env.get("AOTI_AT_INIT_EDX") else None,
        "at_init_edt": args.at_init_edt.resolve() if args.at_init_edt else Path(env["AOTI_AT_INIT_EDT"]).resolve() if env.get("AOTI_AT_INIT_EDT") else None,
        "inflow": args.inflow.resolve() if args.inflow else None,
    }
    return resolved


def find_start_inflow_path(simx_path: Path) -> Path | None:
    simx_text = simx_path.read_text(encoding="utf-8", errors="replace")
    start_date, start_time = simx_start_datetime(simx_text)
    inflow_dir = simx_path.resolve().parent.parent / "inflow"
    if not inflow_dir.exists():
        return None
    target_sec = sec_of_day(start_time)
    matches = find_inflow_files_for_date(inflow_dir, start_date)
    for sec, _hms, path in matches:
        if sec == target_sec:
            return path
    if matches:
        return min(matches, key=lambda item: abs(item[0] - target_sec))[2]
    return None


def find_var_index(var_names: list[str], keywords: list[str]) -> int:
    for idx, name in enumerate(var_names):
        lowered = name.lower()
        if all(keyword.lower() in lowered for keyword in keywords):
            return idx
    raise RuntimeError(f"Cannot find variable matching {keywords}")


def load_initial_atmosphere(at_init_edx: Path, at_init_edt: Path) -> dict[str, np.ndarray]:
    edx_text = at_init_edx.read_text(encoding="utf-8", errors="replace")
    nx = _extract_int("nr_xdata", edx_text)
    ny = _extract_int("nr_ydata", edx_text)
    nz = _extract_int("nr_zdata", edx_text)
    nvar = _extract_int("nr_variables", edx_text)
    var_names = _extract_var_names(edx_text)
    spacing_z = _extract_float_list("spacing_z", edx_text)
    if len(var_names) != nvar:
        raise RuntimeError(f"nr_variables={nvar} but parsed {len(var_names)} variable names")

    raw = np.fromfile(at_init_edt, dtype=np.float32)
    expected = nx * ny * nz * nvar
    if raw.size != expected:
        raise RuntimeError(f"EDT size mismatch: got {raw.size}, expected {expected}")
    data = raw.reshape((nvar, nz, ny, nx))

    obj_idx = find_var_index(var_names, ["objects"])
    u_idx = find_var_index(var_names, ["flow", "u"])
    v_idx = find_var_index(var_names, ["flow", "v"])
    t_idx = find_var_index(var_names, ["potential", "temperature"])
    q_idx = find_var_index(var_names, ["specific", "humidity"])
    rh_idx = find_var_index(var_names, ["relative", "humidity"])
    z_centers = np.cumsum(np.asarray(spacing_z, dtype=float)) - np.asarray(spacing_z, dtype=float) / 2.0

    return {
        "z_centers": z_centers,
        "objects": data[obj_idx].astype(float),
        "u": data[u_idx].astype(float),
        "v": data[v_idx].astype(float),
        "t_k": data[t_idx].astype(float) + 273.15,
        "q_kgkg": data[q_idx].astype(float) / 1000.0,
        "rh": data[rh_idx].astype(float),
    }


def initial_atmosphere_valid_mask(
    obj: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    t_k: np.ndarray,
    q_kgkg: np.ndarray,
    rh: np.ndarray,
) -> np.ndarray:
    valid = np.isfinite(obj)
    valid &= np.isfinite(u) & np.isfinite(v) & np.isfinite(t_k) & np.isfinite(q_kgkg) & np.isfinite(rh)
    valid &= (t_k > 223.15) & (t_k < 353.15)
    valid &= (q_kgkg >= 0.0) & (q_kgkg < 0.05)
    valid &= (rh >= 0.0) & (rh <= 100.0)
    return valid


def build_initial_mean_profile(case_dir: Path, at_init_edx: Path, at_init_edt: Path) -> dict[str, list[float]]:
    atm = load_initial_atmosphere(at_init_edx, at_init_edt)
    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    max_z = bounds["zMax"]

    profile = {"z": [], "u": [], "v": [], "t_k": [], "q": []}
    for level, z_m in enumerate(atm["z_centers"]):
        if z_m > max_z:
            break
        obj = atm["objects"][level]
        u = atm["u"][level]
        v = atm["v"][level]
        t_k = atm["t_k"][level]
        q_kgkg = atm["q_kgkg"][level]
        rh = atm["rh"][level]
        valid = initial_atmosphere_valid_mask(obj, u, v, t_k, q_kgkg, rh)
        if not np.any(valid):
            continue
        profile["z"].append(float(z_m))
        profile["u"].append(float(np.mean(u[valid])))
        profile["v"].append(float(np.mean(v[valid])))
        profile["t_k"].append(float(np.mean(t_k[valid])))
        profile["q"].append(float(np.mean(q_kgkg[valid])))

    if not profile["z"]:
        raise RuntimeError("No valid layers found while building initial mean profile")
    return profile


def build_initial_anomaly_rows(case_dir: Path, at_init_edx: Path, at_init_edt: Path) -> list[dict[str, float]]:
    atm = load_initial_atmosphere(at_init_edx, at_init_edt)
    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    max_z = bounds["zMax"]
    rows: list[dict[str, float]] = []
    for level, z_m in enumerate(atm["z_centers"]):
        if z_m > max_z:
            break
        obj = atm["objects"][level]
        u = atm["u"][level]
        v = atm["v"][level]
        t_k = atm["t_k"][level]
        q_kgkg = atm["q_kgkg"][level]
        rh = atm["rh"][level]
        valid = initial_atmosphere_valid_mask(obj, u, v, t_k, q_kgkg, rh)
        if not np.any(valid):
            continue
        mean_u = float(np.mean(u[valid]))
        mean_v = float(np.mean(v[valid]))
        mean_t_k = float(np.mean(t_k[valid]))
        mean_q = float(np.mean(q_kgkg[valid]))
        iy_idx, ix_idx = np.where(valid)
        for iy_val, ix_val in zip(iy_idx.tolist(), ix_idx.tolist()):
            rows.append(
                {
                    "ix": ix_val,
                    "iy": iy_val,
                    "z_m": float(z_m),
                    "du_ms": float(u[iy_val, ix_val] - mean_u),
                    "dv_ms": float(v[iy_val, ix_val] - mean_v),
                    "dT_k": float(t_k[iy_val, ix_val] - mean_t_k),
                    "dq_kgkg": float(q_kgkg[iy_val, ix_val] - mean_q),
                }
            )
    return rows


def add_overlap_rect(
    accum: dict[tuple[int, int, float, float], dict[str, object]],
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    z0_m: float,
    z1_m: float,
    lad: float,
    tag: str,
) -> None:
    ix0 = max(0, int(math.floor((xmin - x_min) / dx)))
    ix1 = min(nx - 1, int(math.floor((max(xmin, xmax - 1.0e-9) - x_min) / dx)))
    iy0 = max(0, int(math.floor((ymin - y_min) / dy)))
    iy1 = min(ny - 1, int(math.floor((max(ymin, ymax - 1.0e-9) - y_min) / dy)))

    for ix in range(ix0, ix1 + 1):
        cell_x0 = x_min + ix * dx
        cell_x1 = cell_x0 + dx
        ox = min(cell_x1, xmax) - max(cell_x0, xmin)
        if ox <= 0.0:
            continue
        for iy in range(iy0, iy1 + 1):
            cell_y0 = y_min + iy * dy
            cell_y1 = cell_y0 + dy
            oy = min(cell_y1, ymax) - max(cell_y0, ymin)
            if oy <= 0.0:
                continue
            weight = ox * oy
            key = (ix, iy, z0_m, z1_m)
            if key not in accum:
                accum[key] = {"sum": 0.0, "weight": 0.0, "tag_weight": defaultdict(float)}
            accum[key]["sum"] = float(accum[key]["sum"]) + lad * weight
            accum[key]["weight"] = float(accum[key]["weight"]) + weight
            tag_weight = accum[key]["tag_weight"]
            assert isinstance(tag_weight, defaultdict)
            tag_weight[tag] += weight


def build_canopy_inputs(
    case_dir: Path,
    tree_entries: list[dict[str, int | str]],
    edb_path: Path,
    inx_path: Path,
    dx: float,
    dy: float,
    grass_z1: float,
    grass_lad: float,
) -> tuple[dict, list[dict[str, float | str]]]:
    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    nx = int(round((bounds["xMax"] - bounds["xMin"]) / dx))
    ny = int(round((bounds["yMax"] - bounds["yMin"]) / dy))
    x_min = bounds["xMin"]
    y_min = bounds["yMin"]
    y_max = bounds["yMax"]

    edb_text = read_text(edb_path)
    species_counts = Counter(str(entry["species"]) for entry in tree_entries)
    species_models: dict[str, dict] = {}
    species_runs: dict[str, tuple[float, dict[int, list[tuple[int, int, int, float]]]]] = {}
    aggregate_layers: dict[tuple[float, float], list[tuple[float, int]]] = defaultdict(list)

    for species_id, count in sorted(species_counts.items()):
        block = extract_plant_block(edb_text, species_id)
        meta = extract_plant_meta(block, species_id)
        local_center, runs_by_layer = parse_sparse_runs(block)
        species_models[species_id] = {
            **meta,
            "treeCount": count,
            "ladReferenceLayers": layer_reference_from_runs(runs_by_layer),
        }
        species_runs[species_id] = (local_center, runs_by_layer)
        for layer in species_models[species_id]["ladReferenceLayers"]:
            aggregate_layers[(layer["z0_m"], layer["z1_m"])].append((layer["lad"], count))

    plant2d_counts = matrix_counter(read_text(inx_path), "ID_plants1D")
    grass_code = dominant_non_placeholder(plant2d_counts, "0100XX")
    grass_runs = parse_simple_plants_runs(inx_path, grass_code)

    accum: dict[tuple[int, int, float, float], dict[str, object]] = {}
    for entry in tree_entries:
        species_id = str(entry["species"])
        tree_i = int(entry["i"])
        tree_j = int(entry["j"])
        local_center, runs_by_layer = species_runs[species_id]
        xc = x_min + tree_i * dx + 0.5 * dx
        yc = y_min + tree_j * dy + 0.5 * dy
        for k_val, runs in runs_by_layer.items():
            z0_m = float(k_val)
            z1_m = float(k_val + 1)
            for row_j, i0, i1, run_val in runs:
                xmin = xc + (i0 - local_center - 0.5)
                xmax = xc + (i1 - local_center + 0.5)
                ymin = yc + (row_j - local_center - 0.5)
                ymax = yc + (row_j - local_center + 0.5)
                add_overlap_rect(
                    accum,
                    x_min,
                    y_min,
                    dx,
                    dy,
                    nx,
                    ny,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    z0_m,
                    z1_m,
                    run_val,
                    f"tree:{species_id}",
                )

    grass_key_z = (0.0, float(grass_z1))
    for j_idx, i0, i1 in grass_runs:
        iy = int(math.floor((y_max - (j_idx + 0.5) * dy - y_min) / dy))
        if iy < 0 or iy >= ny:
            continue
        for ix in range(i0, i1 + 1):
            if ix < 0 or ix >= nx:
                continue
            key = (ix, iy, grass_key_z[0], grass_key_z[1])
            if key in accum:
                continue
            accum[key] = {
                "sum": float(grass_lad) * dx * dy,
                "weight": dx * dy,
                "tag_weight": defaultdict(float, {f"grass:{grass_code}": dx * dy}),
            }

    rows: list[dict[str, float | str]] = []
    for (ix, iy, z0_m, z1_m), payload in sorted(accum.items()):
        weight = float(payload["weight"])
        if weight <= 0.0:
            continue
        tag_weight = payload["tag_weight"]
        assert isinstance(tag_weight, defaultdict)
        rows.append(
            {
                "x_m": x_min + (ix + 0.5) * dx,
                "y_m": y_min + (iy + 0.5) * dy,
                "z0_m": z0_m,
                "z1_m": z1_m,
                "lad": float(payload["sum"]) / weight,
                "tag": max(tag_weight.items(), key=lambda item: item[1])[0],
            }
        )

    weighted_kc = 0.0
    weighted_lad = 0.0
    total_trees = max(sum(species_counts.values()), 1)
    for species_id, model in species_models.items():
        count = species_counts[species_id]
        weighted_kc += count * float(model["kc"])
        weighted_lad += count * float(model["lad_mean_nonzero"])
    canopy_model = {
        "schema": "microClimate_v1.canopy_model/v1",
        "H": max(float(model["height_m"]) for model in species_models.values()) if species_models else 0.5,
        "kc": weighted_kc / total_trees,
        "fallbackUniformLad": weighted_lad / total_trees,
        "treeSpecies": species_models,
        "aggregateTreeLadReferenceLayers": [
            {
                "z0_m": z0_m,
                "z1_m": z1_m,
                "lad": sum(lad * count for lad, count in samples) / max(sum(count for _lad, count in samples), 1),
            }
            for (z0_m, z1_m), samples in sorted(aggregate_layers.items())
        ],
        "grassDefaults": {
            "code": grass_code,
            "z0_m": 0.0,
            "z1_m": float(grass_z1),
            "lad": float(grass_lad),
        },
        "source": {
            "treeSpeciesCounts": species_counts.most_common(),
            "grassCodeCounts": plant2d_counts.most_common(),
        },
    }
    return canopy_model, rows


def copy_reference_cache(paths: dict[str, Path | None], case_inputs_dir: Path, selected_inflow: Path | None) -> None:
    ref_dir = case_inputs_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    to_copy = {
        "AOTI.INX": paths["inx"],
        "projectdatabase.edb": paths["edb"],
        "selected_start.Inflow1D": selected_inflow,
        "AT_initialisation.EDX": paths["at_init_edx"],
        "AOTI.SIMX": paths["simx"],
        "AOTI.FOX": paths["fox"],
    }
    for out_name, src in to_copy.items():
        if src is not None and src.exists():
            shutil.copy2(src, ref_dir / out_name)

    veg_src = paths["veg_list_dir"]
    if veg_src is not None and veg_src.exists():
        veg_dst = ref_dir / "vegetation_static"
        veg_dst.mkdir(parents=True, exist_ok=True)
        for child in veg_src.iterdir():
            if child.is_file():
                shutil.copy2(child, veg_dst / child.name)

    manifest = {
        "sourcePaths": {key: str(value) if value is not None else None for key, value in paths.items()},
        "cachedFiles": sorted(str(path.relative_to(case_inputs_dir)) for path in ref_dir.rglob("*") if path.is_file()),
        "selectedInflow": str(selected_inflow) if selected_inflow is not None else None,
        "note": "AT_initialisation.EDT is intentionally not cached because runtime uses initial_anomaly_4m.csv instead.",
    }
    (case_inputs_dir / "reference_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    case_inputs_dir = case_dir / "constant" / "case_inputs"
    case_inputs_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_inputs(args, case_dir)
    required = ("simx", "inx", "edb", "tree_list", "veg_list_dir")
    missing = [name for name in required if paths[name] is None or not Path(paths[name]).exists()]
    if missing:
        raise RuntimeError(f"Missing required AOTI reference inputs: {missing}")

    selected_inflow = paths["inflow"]
    if selected_inflow is None:
        selected_inflow = find_start_inflow_path(Path(paths["simx"]))
    if selected_inflow is None or not selected_inflow.exists():
        raise RuntimeError("Cannot locate start-time Inflow1D profile")

    boundary_profile = read_inflow_profile(selected_inflow)
    initial_profile = boundary_profile
    anomaly_rows: list[dict[str, float]] = []

    if paths["at_init_edx"] is not None and paths["at_init_edt"] is not None:
        if paths["at_init_edx"].exists() and paths["at_init_edt"].exists():
            initial_profile = build_initial_mean_profile(case_dir, Path(paths["at_init_edx"]), Path(paths["at_init_edt"]))
            anomaly_rows = build_initial_anomaly_rows(case_dir, Path(paths["at_init_edx"]), Path(paths["at_init_edt"]))
            write_anomaly_csv(case_inputs_dir / "initial_anomaly_4m.csv", anomaly_rows)
    write_profile_csv(case_inputs_dir / "initial_profile.csv", initial_profile)
    write_profile_csv(case_inputs_dir / "boundary_profile.csv", boundary_profile)

    tree_entries = parse_tree_entries(Path(paths["tree_list"]))
    canopy_model, canopy_layout = build_canopy_inputs(
        case_dir,
        tree_entries,
        Path(paths["edb"]),
        Path(paths["inx"]),
        args.grid_dx,
        args.grid_dy,
        args.grass_z1,
        args.grass_lad,
    )
    write_canopy_model(case_inputs_dir / "canopy_model.json", canopy_model)
    write_canopy_layout(case_inputs_dir / "canopy_layout.csv", canopy_layout)
    copy_reference_cache(paths, case_inputs_dir, selected_inflow)

    summary = {
        "initialProfileRows": int(len(initial_profile["z"])),
        "boundaryProfileRows": int(len(boundary_profile["z"])),
        "anomalyRows": int(len(anomaly_rows)),
        "canopyRows": int(len(canopy_layout)),
        "treeCount": int(len(tree_entries)),
    }
    print(
        "[OK] Imported AOTI reference into case-local inputs: "
        f"initialProfileRows={summary['initialProfileRows']} "
        f"boundaryProfileRows={summary['boundaryProfileRows']} "
        f"anomalyRows={summary['anomalyRows']} "
        f"canopyRows={summary['canopyRows']} "
        f"treeCount={summary['treeCount']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
