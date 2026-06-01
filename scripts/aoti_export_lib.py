#!/usr/bin/env python3
"""Helpers for microClimate_v1 AOTI-style export and comparison."""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.case_input_utils import load_case_and_reference_env
from scripts.compare_openfoam_envimet_10m import read_vtk_field, vtk_height_tag
from scripts.meteo_utils import rh_from_q_t_p


def load_contract(case_dir: Path) -> Dict[str, object]:
    return json.loads((case_dir / "scripts" / "aoti_export_contract.json").read_text(encoding="utf-8"))


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _expand_shell_vars(value: str, env: Dict[str, str]) -> str:
    pattern = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")

    current = value
    while True:
        updated = pattern.sub(lambda m: env.get(m.group(1) or m.group(2), os.environ.get(m.group(1) or m.group(2), m.group(0))), current)
        if updated == current:
            return updated
        current = updated


def load_case_env(case_dir: Path) -> Dict[str, str]:
    return load_case_and_reference_env(case_dir)


def read_text_auto(path: Path) -> str:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace").read()
    return path.read_text(encoding="utf-8", errors="replace")


def resolve_field_path(case_dir: Path, time_name: str, region: str, field: str) -> Path:
    for candidate in (
        case_dir / time_name / region / field,
        case_dir / time_name / region / f"{field}.gz",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing field '{field}' in {time_name}/{region}")


def _parse_internal_field(text: str) -> np.ndarray:
    uniform = re.search(r"internalField\s+uniform\s+([^;]+);", text, flags=re.S)
    if uniform:
        payload = uniform.group(1).strip()
        if payload.startswith("("):
            nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", payload)]
            return np.array(nums, dtype=float).reshape((1, -1))
        return np.array([float(payload)], dtype=float)

    nonuniform = re.search(
        r"internalField\s+nonuniform\s+List<([A-Za-z]+)>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        flags=re.S,
    )
    if not nonuniform:
        raise ValueError("Unsupported internalField format")

    field_type = nonuniform.group(1)
    payload = nonuniform.group(3)
    if field_type == "scalar":
        vals = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", payload)]
        return np.array(vals, dtype=float)
    if field_type == "vector":
        rows = []
        for match in re.finditer(r"\(([^()]+)\)", payload):
            rows.append([float(v) for v in match.group(1).split()])
        return np.array(rows, dtype=float)

    raise ValueError(f"Unsupported field type '{field_type}'")


def read_field_mean(case_dir: Path, time_name: str, region: str, field: str) -> np.ndarray:
    path = resolve_field_path(case_dir, time_name, region, field)
    data = _parse_internal_field(read_text_auto(path))
    return np.nanmean(data, axis=0)


def slice_report_dir(case_dir: Path, time_name: str) -> Path:
    for candidate in (
        case_dir / "postProcessing" / "air" / "reportSlices" / time_name,
        case_dir / "postProcessing" / "reportSlices" / time_name,
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"reportSlices missing for time {time_name}")


def read_slice_samples(case_dir: Path, time_name: str, z_m: float) -> Dict[str, np.ndarray]:
    base = slice_report_dir(case_dir, time_name)
    tag = vtk_height_tag(z_m)
    merged = base / f"{tag}.vtk"
    t_vtk = base / f"T_{tag}.vtk"
    u_vtk = base / f"U_{tag}.vtk"
    w_vtk = base / f"w_{tag}.vtk"

    if merged.exists():
        _, _, temp_k = read_vtk_field(merged, "T")
        _, _, velocity = read_vtk_field(merged, "U")
        _, _, humidity = read_vtk_field(merged, "w")
    elif t_vtk.exists() and u_vtk.exists() and w_vtk.exists():
        _, _, temp_k = read_vtk_field(t_vtk, "T")
        _, _, velocity = read_vtk_field(u_vtk, "U")
        _, _, humidity = read_vtk_field(w_vtk, "w")
    else:
        raise FileNotFoundError(f"Missing VTK slice data for {tag}")

    rh_vtk = base / f"RH_{tag}.vtk"
    if rh_vtk.exists():
        _, _, rh_pct = read_vtk_field(rh_vtk, "RH")
    else:
        rh_pct = rh_from_q_t_p(humidity, temp_k, 101325.0) * 100.0

    return {
        "u": velocity[:, 0],
        "v": velocity[:, 1],
        "w": velocity[:, 2],
        "ws_xy": np.linalg.norm(velocity[:, :2], axis=1),
        "temp_c": temp_k - 273.15,
        "q_gkg": humidity * 1000.0,
        "rh_pct": rh_pct,
    }


def build_slice_profile(case_dir: Path, time_name: str, heights_m: Sequence[float]) -> Dict[str, np.ndarray]:
    z_vals: List[float] = []
    data: Dict[str, List[float]] = {
        "u": [],
        "v": [],
        "w": [],
        "ws_xy": [],
        "temp_c": [],
        "q_gkg": [],
        "rh_pct": [],
    }
    for z_m in heights_m:
        samples = read_slice_samples(case_dir, time_name, z_m)
        z_vals.append(float(z_m))
        for key in data:
            data[key].append(float(np.nanmean(samples[key])))
    profile = {"z": np.array(z_vals, dtype=float)}
    for key, values in data.items():
        profile[key] = np.array(values, dtype=float)
    return profile


def _extract_int(tag: str, text: str) -> int:
    match = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", text)
    if not match:
        raise ValueError(f"Cannot find <{tag}>")
    return int(match.group(1))


def _extract_float_list(tag: str, text: str) -> List[float]:
    match = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", text, flags=re.S)
    if not match:
        raise ValueError(f"Cannot find <{tag}>")
    return [float(v.strip()) for v in match.group(1).split(",") if v.strip()]


def _extract_var_names(text: str) -> List[str]:
    match = re.search(r"<name_variables>\s*(.*?)\s*</name_variables>", text, flags=re.S)
    if not match:
        raise ValueError("Cannot find <name_variables>")
    return [v.strip() for v in match.group(1).split(",")]


def read_edx_metadata(edx_path: Path) -> Dict[str, object]:
    text = edx_path.read_text(encoding="utf-8", errors="replace")
    return {
        "text": text,
        "nx": _extract_int("nr_xdata", text),
        "ny": _extract_int("nr_ydata", text),
        "nz": _extract_int("nr_zdata", text),
        "nvar": _extract_int("nr_variables", text),
        "spacing_x": _extract_float_list("spacing_x", text),
        "spacing_y": _extract_float_list("spacing_y", text),
        "spacing_z": _extract_float_list("spacing_z", text),
        "var_names": _extract_var_names(text),
    }


def read_edt(meta: Dict[str, object], edt_path: Path) -> np.ndarray:
    arr = np.fromfile(edt_path, dtype=np.float32)
    nx = int(meta["nx"])
    ny = int(meta["ny"])
    nz = int(meta["nz"])
    nvar = int(meta["nvar"])
    expected = nx * ny * nz * nvar
    if arr.size != expected:
        raise ValueError(f"EDT size mismatch for {edt_path}: {arr.size} vs {expected}")
    return arr.reshape((nvar, nz, ny, nx))


def write_edt(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data.astype(np.float32).tofile(path)


def find_var_index(var_names: Sequence[str], keywords: Iterable[str], required: bool = True) -> int:
    keys = [k.lower() for k in keywords]
    for idx, name in enumerate(var_names):
        low = name.lower()
        if all(key in low for key in keys):
            return idx
    if required:
        raise ValueError(f"Cannot find variable matching {list(keywords)}")
    return -1


def preserve_template_fields(
    output_data: np.ndarray,
    template_data: np.ndarray,
    var_names: Sequence[str],
    keyword_groups: Sequence[Sequence[str]],
) -> None:
    for keywords in keyword_groups:
        idx = find_var_index(var_names, keywords, required=False)
        if idx >= 0:
            output_data[idx] = template_data[idx]


def layer_centers(spacing_z: Sequence[float]) -> np.ndarray:
    spacing = np.array(spacing_z, dtype=float)
    return np.cumsum(spacing) - 0.5 * spacing


def interpolate_profile(profile: Dict[str, np.ndarray], target_z: np.ndarray, key: str) -> np.ndarray:
    return np.interp(target_z, profile["z"], profile[key], left=profile[key][0], right=profile[key][-1])


def datetime_token_for_time(time_name: str) -> str:
    foam_time = int(round(float(time_name)))
    if foam_time == 25200:
        return "2024-11-09_07.00.00"
    if foam_time == 28800:
        return "2024-11-09_07.59.59"
    raise ValueError(f"Unsupported export time {time_name}")


def template_paths(aoti_root: Path, time_name: str) -> Dict[str, Path]:
    token = datetime_token_for_time(time_name)
    def match_one(pattern: str) -> Path:
        matches = sorted(aoti_root.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly one match for {pattern}, found {len(matches)}")
        return matches[0]

    return {
        "AT_EDX": match_one(f"atmosphere/*AT*{token}.EDX"),
        "AT_EDT": match_one(f"atmosphere/*AT*{token}.EDT"),
        "FX_EDX": match_one(f"surface/*FX*{token}.EDX"),
        "FX_EDT": match_one(f"surface/*FX*{token}.EDT"),
        "RD_EDX": match_one(f"radiation/*RD*{token}.EDX"),
        "RD_EDT": match_one(f"radiation/*RD*{token}.EDT"),
        "VEG_EDX": match_one(f"vegetation/*VEG*{token}.EDX"),
        "VEG_EDT": match_one(f"vegetation/*VEG*{token}.EDT"),
        "INFLOW": aoti_root / "inflow" / f"Inflow_AOTI8-5.5_{token}.Inflow1D",
        "INX": aoti_root / "inputData" / "AOTI.INX",
        "INXGRID_EDX": aoti_root / "inputData" / "AOTI_INXGRID.EDX",
        "INXGRID_EDT": aoti_root / "inputData" / "AOTI_INXGRID.EDT",
        "SIMX": aoti_root / "inputData" / "AOTI8-5.5.SIMX",
    }


def read_inflow_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="iso-8859-1", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def overlap_mae(lhs: np.ndarray, rhs: np.ndarray) -> float:
    ny = min(lhs.shape[0], rhs.shape[0])
    nx = min(lhs.shape[1], rhs.shape[1])
    a = lhs[:ny, :nx]
    b = rhs[:ny, :nx]
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return float("nan")
    return float(np.nanmean(np.abs(a[mask] - b[mask])))
