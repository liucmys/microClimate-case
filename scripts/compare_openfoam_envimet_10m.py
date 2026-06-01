#!/usr/bin/env python3
"""
Compare ENVI-met vs OpenFOAM outputs on horizontal slices (default 1.5/10 m):
- Temperature
- Relative humidity (OpenFOAM: RH vtk if present, else from local w+T)
- Wind speed (horizontal |U|)
- Specific humidity (ENVI g/kg vs OpenFOAM w*1000)

Outputs:
1) one comparison figure per height (4x3 panels)
2) one markdown summary with basic statistics

Notes:
- ENVI-met values are read from EDX/EDT (AT file).
- OpenFOAM values are read from reportSlices/*_z{height}.vtk.
- Default ENVI comparison domain is physically plausible air + vegetation cells.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.meteo_utils import rh_from_q_t_p


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare ENVI-met and OpenFOAM outputs on slices")
    ap.add_argument(
        "--envi-atmos-dir",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere"),
        help="Directory containing ENVI AT EDX/EDT files (used when auto-mapping time)",
    )
    ap.add_argument(
        "--envi-edx",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5_AT_2024-11-09_07.59.59.EDX"
        ),
        help="ENVI-met AT EDX path",
    )
    ap.add_argument(
        "--envi-edt",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5_AT_2024-11-09_07.59.59.EDT"
        ),
        help="ENVI-met AT EDT path",
    )
    ap.add_argument(
        "--foam-case",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/openfoam12/microClimate"),
        help="OpenFOAM case path",
    )
    ap.add_argument(
        "--foam-time",
        default="28800",
        help="OpenFOAM reportSlices time folder (e.g. 25200, 28800)",
    )
    ap.add_argument(
        "--auto-envi-time-map",
        action="store_true",
        help="Auto-select ENVI AT file by foam-time (25200->07:00:00, 28800->07:59:59)",
    )
    ap.add_argument(
        "--apply-model-rotation",
        action="store_true",
        help="Apply ENVI model_rotation to ENVI slices before overlap comparison",
    )
    ap.add_argument(
        "--z-m",
        type=float,
        nargs="+",
        default=[1.5, 10.0],
        help="Heights (m) to compare; first-batch defaults are z1p5 and z10",
    )
    ap.add_argument(
        "--z-pairs",
        nargs="+",
        default=None,
        help=(
            "Optional foam:envi height pairs, e.g. --z-pairs 4:6.4 10:10. "
            "When set, overrides --z-m."
        ),
    )
    ap.add_argument(
        "--align-envi-layer-centers",
        action="store_true",
        help=(
            "Use ENVI layer-center mapping for default heights: "
            "1.5->2.0, 10->11.68, 100->93.515, 150->143.462."
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/microClimate_vox/analysis"),
        help="Output directory for plots and markdown",
    )
    ap.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG figures (avoids matplotlib dependency)",
    )
    return ap.parse_args()


def _extract_int(tag: str, text: str) -> int:
    m = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", text)
    if not m:
        raise ValueError(f"Cannot find tag <{tag}>")
    return int(m.group(1))


def _extract_float_list(tag: str, text: str) -> List[float]:
    m = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", text, flags=re.S)
    if not m:
        raise ValueError(f"Cannot find tag <{tag}>")
    vals = [v.strip() for v in m.group(1).split(",") if v.strip()]
    return [float(v) for v in vals]


def _extract_var_names(text: str) -> List[str]:
    m = re.search(r"<name_variables>\s*(.*?)\s*</name_variables>", text, flags=re.S)
    if not m:
        raise ValueError("Cannot find <name_variables>")
    raw = m.group(1).strip()
    return [v.strip() for v in raw.split(",")]


def _extract_float(tag: str, text: str, default: float = 0.0) -> float:
    m = re.search(rf"<{tag}>\s*([0-9Ee+.\-]+)\s*</{tag}>", text)
    if not m:
        return default
    return float(m.group(1))


def resolve_envi_paths(args: argparse.Namespace) -> Tuple[Path, Path]:
    if not args.auto_envi_time_map:
        return args.envi_edx, args.envi_edt

    foam_time = int(round(float(args.foam_time)))
    atmos = args.envi_atmos_dir
    mapping = {
        25200: (
            atmos / "AOTI8-5.5_AT_ (initialisation)2024-11-09_07.00.00.EDX",
            atmos / "AOTI8-5.5_AT_ (initialisation)2024-11-09_07.00.00.EDT",
        ),
        28800: (
            atmos / "AOTI8-5.5_AT_2024-11-09_07.59.59.EDX",
            atmos / "AOTI8-5.5_AT_2024-11-09_07.59.59.EDT",
        ),
    }
    if foam_time not in mapping:
        raise ValueError(
            f"auto time-map does not support foam-time={foam_time}; "
            "use --envi-edx/--envi-edt manually"
        )
    edx, edt = mapping[foam_time]
    if not edx.exists() or not edt.exists():
        raise FileNotFoundError(f"Auto-mapped ENVI files missing: {edx} / {edt}")
    return edx, edt


def parse_z_pairs(args: argparse.Namespace) -> List[Tuple[float, float]]:
    if not args.z_pairs:
        if args.align_envi_layer_centers:
            mapped = {
                1.5: 2.0,
                10.0: 11.68,
                100.0: 93.515,
                150.0: 143.462,
            }
            out: List[Tuple[float, float]] = []
            for z in args.z_m:
                zf = float(z)
                out.append((zf, float(mapped.get(zf, zf))))
            return out
        return [(float(z), float(z)) for z in args.z_m]
    out: List[Tuple[float, float]] = []
    for item in args.z_pairs:
        if ":" not in item:
            raise ValueError(f"Invalid --z-pairs entry '{item}', expected 'foam:envi'")
        a, b = item.split(":", 1)
        out.append((float(a), float(b)))
    return out


def vtk_height_tag(z_m: float) -> str:
    zr = round(z_m, 6)
    if abs(zr - 1.5) < 1e-3:
        return "z1p5"
    if abs(zr - 11.68) < 1e-3:
        return "z11p68"
    if abs(zr - 93.515) < 1e-3:
        return "z93p515"
    if abs(zr - 143.462) < 1e-3:
        return "z143p462"
    if abs(zr - round(zr)) < 1e-3:
        return f"z{int(round(zr))}"
    # Support one-decimal tags like z4p1 for z=4.1
    zr10 = round(zr * 10.0)
    if abs(zr * 10.0 - zr10) < 1e-3:
        i = int(zr10 // 10)
        d = int(abs(zr10) % 10)
        return f"z{i}p{d}"
    raise ValueError(
        f"No VTK naming rule for height {z_m} m (expected 1.5, integer m, or 0.1 m steps)"
    )


def _rotate_grid_nearest(grid: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-12:
        return grid
    ny, nx = grid.shape
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    th = math.radians(angle_deg)
    c = math.cos(th)
    s = math.sin(th)
    out = np.full_like(grid, np.nan, dtype=float)
    for j in range(ny):
        y = j - cy
        for i in range(nx):
            x = i - cx
            src_x = c * x + s * y + cx
            src_y = -s * x + c * y + cy
            ii = int(round(src_x))
            jj = int(round(src_y))
            if 0 <= ii < nx and 0 <= jj < ny:
                out[j, i] = grid[jj, ii]
    return out


def _mask_range(
    values: np.ndarray,
    low: float,
    high: float,
    *,
    include_low: bool = True,
    include_high: bool = False,
) -> np.ndarray:
    mask = np.isfinite(values)
    mask &= values >= low if include_low else values > low
    mask &= values <= high if include_high else values < high
    return mask


def _screen_range(
    values: np.ndarray,
    low: float,
    high: float,
    *,
    include_low: bool = True,
    include_high: bool = False,
) -> np.ndarray:
    return np.where(
        _mask_range(values, low, high, include_low=include_low, include_high=include_high),
        values,
        np.nan,
    )


def _build_meteo_plausibility_mask(
    t_c: np.ndarray,
    rh: np.ndarray,
    ws: np.ndarray,
    q_gkg: np.ndarray,
) -> np.ndarray:
    return (
        _mask_range(t_c, -50.0, 80.0, include_low=False)
        & _mask_range(rh, 0.0, 100.0, include_high=True)
        & _mask_range(ws, 0.0, 80.0)
        & _mask_range(q_gkg, 0.0, 50.0)
    )


def _build_envi_compare_domain(
    obj_low: np.ndarray,
    obj_high: np.ndarray,
    lad_low: np.ndarray | None,
    lad_high: np.ndarray | None,
    t_c: np.ndarray,
    rh: np.ndarray,
    ws: np.ndarray,
    q_gkg: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    meteo_valid = np.isfinite(obj_low) & np.isfinite(obj_high)
    meteo_valid &= _build_meteo_plausibility_mask(t_c, rh, ws, q_gkg)

    # The default comparison domain is air plus vegetation. This keeps canopy
    # meteorology while excluding building/interior placeholders.
    air_mask = (obj_low == 0) & (obj_high == 0)
    vegetation_mask = np.zeros_like(air_mask, dtype=bool)
    if lad_low is not None and lad_high is not None:
        vegetation_mask = (
            (np.isfinite(lad_low) & (lad_low > 0.0))
            | (np.isfinite(lad_high) & (lad_high > 0.0))
        )

    compare_mask = meteo_valid & (air_mask | vegetation_mask)
    domain_label = "air+vegetation" if lad_low is not None and lad_high is not None else "air-only"

    return compare_mask, {
        "compare_domain": np.array([domain_label]),
        "valid_air_cells": np.array([int(np.count_nonzero(compare_mask & air_mask))], dtype=np.int32),
        "valid_vegetation_cells": np.array(
            [int(np.count_nonzero(compare_mask & vegetation_mask))], dtype=np.int32
        ),
        "valid_compare_cells": np.array([int(np.count_nonzero(compare_mask))], dtype=np.int32),
    }


def read_envi_slice(
    edx_path: Path, edt_path: Path, z_target_m: float, apply_rotation: bool
) -> Dict[str, np.ndarray]:
    txt = edx_path.read_text(encoding="utf-8", errors="replace")
    nx = _extract_int("nr_xdata", txt)
    ny = _extract_int("nr_ydata", txt)
    nz = _extract_int("nr_zdata", txt)
    nvar = _extract_int("nr_variables", txt)
    var_names = _extract_var_names(txt)
    z_layers = _extract_float_list("spacing_z", txt)

    if len(var_names) != nvar:
        raise ValueError(f"nr_variables={nvar} but parsed {len(var_names)} variable names")
    if len(z_layers) != nz:
        raise ValueError(f"nr_zdata={nz} but parsed {len(z_layers)} z spacing values")

    z_centers = np.cumsum(np.array(z_layers)) - np.array(z_layers) / 2.0
    z_idx = int(np.argmin(np.abs(z_centers - z_target_m)))
    z_low = int(np.searchsorted(z_centers, z_target_m, side="right") - 1)
    z_low = max(0, min(z_low, nz - 1))
    z_high = min(z_low + 1, nz - 1)
    if z_high == z_low:
        alpha = 0.0
    else:
        alpha = float((z_target_m - z_centers[z_low]) / (z_centers[z_high] - z_centers[z_low]))
        alpha = max(0.0, min(1.0, alpha))

    arr = np.fromfile(edt_path, dtype=np.float32)
    expected = nx * ny * nz * nvar
    if arr.size != expected:
        raise ValueError(f"EDT size mismatch: got {arr.size}, expected {expected}")

    data = arr.reshape((nvar, nz, ny, nx))

    def find_var(keywords: List[str], required: bool = True) -> int:
        for i, name in enumerate(var_names):
            low = name.lower()
            if all(k.lower() in low for k in keywords):
                return i
        if required:
            raise ValueError(f"Cannot find variable by keywords: {keywords}")
        return -1

    oidx = find_var(["objects"])
    tidx = find_var(["potential", "temperature"])
    rhidx = find_var(["relative", "humidity"])
    wsidx = find_var(["wind speed"])
    qidx = find_var(["specific", "humidity"])
    lad_idx = find_var(["vegetation", "lad"], required=False)

    obj_low = data[oidx, z_low, :, :]
    obj_high = data[oidx, z_high, :, :]
    obj = obj_low
    t_c = (1.0 - alpha) * data[tidx, z_low, :, :] + alpha * data[tidx, z_high, :, :]
    rh = (1.0 - alpha) * data[rhidx, z_low, :, :] + alpha * data[rhidx, z_high, :, :]
    ws = (1.0 - alpha) * data[wsidx, z_low, :, :] + alpha * data[wsidx, z_high, :, :]
    q_gkg = (1.0 - alpha) * data[qidx, z_low, :, :] + alpha * data[qidx, z_high, :, :]
    lad_low = data[lad_idx, z_low, :, :] if lad_idx >= 0 else None
    lad_high = data[lad_idx, z_high, :, :] if lad_idx >= 0 else None

    compare_mask, domain_meta = _build_envi_compare_domain(
        obj_low, obj_high, lad_low, lad_high, t_c, rh, ws, q_gkg
    )
    t_c = np.where(compare_mask, t_c, np.nan)
    rh = np.where(compare_mask, rh, np.nan)
    ws = np.where(compare_mask, ws, np.nan)
    q_gkg = np.where(compare_mask, q_gkg, np.nan)
    obj = np.where(compare_mask, obj, np.nan)

    model_rotation_deg = _extract_float("model_rotation", txt, 0.0)
    if apply_rotation and abs(model_rotation_deg) > 1e-9:
        t_c = _rotate_grid_nearest(t_c, model_rotation_deg)
        rh = _rotate_grid_nearest(rh, model_rotation_deg)
        ws = _rotate_grid_nearest(ws, model_rotation_deg)
        q_gkg = _rotate_grid_nearest(q_gkg, model_rotation_deg)

    return {
        "Objects": obj,
        "T_c": t_c,
        "RH_pct": rh,
        "WS": ws,
        "q_gkg": q_gkg,
        "z_idx": np.array([z_idx], dtype=np.int32),
        "z_low": np.array([z_low], dtype=np.int32),
        "z_high": np.array([z_high], dtype=np.int32),
        "z_alpha": np.array([alpha], dtype=np.float64),
        "z_center_m": np.array([z_centers[z_idx]], dtype=np.float64),
        "z_center_low_m": np.array([z_centers[z_low]], dtype=np.float64),
        "z_center_high_m": np.array([z_centers[z_high]], dtype=np.float64),
        "nx": np.array([nx], dtype=np.int32),
        "ny": np.array([ny], dtype=np.int32),
        "model_rotation_deg": np.array([model_rotation_deg], dtype=np.float64),
        **domain_meta,
    }


def read_vtk_field(vtk_path: Path, field_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns x, y, value arrays for FIELD attribute in ASCII VTK POLYDATA.
    value shape:
      - scalar -> (N,)
      - vector -> (N, 3)
    """
    txt = vtk_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()

    n_points = None
    i_points = None
    for i, line in enumerate(lines):
        if line.startswith("POINTS "):
            parts = line.split()
            n_points = int(parts[1])
            i_points = i + 1
            break
    if n_points is None or i_points is None:
        raise ValueError(f"Invalid VTK (POINTS missing): {vtk_path}")

    nums: List[float] = []
    j = i_points
    while len(nums) < n_points * 3 and j < len(lines):
        nums.extend(float(v) for v in lines[j].split())
        j += 1
    if len(nums) < n_points * 3:
        raise ValueError(f"Not enough point coordinates in {vtk_path}")
    pts = np.array(nums[: n_points * 3], dtype=float).reshape((-1, 3))
    x = pts[:, 0]
    y = pts[:, 1]

    field_header = f"{field_name} "
    fdim = None
    n_tuples = None
    field_start = None
    for i, line in enumerate(lines):
        if line.startswith(field_header):
            parts = line.split()
            # e.g. T 1 30404 float, U 3 30404 float
            fdim = int(parts[1])
            n_tuples = int(parts[2])
            field_start = i + 1
            break
    if fdim is None or n_tuples is None or field_start is None:
        raise ValueError(f"Field '{field_name}' not found in {vtk_path}")
    if n_tuples != n_points:
        raise ValueError(f"Field tuples {n_tuples} != points {n_points} in {vtk_path}")

    vals: List[float] = []
    j = field_start
    while len(vals) < n_points * fdim and j < len(lines):
        vals.extend(float(v) for v in lines[j].split())
        j += 1
    if len(vals) < n_points * fdim:
        raise ValueError(f"Not enough field values for '{field_name}' in {vtk_path}")

    arr = np.array(vals[: n_points * fdim], dtype=float)
    if fdim == 1:
        arr = arr.reshape((-1,))
    else:
        arr = arr.reshape((-1, fdim))
    return x, y, arr


def quantize_openfoam_slice(
    x: np.ndarray,
    y: np.ndarray,
    t_c: np.ndarray,
    ws_xy: np.ndarray,
    ws_3d: np.ndarray,
    rh: np.ndarray,
    q_gkg: np.ndarray,
    dx_m: float = 4.0,
    dy_m: float = 4.0,
) -> Dict[str, np.ndarray]:
    origin_x = dx_m * np.rint(np.nanmin(x) / dx_m)
    origin_y = dy_m * np.rint(np.nanmin(y) / dy_m)

    ix = np.rint((x - origin_x) / dx_m).astype(np.int32)
    iy = np.rint((y - origin_y) / dy_m).astype(np.int32)

    if ix.size == 0 or iy.size == 0:
        raise ValueError("OpenFOAM slice contains no sample points")
    if int(ix.min()) < 0 or int(iy.min()) < 0:
        raise ValueError("Quantized OpenFOAM slice produced negative grid indices")

    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    flat = iy.astype(np.int64) * nx + ix.astype(np.int64)
    n_cells = nx * ny

    counts = np.bincount(flat, minlength=n_cells)
    filled = counts > 0
    filled_cells = int(np.count_nonzero(filled))
    duplicate_cells = int(np.count_nonzero(counts > 1))

    def mean_grid(values: np.ndarray) -> np.ndarray:
        sums = np.bincount(flat, weights=values, minlength=n_cells)
        grid = np.full(n_cells, np.nan, dtype=float)
        grid[filled] = sums[filled] / counts[filled]
        return grid.reshape((ny, nx))

    return {
        "T_c": mean_grid(t_c),
        "WS_xy": mean_grid(ws_xy),
        "WS_3d": mean_grid(ws_3d),
        "RH_pct": mean_grid(rh),
        "q_gkg": mean_grid(q_gkg),
        "x": origin_x + dx_m * np.arange(nx, dtype=float),
        "y": origin_y + dy_m * np.arange(ny, dtype=float),
        "raw_points": np.array([x.size], dtype=np.int32),
        "filled_cells": np.array([filled_cells], dtype=np.int32),
        "fill_ratio": np.array([filled_cells / n_cells if n_cells else 0.0], dtype=np.float64),
        "duplicate_cells": np.array([duplicate_cells], dtype=np.int32),
        "grid_dx_m": np.array([dx_m], dtype=np.float64),
        "grid_dy_m": np.array([dy_m], dtype=np.float64),
    }


def build_openfoam_grids(case_dir: Path, time_name: str, z_m: float) -> Dict[str, np.ndarray]:
    tag = vtk_height_tag(z_m)

    candidate_bases = [
        case_dir / "postProcessing" / "air" / "reportSlices" / time_name,
        case_dir / "postProcessing" / "reportSlices" / time_name,
    ]
    base = next((p for p in candidate_bases if p.exists()), None)
    if base is None:
        raise FileNotFoundError(
            f"Missing reportSlices directory for time {time_name}; checked: "
            + ", ".join(str(p) for p in candidate_bases)
        )

    merged_vtk = base / f"{tag}.vtk"
    split_t_vtk = base / f"T_{tag}.vtk"
    split_u_vtk = base / f"U_{tag}.vtk"
    split_w_vtk = base / f"w_{tag}.vtk"

    if merged_vtk.exists():
        x_t, y_t, t_k = read_vtk_field(merged_vtk, "T")
        x_u, y_u, u = read_vtk_field(merged_vtk, "U")
        _, _, w_kgkg = read_vtk_field(merged_vtk, "w")
    elif split_t_vtk.exists() and split_u_vtk.exists() and split_w_vtk.exists():
        x_t, y_t, t_k = read_vtk_field(split_t_vtk, "T")
        x_u, y_u, u = read_vtk_field(split_u_vtk, "U")
        _, _, w_kgkg = read_vtk_field(split_w_vtk, "w")
    else:
        raise FileNotFoundError(
            f"Missing OpenFOAM slice vtk for {tag} under {base}; expected either {merged_vtk.name} or T/U/w split files"
        )

    if t_k.shape[0] != u.shape[0] or t_k.shape[0] != w_kgkg.shape[0]:
        raise ValueError("T, U, w sample sizes do not match")

    # assume same point ordering for T/U/w slice
    x = x_t
    y = y_t
    ws_xy = np.linalg.norm(u[:, :2], axis=1)
    ws_3d = np.linalg.norm(u[:, :3], axis=1)
    t_c = t_k - 273.15
    q_gkg = w_kgkg * 1000.0

    rh_vtk = base / f"RH_{tag}.vtk"
    rh_mode = "direct"
    if rh_vtk.exists():
        _, _, rh = read_vtk_field(rh_vtk, "RH")
    else:
        rh = rh_from_q_t_p(q=w_kgkg, t_k=t_k, p_pa=101325.0) * 100.0
        rh_mode = "from_w_local"

    foam = quantize_openfoam_slice(x, y, t_c, ws_xy, ws_3d, rh, q_gkg)

    foam["T_c"] = _screen_range(foam["T_c"], -50.0, 80.0, include_low=False)
    foam["RH_pct"] = _screen_range(foam["RH_pct"], 0.0, 100.0, include_high=True)
    foam["WS_xy"] = _screen_range(foam["WS_xy"], 0.0, 80.0)
    foam["WS_3d"] = _screen_range(foam["WS_3d"], 0.0, 80.0)
    foam["q_gkg"] = _screen_range(foam["q_gkg"], 0.0, 50.0)

    foam["rh_mode"] = np.array([rh_mode])
    return foam


def interpolate_small_holes(
    field: np.ndarray,
    valid_target: np.ndarray,
    max_radius: int = 1,
    min_neighbors: int = 3,
    max_hole_neighbors: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    filled = field.copy()
    mask = np.zeros_like(valid_target, dtype=bool)
    ny, nx = field.shape
    for j in range(ny):
        for i in range(nx):
            if np.isfinite(field[j, i]) or not valid_target[j, i]:
                continue
            vals: list[float] = []
            total_candidates = 0
            for dj in range(-max_radius, max_radius + 1):
                for di in range(-max_radius, max_radius + 1):
                    if dj == 0 and di == 0:
                        continue
                    jj = j + dj
                    ii = i + di
                    if 0 <= jj < ny and 0 <= ii < nx:
                        total_candidates += 1
                        if np.isfinite(field[jj, ii]):
                            vals.append(float(field[jj, ii]))
            if len(vals) >= min_neighbors and total_candidates <= max_hole_neighbors:
                filled[j, i] = float(np.mean(vals))
                mask[j, i] = True
    return filled, mask


def compare_on_overlap(
    envi: Dict[str, np.ndarray], foam: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, float | np.ndarray]]:
    ny = min(envi["T_c"].shape[0], foam["T_c"].shape[0])
    nx = min(envi["T_c"].shape[1], foam["T_c"].shape[1])

    out: Dict[str, Dict[str, float | np.ndarray]] = {}
    envi_valid_target = np.isfinite(envi["T_c"][:ny, :nx]) & np.isfinite(envi["RH_pct"][:ny, :nx]) & np.isfinite(envi["WS"][:ny, :nx]) & np.isfinite(envi["q_gkg"][:ny, :nx])
    out["interp_masks"] = {}

    for key in ("T_c", "RH_pct", "q_gkg"):
        a = envi[key][:ny, :nx]
        b_raw = foam[key][:ny, :nx]
        if key == "T_c":
            if np.isfinite(np.nanmedian(a)) and np.nanmedian(a) > 150:
                a = a - 273.15
            if np.isfinite(np.nanmedian(b_raw)) and np.nanmedian(b_raw) > 150:
                b_raw = b_raw - 273.15
        b, interp_mask = interpolate_small_holes(b_raw, envi_valid_target)
        out["interp_masks"][key] = interp_mask
        m = np.isfinite(a) & np.isfinite(b)
        diff = np.full_like(a, np.nan, dtype=float)
        diff[m] = b[m] - a[m]

        if np.any(m):
            mae = float(np.nanmean(np.abs(diff[m])))
            bias = float(np.nanmean(diff[m]))
            rmse = float(math.sqrt(np.nanmean(diff[m] ** 2)))
        else:
            mae = float("nan")
            bias = float("nan")
            rmse = float("nan")

        out[key] = {
            "envi": a,
            "foam": b,
            "foam_raw": b_raw,
            "diff": diff,
            "mae": mae,
            "bias": bias,
            "rmse": rmse,
            "valid_overlap_cells": float(np.count_nonzero(m)),
        }

    a_ws = envi["WS"][:ny, :nx]
    for ws_key in ("WS_xy", "WS_3d"):
        b_raw = foam[ws_key][:ny, :nx]
        b_ws, interp_mask = interpolate_small_holes(b_raw, envi_valid_target)
        out["interp_masks"][ws_key] = interp_mask
        m = np.isfinite(a_ws) & np.isfinite(b_ws)
        diff = np.full_like(a_ws, np.nan, dtype=float)
        diff[m] = b_ws[m] - a_ws[m]
        if np.any(m):
            mae = float(np.nanmean(np.abs(diff[m])))
            bias = float(np.nanmean(diff[m]))
            rmse = float(math.sqrt(np.nanmean(diff[m] ** 2)))
        else:
            mae = float("nan")
            bias = float("nan")
            rmse = float("nan")
        out[ws_key] = {
            "envi": a_ws,
            "foam": b_ws,
            "foam_raw": b_raw,
            "diff": diff,
            "mae": mae,
            "bias": bias,
            "rmse": rmse,
            "valid_overlap_cells": float(np.count_nonzero(m)),
        }

    out["shape"] = {"ny": float(ny), "nx": float(nx)}
    return out

def save_plots(
    comp: Dict[str, Dict[str, float | np.ndarray]], out_png: Path, z_label: str
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(4, 3, figsize=(14, 18), constrained_layout=True)
    items = [
        ("T_c", "Temperature (degC)"),
        ("RH_pct", "Relative Humidity (%)"),
        ("WS_xy", "Wind Speed |U_xy| (m/s)"),
        ("q_gkg", "Specific humidity (g/kg)"),
    ]

    value_cmap = plt.cm.get_cmap("viridis").copy()
    value_cmap.set_bad(color="#ffffff")
    diff_cmap = plt.cm.get_cmap("coolwarm").copy()
    diff_cmap.set_bad(color="#ffffff")
    hole_cmap = ListedColormap(["#00000000", "#ff00ff"])
    hole_cmap.set_bad(color="#00000000")
    hole_norm_vmin = 0
    hole_norm_vmax = 1

    foam_valid_all = np.isfinite(comp["T_c"]["foam"]) & np.isfinite(comp["RH_pct"]["foam"]) & np.isfinite(comp["WS_xy"]["foam"]) & np.isfinite(comp["q_gkg"]["foam"])
    foam_raw_valid_all = np.isfinite(comp["T_c"]["foam_raw"]) & np.isfinite(comp["RH_pct"]["foam_raw"]) & np.isfinite(comp["WS_xy"]["foam_raw"]) & np.isfinite(comp["q_gkg"]["foam_raw"])
    unresolved_holes = (~foam_valid_all & foam_raw_valid_all).astype(int)
    raw_invalid = (~foam_raw_valid_all).astype(int)
    unresolved_holes = unresolved_holes.astype(float)
    unresolved_holes[unresolved_holes == 0] = np.nan
    raw_invalid = raw_invalid.astype(float)
    raw_invalid[raw_invalid == 0] = np.nan
    unresolved_or_raw_holes = np.where(np.isnan(unresolved_holes), raw_invalid, unresolved_holes)
    unresolved_or_raw_holes = np.where(np.isfinite(unresolved_or_raw_holes), 1.0, np.nan)
    interp_union = np.zeros_like(foam_valid_all, dtype=bool)
    for mask in comp.get("interp_masks", {}).values():
        interp_union |= mask
    interp_overlay = interp_union.astype(float)
    interp_overlay[interp_overlay == 0] = np.nan
    unresolved_overlay = (envi_valid := (np.isfinite(comp["T_c"]["envi"]) & np.isfinite(comp["RH_pct"]["envi"]) & np.isfinite(comp["WS_xy"]["envi"]) & np.isfinite(comp["q_gkg"]["envi"]))) & ~foam_valid_all
    unresolved_overlay = unresolved_overlay.astype(float)
    unresolved_overlay[unresolved_overlay == 0] = np.nan
    building_like_mask = (~envi_valid).astype(float)
    building_like_mask[building_like_mask == 0] = np.nan
    white_mask_cmap = ListedColormap(["#00000000", "#ffffff"])
    white_mask_cmap.set_bad(color="#00000000")
    pink_mask_cmap = ListedColormap(["#00000000", "#ff00ff"])
    pink_mask_cmap.set_bad(color="#00000000")
    white_mask_vmin = 0
    white_mask_vmax = 1
    pink_mask_vmin = 0
    pink_mask_vmax = 1
    del envi_valid

    from matplotlib import colormaps
    value_cmap = colormaps.get_cmap("viridis").copy()
    value_cmap.set_bad(color="#ffffff")
    diff_cmap = colormaps.get_cmap("coolwarm").copy()
    diff_cmap.set_bad(color="#ffffff")
    hole_cmap = pink_mask_cmap
    hole_norm_vmin = 0
    hole_norm_vmax = 1
    white_overlay = building_like_mask
    pink_overlay = unresolved_overlay
    interp_mask_overlay = interp_overlay
    white_overlay_cmap = white_mask_cmap
    pink_overlay_cmap = pink_mask_cmap
    interp_overlay_cmap = ListedColormap(["#00000000", "#00ffff"])
    interp_overlay_cmap.set_bad(color="#00000000")
    interp_overlay_vmin = 0
    interp_overlay_vmax = 1
    white_overlay_vmin = 0
    white_overlay_vmax = 1
    pink_overlay_vmin = 0
    pink_overlay_vmax = 1
    _ = unresolved_or_raw_holes

    white_mask = white_overlay
    pink_mask = pink_overlay
    interp_mask = interp_mask_overlay
    white_mask_cmap = white_overlay_cmap
    pink_mask_cmap = pink_overlay_cmap
    interp_mask_cmap = interp_overlay_cmap
    white_mask_vmin = white_overlay_vmin
    white_mask_vmax = white_overlay_vmax
    pink_mask_vmin = pink_overlay_vmin
    pink_mask_vmax = pink_overlay_vmax
    interp_mask_vmin = interp_overlay_vmin
    interp_mask_vmax = interp_overlay_vmax

    del foam_valid_all, foam_raw_valid_all, raw_invalid, unresolved_holes, unresolved_or_raw_holes, interp_union, interp_overlay, unresolved_overlay, building_like_mask
    del white_overlay, pink_overlay, interp_mask_overlay, white_overlay_cmap, pink_overlay_cmap, interp_overlay_cmap
    del white_overlay_vmin, white_overlay_vmax, pink_overlay_vmin, pink_overlay_vmax, interp_overlay_vmin, interp_overlay_vmax
    del hole_cmap, hole_norm_vmin, hole_norm_vmax

    value_cmap = colormaps.get_cmap("viridis").copy()
    value_cmap.set_bad(color="#ffffff")
    diff_cmap = colormaps.get_cmap("coolwarm").copy()
    diff_cmap.set_bad(color="#ffffff")
























































    from matplotlib.colors import ListedColormap as _ListedColormapUnused
    del _ListedColormapUnused

    for r, (k, title) in enumerate(items):
        a = comp[k]["envi"]
        b = comp[k]["foam"]
        d = comp[k]["diff"]
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and isinstance(d, np.ndarray)

        vmin = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), 2)
        vmax = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), 98)

        im0 = axes[r, 0].imshow(a, origin="lower", cmap=value_cmap, vmin=vmin, vmax=vmax)
        axes[r, 0].set_title(f"ENVI {z_label} {title}")
        axes[r, 0].imshow(white_mask, origin="lower", cmap=white_mask_cmap, vmin=white_mask_vmin, vmax=white_mask_vmax)
        plt.colorbar(im0, ax=axes[r, 0], fraction=0.046)

        im1 = axes[r, 1].imshow(b, origin="lower", cmap=value_cmap, vmin=vmin, vmax=vmax)
        interp_count = int(np.count_nonzero(comp["interp_masks"].get(k, np.zeros_like(b, dtype=bool))))
        axes[r, 1].set_title(f"OpenFOAM {z_label} {title} (interp {interp_count})")
        axes[r, 1].imshow(white_mask, origin="lower", cmap=white_mask_cmap, vmin=white_mask_vmin, vmax=white_mask_vmax)
        axes[r, 1].imshow(pink_mask, origin="lower", cmap=pink_mask_cmap, vmin=pink_mask_vmin, vmax=pink_mask_vmax)
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046)

        dlim = np.nanpercentile(np.abs(d[np.isfinite(d)]), 98) if np.any(np.isfinite(d)) else 1.0
        im2 = axes[r, 2].imshow(d, origin="lower", cmap=diff_cmap, vmin=-dlim, vmax=dlim)
        axes[r, 2].set_title(f"Diff (OpenFOAM - ENVI)")
        axes[r, 2].imshow(white_mask, origin="lower", cmap=white_mask_cmap, vmin=white_mask_vmin, vmax=white_mask_vmax)
        axes[r, 2].imshow(pink_mask, origin="lower", cmap=pink_mask_cmap, vmin=pink_mask_vmin, vmax=pink_mask_vmax)
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046)

        if r == 0:
            axes[r, 1].imshow(interp_mask, origin="lower", cmap=interp_mask_cmap, vmin=interp_mask_vmin, vmax=interp_mask_vmax, alpha=0.35)
            axes[r, 1].text(0.01, 0.01, "white=building/invalid ENVI, pink=unresolved OF hole, cyan=interpolated cells", transform=axes[r, 1].transAxes, fontsize=7, color="black", bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    mask_fig, mask_axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    foam_valid = np.isfinite(comp["T_c"]["foam"]) & np.isfinite(comp["RH_pct"]["foam"]) & np.isfinite(comp["WS_xy"]["foam"]) & np.isfinite(comp["q_gkg"]["foam"])
    envi_valid = np.isfinite(comp["T_c"]["envi"]) & np.isfinite(comp["RH_pct"]["envi"]) & np.isfinite(comp["WS_xy"]["envi"]) & np.isfinite(comp["q_gkg"]["envi"])
    overlap_valid = foam_valid & envi_valid
    mask_cmap = ListedColormap(["#ffffff", "#000000"])
    for ax, mask, title in (
        (mask_axes[0], foam_valid, f"OpenFOAM valid mask {z_label}"),
        (mask_axes[1], envi_valid, f"ENVI valid mask {z_label}"),
        (mask_axes[2], overlap_valid, f"Overlap valid mask {z_label}"),
    ):
        im = ax.imshow(mask.astype(int), origin="lower", cmap=mask_cmap, vmin=0, vmax=1)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, ticks=[0, 1])
    mask_png = out_png.with_name(out_png.stem + "_valid_mask.png")
    mask_fig.savefig(mask_png, dpi=180)
    plt.close(mask_fig)

    nan_fig, nan_axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    nan_only = np.isfinite(envi_valid.astype(float))
    foam_nan = (~foam_valid).astype(int)
    overlap_gap = (envi_valid & ~foam_valid).astype(int)
    for ax, mask, title in (
        (nan_axes[0], foam_nan, f"OpenFOAM NaN cells {z_label}"),
        (nan_axes[1], overlap_gap, f"ENVI-valid / OF-missing {z_label}"),
    ):
        im = ax.imshow(mask, origin="lower", cmap=ListedColormap(["#ffffff", "#ff00ff"]), vmin=0, vmax=1)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, ticks=[0, 1])
    nan_png = out_png.with_name(out_png.stem + "_nan_mask.png")
    nan_fig.savefig(nan_png, dpi=180)
    plt.close(nan_fig)

    print(f"[OK] Valid mask ({z_label}): {mask_png}")
    print(f"[OK] NaN mask ({z_label}): {nan_png}")

    return mask_png, nan_png

def summarize_nan_masks(
    comp: Dict[str, Dict[str, float | np.ndarray]]
) -> Dict[str, int]:
    foam_valid = np.isfinite(comp["T_c"]["foam"]) & np.isfinite(comp["RH_pct"]["foam"]) & np.isfinite(comp["WS_xy"]["foam"]) & np.isfinite(comp["q_gkg"]["foam"])
    foam_raw_valid = np.isfinite(comp["T_c"]["foam_raw"]) & np.isfinite(comp["RH_pct"]["foam_raw"]) & np.isfinite(comp["WS_xy"]["foam_raw"]) & np.isfinite(comp["q_gkg"]["foam_raw"])
    envi_valid = np.isfinite(comp["T_c"]["envi"]) & np.isfinite(comp["RH_pct"]["envi"]) & np.isfinite(comp["WS_xy"]["envi"]) & np.isfinite(comp["q_gkg"]["envi"])
    overlap_gap_raw = envi_valid & ~foam_raw_valid
    overlap_gap_filled = envi_valid & ~foam_valid
    interp_total = 0
    for mask in comp.get("interp_masks", {}).values():
        interp_total += int(np.count_nonzero(mask))
    return {
        "foam_missing_cells_raw": int(np.count_nonzero(~foam_raw_valid)),
        "envi_valid_of_missing_cells_raw": int(np.count_nonzero(overlap_gap_raw)),
        "foam_valid_cells_filled": int(np.count_nonzero(foam_valid)),
        "envi_valid_of_missing_cells_filled": int(np.count_nonzero(overlap_gap_filled)),
        "interp_total_cells": interp_total,
    }



def append_summary_section(
    comp: Dict[str, Dict[str, float | np.ndarray]],
    parts: List[str],
    args: argparse.Namespace,
    envi_meta: Dict[str, np.ndarray],
    foam_meta: Dict[str, np.ndarray],
    z_target_m: float,
) -> None:
    def line(k: str, cn: str, unit: str) -> str:
        mae = comp[k]["mae"]
        bias = comp[k]["bias"]
        rmse = comp[k]["rmse"]
        return f"| {cn} | {mae:.3f} | {bias:.3f} | {rmse:.3f} | {unit} |"

    ny = int(comp["shape"]["ny"])
    nx = int(comp["shape"]["nx"])
    zc = float(envi_meta["z_center_m"][0])
    zcl = float(envi_meta["z_center_low_m"][0])
    zch = float(envi_meta["z_center_high_m"][0])
    za = float(envi_meta["z_alpha"][0])
    rot = float(envi_meta["model_rotation_deg"][0])
    compare_domain = str(envi_meta["compare_domain"][0])
    valid_air_cells = int(envi_meta["valid_air_cells"][0])
    valid_veg_cells = int(envi_meta["valid_vegetation_cells"][0])
    valid_compare_cells = int(envi_meta["valid_compare_cells"][0])
    rh_mode = str(foam_meta["rh_mode"][0])
    raw_points = int(foam_meta["raw_points"][0])
    filled_cells = int(foam_meta["filled_cells"][0])
    fill_ratio = float(foam_meta["fill_ratio"][0])
    duplicate_cells = int(foam_meta["duplicate_cells"][0])
    grid_dx = float(foam_meta["grid_dx_m"][0])
    grid_dy = float(foam_meta["grid_dy_m"][0])
    foam_nx = int(np.asarray(foam_meta["x"]).size)
    foam_ny = int(np.asarray(foam_meta["y"]).size)
    rh_note = (
        "OpenFOAM RH from RH_*.vtk"
        if rh_mode == "direct"
        else "OpenFOAM RH from local w field + T (Tetens)"
    )

    parts.append(
        f"""## Height pair: OpenFOAM {z_target_m:g} m vs ENVI {float(envi_meta.get('z_target_m', [z_target_m])[0]):g} m (ENVI z-center {zc:.3f} m)
- Overlap window: `{nx} x {ny}`
- RH source: {rh_note}
- ENVI vertical interpolation: low={zcl:.3f} m, high={zch:.3f} m, alpha={za:.3f}
- ENVI compare domain: `{compare_domain}` (`air={valid_air_cells}`, `vegetation={valid_veg_cells}`, `total={valid_compare_cells}`)
- ENVI model_rotation: {rot:.5f} deg ({'applied' if args.apply_model_rotation else 'not applied'})
- OpenFOAM quantized grid: `{foam_nx} x {foam_ny}` at `{grid_dx:.1f} x {grid_dy:.1f} m`
- OpenFOAM raw points / filled cells: `{raw_points} / {filled_cells}` (fill ratio `{fill_ratio:.4f}`)
- OpenFOAM duplicate quantized cells: `{duplicate_cells}`
- Valid overlap cells: `T={int(comp["T_c"]["valid_overlap_cells"])}`, `RH={int(comp["RH_pct"]["valid_overlap_cells"])}`, `WS={int(comp["WS_xy"]["valid_overlap_cells"])}`, `q={int(comp["q_gkg"]["valid_overlap_cells"])}`

### Error statistics (OpenFOAM - ENVI)
| Variable | MAE | Bias | RMSE | Unit |
|---|---:|---:|---:|---|
{line("T_c", "Temperature", "degC")}
{line("RH_pct", "Relative Humidity", "%")}
{line("WS_xy", "Wind Speed |U_xy|", "m/s")}
{line("WS_3d", "Wind Speed |U|", "m/s")}
{line("q_gkg", "Specific humidity", "g/kg")}
"""
    )


def write_combined_summary(
    sections: List[str],
    out_md: Path,
    args: argparse.Namespace,
    figure_names: List[str],
) -> None:
    fig_lines = "\n".join(f"- `{fn}`" for fn in figure_names)
    header = f"""# Slice comparison (AOTI ENVI-met vs OpenFOAM)

## Setup
- ENVI EDX: `{args.envi_edx}`
- ENVI EDT: `{args.envi_edt}`
- OpenFOAM case: `{args.foam_case}`
- OpenFOAM time: `{args.foam_time}`
- ENVI auto time map: `{args.auto_envi_time_map}`
- ENVI model rotation applied: `{args.apply_model_rotation}`
- Heights (m): `{", ".join(str(z) for z in args.z_m)}`

## Figures
{fig_lines}

"""
    txt = header + "\n".join(sections)
    txt += """
## Notes
- Bias sign: `Bias > 0` means OpenFOAM is higher than ENVI.
- Default ENVI compare domain is physically plausible `air + vegetation` cells; building/interior placeholders are excluded.
- ENVI temperature uses **potential air temperature** from the AT file (see EDX `name_variables`).
- OpenFOAM wind speed is reported as both **horizontal** \\(|U_{xy}|\\) and **3D** \\(|U|\\); ENVI “Wind Speed” is the reported scalar wind.
- Specific humidity: ENVI in g/kg; OpenFOAM `w` converted with `*1000`.
"""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(txt, encoding="utf-8")


def main() -> None:
    args = parse_args()
    envi_edx, envi_edt = resolve_envi_paths(args)
    args.envi_edx = envi_edx
    args.envi_edt = envi_edt
    out_dir = args.out_dir
    out_md = out_dir / f"compare_slices_{args.foam_time}_summary.md"
    sections: List[str] = []
    figure_names: List[str] = []

    z_pairs = parse_z_pairs(args)

    for foam_z_m, envi_z_m in z_pairs:
        tag = vtk_height_tag(foam_z_m)
        z_label = f"{foam_z_m:g} m"
        out_png = out_dir / f"compare_{tag}_{args.foam_time}.png"

        envi = read_envi_slice(
            args.envi_edx, args.envi_edt, float(envi_z_m), apply_rotation=args.apply_model_rotation
        )
        envi["z_target_m"] = np.array([float(envi_z_m)], dtype=np.float64)
        foam = build_openfoam_grids(args.foam_case, args.foam_time, float(foam_z_m))
        comp = compare_on_overlap(envi, foam)
        mask_png = None
        nan_png = None
        if not args.no_plots:
            mask_png, nan_png = save_plots(comp, out_png, z_label=z_label)
        nan_stats = summarize_nan_masks(comp)
        append_summary_section(comp, sections, args, envi, foam, z_target_m=foam_z_m)
        sections.append(
            f"- Raw OF missing cells: `{nan_stats['foam_missing_cells_raw']}`; raw ENVI-valid but OF-missing cells: `{nan_stats['envi_valid_of_missing_cells_raw']}`; filled OF valid cells: `{nan_stats['foam_valid_cells_filled']}`; filled ENVI-valid but OF-missing cells: `{nan_stats['envi_valid_of_missing_cells_filled']}`; interpolated cell count (sum across variables): `{nan_stats['interp_total_cells']}`\n"
        )
        if not args.no_plots:
            figure_names.append(str(out_png.resolve()))
            figure_names.append(str(mask_png.resolve()))
            figure_names.append(str(nan_png.resolve()))
            print(f"[OK] Figure ({z_label}): {out_png}")

    write_combined_summary(sections, out_md, args, figure_names)
    print(f"[OK] Summary: {out_md}")


if __name__ == "__main__":
    main()
