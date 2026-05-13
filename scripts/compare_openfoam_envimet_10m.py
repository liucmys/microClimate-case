#!/usr/bin/env python3
"""
Compare ENVI-met vs OpenFOAM outputs on horizontal slices (default 10/100/150 m):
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
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from scripts.meteo_utils import rh_from_q_t_p


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare ENVI-met and OpenFOAM outputs on slices")
    ap.add_argument(
        "--envi-atmos-dir",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/microClimate_vox/AOTI8-1.0_output/atmosphere"),
        help="Directory containing ENVI AT EDX/EDT files (used when auto-mapping time)",
    )
    ap.add_argument(
        "--envi-edx",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/microClimate_vox/AOTI8-1.0_output/atmosphere/"
            "AOTI8-1.0_AT_2024-11-09_07.59.59.EDX"
        ),
        help="ENVI-met AT EDX path",
    )
    ap.add_argument(
        "--envi-edt",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/microClimate_vox/AOTI8-1.0_output/atmosphere/"
            "AOTI8-1.0_AT_2024-11-09_07.59.59.EDT"
        ),
        help="ENVI-met AT EDT path",
    )
    ap.add_argument(
        "--foam-case",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/microClimate_vox/case_voxel_aoti8"),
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
        default=[10.0, 100.0, 150.0],
        help="Heights (m) to compare; VTK tags z10, z100, z150 must exist",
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
            atmos / "AOTI8-1.0_AT_ (initialisation)2024-11-09_07.00.00.EDX",
            atmos / "AOTI8-1.0_AT_ (initialisation)2024-11-09_07.00.00.EDT",
        ),
        28800: (
            atmos / "AOTI8-1.0_AT_2024-11-09_07.59.59.EDX",
            atmos / "AOTI8-1.0_AT_2024-11-09_07.59.59.EDT",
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

    def find_var(keywords: List[str]) -> int:
        for i, name in enumerate(var_names):
            low = name.lower()
            if all(k.lower() in low for k in keywords):
                return i
        raise ValueError(f"Cannot find variable by keywords: {keywords}")

    oidx = find_var(["objects"])
    tidx = find_var(["potential", "temperature"])
    rhidx = find_var(["relative", "humidity"])
    wsidx = find_var(["wind speed"])
    qidx = find_var(["specific", "humidity"])

    obj_low = data[oidx, z_low, :, :]
    obj_high = data[oidx, z_high, :, :]
    obj = obj_low
    t_c = (1.0 - alpha) * data[tidx, z_low, :, :] + alpha * data[tidx, z_high, :, :]
    rh = (1.0 - alpha) * data[rhidx, z_low, :, :] + alpha * data[rhidx, z_high, :, :]
    ws = (1.0 - alpha) * data[wsidx, z_low, :, :] + alpha * data[wsidx, z_high, :, :]
    q_gkg = (1.0 - alpha) * data[qidx, z_low, :, :] + alpha * data[qidx, z_high, :, :]

    mask_air = np.isfinite(obj_low) & np.isfinite(obj_high) & (obj_low == 0) & (obj_high == 0)
    t_c = np.where(mask_air, t_c, np.nan)
    rh = np.where(mask_air, rh, np.nan)
    ws = np.where(mask_air, ws, np.nan)
    q_gkg = np.where(mask_air, q_gkg, np.nan)

    t_c = np.where((t_c > -50) & (t_c < 80), t_c, np.nan)
    rh = np.where((rh >= 0) & (rh <= 100), rh, np.nan)
    ws = np.where((ws >= 0) & (ws < 80), ws, np.nan)
    q_gkg = np.where((q_gkg >= 0) & (q_gkg < 50), q_gkg, np.nan)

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


def build_openfoam_grids(case_dir: Path, time_name: str, z_m: float) -> Dict[str, np.ndarray]:
    base = case_dir / "postProcessing" / "reportSlices" / time_name
    tag = vtk_height_tag(z_m)
    t_vtk = base / f"T_{tag}.vtk"
    u_vtk = base / f"U_{tag}.vtk"
    w_vtk = base / f"w_{tag}.vtk"
    if not t_vtk.exists() or not u_vtk.exists() or not w_vtk.exists():
        raise FileNotFoundError(f"Missing T/U/w vtk for {tag} under {base}")

    x_t, y_t, t_k = read_vtk_field(t_vtk, "T")
    x_u, y_u, u = read_vtk_field(u_vtk, "U")
    _, _, w_kgkg = read_vtk_field(w_vtk, "w")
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
        p = 101325.0
        rh = rh_from_q_t_p(q=w_kgkg, t_k=t_k, p_pa=p) * 100.0
        rh_mode = "from_w_local"

    xu = np.unique(x)
    yu = np.unique(y)
    nx = xu.size
    ny = yu.size

    t_grid = np.full((ny, nx), np.nan, dtype=float)
    wsxy_grid = np.full((ny, nx), np.nan, dtype=float)
    ws3d_grid = np.full((ny, nx), np.nan, dtype=float)
    rh_grid = np.full((ny, nx), np.nan, dtype=float)
    q_grid = np.full((ny, nx), np.nan, dtype=float)

    x_to_i = {v: i for i, v in enumerate(xu)}
    y_to_j = {v: j for j, v in enumerate(yu)}
    for xi, yi, tv, wxy, w3d, rv, qv in zip(x, y, t_c, ws_xy, ws_3d, rh, q_gkg):
        i = x_to_i[xi]
        j = y_to_j[yi]
        t_grid[j, i] = tv
        wsxy_grid[j, i] = wxy
        ws3d_grid[j, i] = w3d
        rh_grid[j, i] = rv
        q_grid[j, i] = qv

    t_grid = np.where((t_grid > -50) & (t_grid < 80), t_grid, np.nan)
    rh_grid = np.where((rh_grid >= 0) & (rh_grid <= 100), rh_grid, np.nan)
    wsxy_grid = np.where((wsxy_grid >= 0) & (wsxy_grid < 80), wsxy_grid, np.nan)
    ws3d_grid = np.where((ws3d_grid >= 0) & (ws3d_grid < 80), ws3d_grid, np.nan)
    q_grid = np.where((q_grid >= 0) & (q_grid < 50), q_grid, np.nan)

    return {
        "T_c": t_grid,
        "WS_xy": wsxy_grid,
        "WS_3d": ws3d_grid,
        "RH_pct": rh_grid,
        "q_gkg": q_grid,
        "x": xu,
        "y": yu,
        "rh_mode": np.array([rh_mode]),
    }


def compare_on_overlap(
    envi: Dict[str, np.ndarray], foam: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, float | np.ndarray]]:
    # Align by top-left overlap size; both are regular dx=dy=4m grids.
    ny = min(envi["T_c"].shape[0], foam["T_c"].shape[0])
    nx = min(envi["T_c"].shape[1], foam["T_c"].shape[1])

    out: Dict[str, Dict[str, float | np.ndarray]] = {}
    # Wind speed is compared against ENVI Wind Speed scalar
    for key in ("T_c", "RH_pct", "q_gkg"):
        a = envi[key][:ny, :nx]
        b = foam[key][:ny, :nx]
        if key == "T_c":
            if np.isfinite(np.nanmedian(a)) and np.nanmedian(a) > 150:
                a = a - 273.15
            if np.isfinite(np.nanmedian(b)) and np.nanmedian(b) > 150:
                b = b - 273.15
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

        out[key] = {"envi": a, "foam": b, "diff": diff, "mae": mae, "bias": bias, "rmse": rmse}

    a_ws = envi["WS"][:ny, :nx]
    for ws_key in ("WS_xy", "WS_3d"):
        b_ws = foam[ws_key][:ny, :nx]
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
        out[ws_key] = {"envi": a_ws, "foam": b_ws, "diff": diff, "mae": mae, "bias": bias, "rmse": rmse}

    out["shape"] = {"ny": float(ny), "nx": float(nx)}
    return out


def save_plots(
    comp: Dict[str, Dict[str, float | np.ndarray]], out_png: Path, z_label: str
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(14, 18), constrained_layout=True)
    items = [
        ("T_c", "Temperature (degC)"),
        ("RH_pct", "Relative Humidity (%)"),
        ("WS_xy", "Wind Speed |U_xy| (m/s)"),
        ("q_gkg", "Specific humidity (g/kg)"),
    ]
    for r, (k, title) in enumerate(items):
        a = comp[k]["envi"]
        b = comp[k]["foam"]
        d = comp[k]["diff"]
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and isinstance(d, np.ndarray)

        vmin = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), 2)
        vmax = np.nanpercentile(np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]]), 98)

        im0 = axes[r, 0].imshow(a, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        axes[r, 0].set_title(f"ENVI {z_label} {title}")
        plt.colorbar(im0, ax=axes[r, 0], fraction=0.046)

        im1 = axes[r, 1].imshow(b, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        axes[r, 1].set_title(f"OpenFOAM {z_label} {title}")
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046)

        dlim = np.nanpercentile(np.abs(d[np.isfinite(d)]), 98) if np.any(np.isfinite(d)) else 1.0
        im2 = axes[r, 2].imshow(d, origin="lower", cmap="coolwarm", vmin=-dlim, vmax=dlim)
        axes[r, 2].set_title(f"Diff (OpenFOAM - ENVI)")
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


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
    rh_mode = str(foam_meta["rh_mode"][0])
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
- ENVI model_rotation: {rot:.5f} deg ({'applied' if args.apply_model_rotation else 'not applied'})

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
        if not args.no_plots:
            save_plots(comp, out_png, z_label=z_label)
        append_summary_section(comp, sections, args, envi, foam, z_target_m=foam_z_m)
        if not args.no_plots:
            figure_names.append(str(out_png.resolve()))
            print(f"[OK] Figure ({z_label}): {out_png}")

    write_combined_summary(sections, out_md, args, figure_names)
    print(f"[OK] Summary: {out_md}")


if __name__ == "__main__":
    main()

