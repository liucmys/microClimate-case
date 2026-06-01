#!/usr/bin/env python3
"""
Compare OpenFOAM wind field slices (slicesDict format) vs AOTI ENVI-met wind output.

Reads unstructured VTK POLYDATA slices from windFieldSimulation / windField_1.0_tree
and interpolates AOTI structured-grid wind data onto the same points for comparison.

Output: wind speed contour side-by-side + difference plots, wind vector quiver plots,
and per-height scatter + error statistics.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ─── VTK (slicesDict format) ────────────────────────────────────────────────

def read_vtk_polydata_fields(vtk_path: Path) -> Dict[str, np.ndarray]:
    """Read ASCII VTK POLYDATA with cell-centered field data.

    This format (OpenFOAM sampleSurface on slice plane):
      POINTS N float   — vertex coordinates
      POLYGONS M K     — cell connectivity (K = M + sum of vertex counts)
      FIELD attributes F
        name dim M data_type

    Fields are cell-centered (M = nCells). Returns cell centers as x, y, z.
    """
    txt = vtk_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()

    # ── POINTS ──
    n_points = None
    i_points = None
    for i, line in enumerate(lines):
        if line.startswith("POINTS "):
            parts = line.split()
            n_points = int(parts[1])
            i_points = i + 1
            break
    if n_points is None:
        raise ValueError(f"POINTS not found in {vtk_path}")

    nums: List[float] = []
    j = i_points
    while len(nums) < n_points * 3 and j < len(lines):
        nums.extend(float(v) for v in lines[j].split())
        j += 1
    pts = np.array(nums[: n_points * 3], dtype=float).reshape((-1, 3))

    # ── POLYGONS ──
    n_polys = None
    i_polys = None
    for i, line in enumerate(lines):
        if line.startswith("POLYGONS "):
            parts = line.split()
            n_polys = int(parts[1])
            i_polys = i + 1
            break
    if n_polys is None:
        raise ValueError(f"POLYGONS not found in {vtk_path}")

    poly_inds: List[int] = []
    j = i_polys
    while j < len(lines):
        parts = lines[j].split()
        if not parts:
            j += 1
            continue
        # Stop when we hit FIELD or non-numeric header
        if parts[0] == "FIELD":
            break
        try:
            for v in parts:
                poly_inds.append(int(v))
        except ValueError:
            break
        j += 1

    # Parse polygon connectivity: each poly starts with nVerts, then vertex indices
    cell_x = np.full(n_polys, np.nan, dtype=float)
    cell_y = np.full(n_polys, np.nan, dtype=float)
    cell_z = np.full(n_polys, np.nan, dtype=float)
    pos = 0
    for ci in range(n_polys):
        nv = poly_inds[pos]
        pos += 1
        vidx = np.array(poly_inds[pos:pos + nv], dtype=int)
        pos += nv
        if nv > 0 and vidx.max() < n_points:
            p = pts[vidx]
            cell_x[ci] = p[:, 0].mean()
            cell_y[ci] = p[:, 1].mean()
            cell_z[ci] = p[:, 2].mean()

    out: Dict[str, np.ndarray] = {"x": cell_x, "y": cell_y, "z": cell_z}

    # ── FIELD attributes ──
    field_count = None
    for i, line in enumerate(lines):
        if line.startswith("FIELD attributes "):
            field_count = int(line.split()[2])
            field_start = i + 1
            break
    if field_count is None:
        return out

    li = field_start
    for _ in range(field_count):
        header = lines[li].strip()
        parts = header.split()
        fname = parts[0]
        fdim = int(parts[1])
        n_tuples = int(parts[2])
        li += 1

        vals: List[float] = []
        while len(vals) < n_tuples * fdim and li < len(lines):
            vals.extend(float(v) for v in lines[li].split())
            li += 1
        arr = np.array(vals[: n_tuples * fdim], dtype=float)
        if fdim == 1:
            out[fname] = arr[:n_polys]
        else:
            out[fname] = arr.reshape((-1, fdim))

    return out


# ─── AOTI ENVI-met EDX/EDT ──────────────────────────────────────────────────

def read_envi_wind(
    edx_path: Path,
    edt_path: Path,
    z_target_m: float,
    model_rotation_deg: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Read ENVI-met wind fields at target height z.

    Returns dict with: u, v, w, ws (wind speed), x_center, y_center, z_centers,
    model_rotation_deg. All fields are 2D (ny, nx) masked with NaN where no air.
    """
    txt = edx_path.read_text(encoding="utf-8", errors="replace")

    def _int(tag):
        m = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", txt)
        if not m:
            raise ValueError(f"Tag <{tag}> not found")
        return int(m.group(1))

    def _floats(tag):
        m = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", txt, flags=re.S)
        if not m:
            raise ValueError(f"Tag <{tag}> not found")
        return [float(v.strip()) for v in m.group(1).split(",") if v.strip()]

    def _var_names():
        m = re.search(r"<name_variables>\s*(.*?)\s*</name_variables>", txt, flags=re.S)
        if not m:
            raise ValueError("<name_variables> not found")
        return [v.strip() for v in m.group(1).split(",")]

    def _float_default(tag, default=0.0):
        m = re.search(rf"<{tag}>\s*([0-9Ee+.\-]+)\s*</{tag}>", txt)
        if not m:
            return default
        return float(m.group(1))

    nx = _int("nr_xdata")
    ny = _int("nr_ydata")
    nz = _int("nr_zdata")
    nvar = _int("nr_variables")
    var_names = _var_names()
    spacing_x = _floats("spacing_x")
    spacing_y = _floats("spacing_y")
    spacing_z = _floats("spacing_z")
    model_rot = _float_default("model_rotation", 0.0)

    if model_rotation_deg is not None:
        model_rot = model_rotation_deg

    # Find variable indices
    def find_var(keywords):
        for i, name in enumerate(var_names):
            low = name.lower()
            if all(k.lower() in low for k in keywords):
                return i
        raise ValueError(f"Cannot find variable by: {keywords}")

    u_idx = find_var(["flow u"])
    v_idx = find_var(["flow v"])
    w_idx = find_var(["flow w"])
    ws_idx = find_var(["wind speed"])
    obj_idx = find_var(["objects"])

    # z layer centers
    z_cum = np.cumsum(np.array(spacing_z))
    z_centers = z_cum - np.array(spacing_z) / 2.0

    # Interpolation weights for target z
    z_low = int(np.searchsorted(z_centers, z_target_m, side="right") - 1)
    z_low = max(0, min(z_low, nz - 1))
    z_high = min(z_low + 1, nz - 1)
    if z_high == z_low:
        alpha = 0.0
    else:
        alpha = float((z_target_m - z_centers[z_low]) / (z_centers[z_high] - z_centers[z_low]))
        alpha = max(0.0, min(1.0, alpha))

    # Read binary EDT
    arr = np.fromfile(edt_path, dtype=np.float32)
    expected = nx * ny * nz * nvar
    if arr.size != expected:
        raise ValueError(f"EDT size mismatch: {arr.size} vs {expected}")
    data = arr.reshape((nvar, nz, ny, nx))  # [var, z, y, x]

    # Mask: air cells only (object=0)
    obj_low = data[obj_idx, z_low, :, :]
    obj_high = data[obj_idx, z_high, :, :]
    mask_air = (
        np.isfinite(obj_low) & np.isfinite(obj_high) &
        (obj_low == 0) & (obj_high == 0)
    )

    # Interpolate
    def _interp(idx):
        slab = (1.0 - alpha) * data[idx, z_low, :, :] + alpha * data[idx, z_high, :, :]
        return np.where(mask_air, slab, np.nan)

    u = _interp(u_idx)
    v = _interp(v_idx)
    w = _interp(w_idx)
    ws = _interp(ws_idx)

    # Cell-center coordinates for ENVI grid
    x_edges = np.cumsum(np.array([0.0] + spacing_x))
    y_edges = np.cumsum(np.array([0.0] + spacing_y))
    x_center = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_center = 0.5 * (y_edges[:-1] + y_edges[1:])

    return {
        "u": u, "v": v, "w": w, "ws": ws,
        "x_center": x_center, "y_center": y_center,
        "z_centers": z_centers,
        "z_low": z_low, "z_high": z_high, "z_alpha": alpha,
        "z_target_actual": (1 - alpha) * z_centers[z_low] + alpha * z_centers[z_high],
        "model_rotation_deg": model_rot,
        "nx": nx, "ny": ny,
    }


# ─── Interpolation ──────────────────────────────────────────────────────────

def interp_envi_to_foam_points(
    envi: Dict[str, np.ndarray],
    foam_x: np.ndarray,
    foam_y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Bilinearly interpolate ENVI fields to OpenFOAM unstructured points.

    ENVI grid is regular 4m x 4m. Uses fast nearest-2D lookup for speed.
    """
    xc = envi["x_center"]  # (nx,)
    yc = envi["y_center"]  # (ny,)
    dx = xc[1] - xc[0] if len(xc) > 1 else 4.0
    dy = yc[1] - yc[0] if len(yc) > 1 else 4.0

    # Index lookup
    ix = np.clip(((foam_x - xc[0]) / dx).astype(int), 0, len(xc) - 1)
    iy = np.clip(((foam_y - yc[0]) / dy).astype(int), 0, len(yc) - 1)

    # Bilinear weights
    fx = (foam_x - xc[ix]) / dx
    fy = (foam_y - yc[iy]) / dy
    fx = np.clip(fx, 0, 1)
    fy = np.clip(fy, 0, 1)

    ix1 = np.clip(ix + 1, 0, len(xc) - 1)
    iy1 = np.clip(iy + 1, 0, len(yc) - 1)

    def _interp(field_2d):
        # field_2d shape: (ny, nx)
        v00 = field_2d[iy, ix]
        v10 = field_2d[iy, ix1]
        v01 = field_2d[iy1, ix]
        v11 = field_2d[iy1, ix1]
        v0 = (1 - fx) * v00 + fx * v10
        v1 = (1 - fx) * v01 + fx * v11
        return (1 - fy) * v0 + fy * v1

    out = {}
    for key in ("u", "v", "w", "ws"):
        out[key] = _interp(envi[key])
    return out


# ─── Rotate ENVI grid (nearest-neighbor) ────────────────────────────────────

def rotate_grid_nearest(field_2d: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate 2D field by angle_deg around center using nearest-neighbor."""
    if abs(angle_deg) < 1e-12:
        return field_2d
    ny, nx = field_2d.shape
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    out = np.full_like(field_2d, np.nan)
    yy, xx = np.mgrid[0:ny, 0:nx]
    # inverse rotation: find source coordinate for each output pixel
    src_x = c * (xx - cx) - s * (yy - cy) + cx
    src_y = s * (xx - cx) + c * (yy - cy) + cy
    si = np.clip(np.round(src_x).astype(int), 0, nx - 1)
    sj = np.clip(np.round(src_y).astype(int), 0, ny - 1)
    out[yy, xx] = field_2d[sj, si]
    return out


# ─── Scatter-to-image helper ────────────────────────────────────────────────

def grid_from_points(
    x: np.ndarray, y: np.ndarray, vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map scattered (x, y, value) onto a regular grid via unique coordinates.

    Uses np.unique + dict lookup — same approach as microClimate_vox scripts.
    Falls back to fixed 4m-grid binning when mesh is too refined (building heights).

    Returns: img (ny, nx), x_axis (nx,), y_axis (ny,)
    """
    xu = np.unique(x)
    yu = np.unique(y)

    # If mesh is coarsely structured, use exact dict mapping (zero artifacts)
    if xu.size <= 200 and yu.size <= 300:
        nx = xu.size
        ny = yu.size
        img = np.full((ny, nx), np.nan, dtype=float)
        x_to_i = {v: i for i, v in enumerate(xu)}
        y_to_j = {v: j for j, v in enumerate(yu)}
        for xi, yi, vi in zip(x, y, vals):
            if np.isfinite(vi):
                img[y_to_j[yi], x_to_i[xi]] = vi
        return img, xu, yu

    # Refined mesh: bin to 4m ENVI-aligned grid (133 x 250)
    dx = 4.0
    x0 = 2.0   # first cell center for 4m grid starting at x=0
    y0 = 2.0
    nx = 134   # covers x=[0, 536] with dx=4, cell centers at 2,6,...,534
    ny = 250   # covers y=[0, 1000]

    xi = np.clip(np.round((x - x0) / dx).astype(int), 0, nx - 1)
    yi = np.clip(np.round((y - y0) / dx).astype(int), 0, ny - 1)

    img = np.full((ny, nx), np.nan, dtype=float)
    count = np.zeros((ny, nx), dtype=int)
    valid = np.isfinite(vals)
    for i, j, v in zip(xi[valid], yi[valid], vals[valid]):
        if np.isnan(img[j, i]):
            img[j, i] = v
        else:
            img[j, i] += v
        count[j, i] += 1
    mask = count > 0
    img[mask] /= count[mask]

    x_axis = x0 + np.arange(nx) * dx
    y_axis = y0 + np.arange(ny) * dx
    return img, x_axis, y_axis


# ─── Plotting ───────────────────────────────────────────────────────────────

def _add_quiver(ax, u_img, v_img, x_axis, y_axis, step, color, scale):
    """Overlay wind vector arrows on an existing axis."""
    u_sub = u_img[::step, ::step]
    v_sub = v_img[::step, ::step]
    x_sub = x_axis[::step]
    y_sub = y_axis[::step]
    xx, yy = np.meshgrid(x_sub, y_sub)
    ax.quiver(xx, yy, u_sub, v_sub, color=color, scale=scale, width=0.002,
              headwidth=3, headlength=4, alpha=0.8)


def plot_comparison(
    foam_ws: np.ndarray, envi_ws: np.ndarray,
    foam_u: np.ndarray, foam_v: np.ndarray,
    envi_u: np.ndarray, envi_v: np.ndarray,
    x_img: np.ndarray, y_img: np.ndarray,
    z_label: str, case_label: str, out_png: Path,
    envi_label: str = "AOTI",
    quiver_step: int = 6,
) -> None:
    """3-panel: ENVI contour+quiver, OF contour+quiver, diff contour."""
    diff = foam_ws - envi_ws

    vals = np.concatenate([
        foam_ws[np.isfinite(foam_ws)],
        envi_ws[np.isfinite(envi_ws)],
    ])
    if vals.size == 0:
        print(f"  [SKIP] {z_label}: no valid data")
        return
    vmin = float(np.nanpercentile(vals, 2))
    vmax = float(np.nanpercentile(vals, 98)) * 1.1

    diff_vals = diff[np.isfinite(diff)]
    dlim = float(np.nanpercentile(np.abs(diff_vals), 98)) if diff_vals.size > 0 else 1.0
    if dlim <= 0:
        dlim = 1.0

    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), constrained_layout=True)

    # Panel 1: ENVI contour + quiver
    im0 = axes[0].imshow(envi_ws, origin="lower", cmap="jet",
                         vmin=vmin, vmax=vmax,
                         extent=[x_img[0], x_img[-1], y_img[0], y_img[-1]])
    _add_quiver(axes[0], envi_u, envi_v, x_img, y_img, quiver_step, "white", 40)
    axes[0].set_title(f"{envi_label} Wind {z_label}")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, label="m/s")

    # Panel 2: OF contour + quiver
    im1 = axes[1].imshow(foam_ws, origin="lower", cmap="jet",
                         vmin=vmin, vmax=vmax,
                         extent=[x_img[0], x_img[-1], y_img[0], y_img[-1]])
    _add_quiver(axes[1], foam_u, foam_v, x_img, y_img, quiver_step, "white", 40)
    axes[1].set_title(f"OpenFOAM {case_label} Wind {z_label}")
    axes[1].set_xlabel("x (m)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, label="m/s")

    # Panel 3: diff
    im2 = axes[2].imshow(diff, origin="lower", cmap="coolwarm",
                         vmin=-dlim, vmax=dlim,
                         extent=[x_img[0], x_img[-1], y_img[0], y_img[-1]])
    axes[2].set_title(f"Diff (OF − AOTI)")
    axes[2].set_xlabel("x (m)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, label="m/s")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def compute_error_stats(
    foam_vals: np.ndarray,
    envi_vals: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE, bias, RMSE, R² between two arrays."""
    mask = np.isfinite(foam_vals) & np.isfinite(envi_vals)
    fv = foam_vals[mask]
    ev = envi_vals[mask]
    if fv.size < 10:
        return {"mae": float("nan"), "bias": float("nan"), "rmse": float("nan"), "r2": float("nan")}

    diff = fv - ev
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    rmse = float(math.sqrt(np.mean(diff**2)))
    ss_res = np.sum(diff**2)
    ss_tot = np.sum((ev - np.mean(ev))**2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "bias": bias, "rmse": rmse, "r2": r2}


# ─── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description="Compare OpenFOAM wind slices vs AOTI ENVI-met wind field"
    )
    ap.add_argument(
        "--foam-case",
        type=Path,
        required=True,
        nargs="+",
        help="OpenFOAM case directory(ies), e.g. windFieldSimulation windField_1.0_tree",
    )
    ap.add_argument(
        "--foam-time",
        default="2000",
        help="Time folder under postProcessing/slicesDict (default: 2000)",
    )
    ap.add_argument(
        "--envi-edx",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5 First Flow Field.EDX"
        ),
        help="AOTI EDX file",
    )
    ap.add_argument(
        "--envi-edt",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5 First Flow Field.EDT"
        ),
        help="AOTI EDT file",
    )
    ap.add_argument(
        "--heights",
        type=float,
        nargs="+",
        default=[1.5, 10.0, 100.0, 150.0],
        help="Heights (m) to compare (default: 1.5 10 100 150)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/openfoam12/microClimate/analysis/wind_compare"),
        help="Output directory",
    )
    ap.add_argument(
        "--apply-model-rotation",
        action="store_true",
        help="Apply ENVI model_rotation to ENVI slices",
    )
    ap.add_argument(
        "--envi-label",
        default="AOTI",
        help="Label for ENVI data in plots",
    )
    return ap.parse_args()


def vtk_height_tag(z_m: float) -> str:
    """Map height to VTK filename tag."""
    zr = round(z_m, 6)
    if abs(zr - 1.5) < 1e-3:
        return "z1.5"
    if abs(zr - round(zr)) < 1e-3:
        return f"z{int(round(zr))}"
    raise ValueError(f"No VTK naming rule for height {z_m}")


def process_one_case(
    foam_case: Path,
    foam_time: str,
    envi: Dict[str, np.ndarray],
    heights: List[float],
    out_dir: Path,
    envi_label: str,
    apply_rotation: bool,
) -> List[str]:
    """Compare one OpenFOAM case against ENVI data."""
    slices_dir = foam_case / "postProcessing" / "slicesDict" / foam_time
    if not slices_dir.exists():
        print(f"[WARN] slices dir not found: {slices_dir}")
        return []

    case_name = foam_case.name
    case_out = out_dir / case_name
    case_out.mkdir(parents=True, exist_ok=True)
    reports: List[str] = []

    for z_m in heights:
        tag = vtk_height_tag(z_m)
        vtk_path = slices_dir / f"{tag}.vtk"
        if not vtk_path.exists():
            print(f"  [SKIP] {tag}.vtk not found in {slices_dir}")
            continue

        z_label = f"z={z_m:g}m"
        print(f"  Processing {case_name} {z_label} ...")

        # Read OpenFOAM slice
        foam = read_vtk_polydata_fields(vtk_path)
        if "U" not in foam:
            print(f"  [SKIP] {z_label}: no U field in VTK")
            continue

        foam_x = foam["x"]
        foam_y = foam["y"]
        foam_u = foam["U"][:, 0]
        foam_v = foam["U"][:, 1]
        # foam_w = foam["U"][:, 2] if U is 3D
        foam_ws = np.sqrt(foam_u**2 + foam_v**2)

        # Interpolate ENVI to OpenFOAM points
        envi_on_foam = interp_envi_to_foam_points(envi, foam_x, foam_y)

        # Map to regular grid via unique coordinates (no binning artifacts)
        foam_ws_img, x_img, y_img = grid_from_points(foam_x, foam_y, foam_ws)
        envi_ws_img, _, _ = grid_from_points(foam_x, foam_y, envi_on_foam["ws"])
        foam_u_img, _, _ = grid_from_points(foam_x, foam_y, foam_u)
        foam_v_img, _, _ = grid_from_points(foam_x, foam_y, foam_v)
        envi_u_img, _, _ = grid_from_points(foam_x, foam_y, envi_on_foam["u"])
        envi_v_img, _, _ = grid_from_points(foam_x, foam_y, envi_on_foam["v"])

        # Combined contour + quiver comparison (single 3-panel figure)
        png_contour = case_out / f"wind_compare_{tag}.png"
        plot_comparison(
            foam_ws_img, envi_ws_img,
            foam_u_img, foam_v_img,
            envi_u_img, envi_v_img,
            x_img, y_img,
            z_label, case_name, png_contour, envi_label,
            quiver_step=6,
        )

        # Error statistics
        stats = compute_error_stats(foam_ws, envi_on_foam["ws"])

        print(f"    MAE={stats['mae']:.3f} Bias={stats['bias']:+.3f} "
              f"RMSE={stats['rmse']:.3f} R²={stats['r2']:.3f}")
        reports.append(
            f"| {case_name} | {z_m:g} | {stats['mae']:.3f} | {stats['bias']:+.3f} | "
            f"{stats['rmse']:.3f} | {stats['r2']:.3f} |"
        )

    return reports


def main():
    args = parse_args()

    # Read ENVI once
    print(f"Reading ENVI data from: {args.envi_edx}")
    edx_path = Path(args.envi_edx)
    edt_path = Path(args.envi_edt)
    if not edx_path.exists():
        raise FileNotFoundError(f"EDX not found: {edx_path}")
    if not edt_path.exists():
        raise FileNotFoundError(f"EDT not found: {edt_path}")

    # We read ENVI for the first height (used for all, since we interpolate per-point)
    # Actually we need to re-read per height. But for the architecture here,
    # interp_envi_to_foam_points uses the 2D slice. We read ENVI at each target height
    # inside the loop since grid z-layer interpolation is needed.

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_reports: List[str] = []
    for foam_case in args.foam_case:
        foam_case = Path(foam_case)
        print(f"\n=== Processing {foam_case.name} (t={args.foam_time}) ===")

        # Read ENVI fresh for each case (small overhead, safe)
        reports: List[str] = []
        for z_m in args.heights:
            envi = read_envi_wind(
                edx_path, edt_path, z_m,
                model_rotation_deg=None if not args.apply_model_rotation else 0.16,
            )
            # Apply rotation to ENVI 2D fields if requested
            if args.apply_model_rotation and abs(envi["model_rotation_deg"]) > 1e-9:
                rot = envi["model_rotation_deg"]
                envi["u"] = rotate_grid_nearest(envi["u"], rot)
                envi["v"] = rotate_grid_nearest(envi["v"], rot)
                envi["w"] = rotate_grid_nearest(envi["w"], rot)
                envi["ws"] = rotate_grid_nearest(envi["ws"], rot)

            report_lines = process_one_case(
                foam_case, args.foam_time, envi, [z_m],
                out_dir, args.envi_label,
                args.apply_model_rotation,
            )
            reports.extend(report_lines)

        all_reports.extend(reports)

    # Write summary
    if all_reports:
        md_path = out_dir / f"wind_compare_t{args.foam_time}_summary.md"
        header = f"""# Wind Field Comparison: OpenFOAM vs {args.envi_label}

## Setup
- ENVI EDX: `{edx_path}`
- ENVI EDT: `{edt_path}`
- OpenFOAM cases: {[str(c) for c in args.foam_case]}
- Time: t={args.foam_time}
- Model rotation applied: {args.apply_model_rotation}

## Error Statistics (OpenFOAM − AOTI)
| Case | Height (m) | MAE (m/s) | Bias (m/s) | RMSE (m/s) | R² |
|---|---:|---:|---:|---:|---|
"""
        md_path.write_text(header + "\n".join(all_reports) + "\n", encoding="utf-8")
        print(f"\n[OK] Summary: {md_path}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
