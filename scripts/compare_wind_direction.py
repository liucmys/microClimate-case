#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare ENVI-met vs OpenFOAM wind direction on horizontal slices.

Inputs
- ENVI AT EDX/EDT: reads Flow u / Flow v (m/s) and Objects mask.
- OpenFOAM reportSlices VTK: reads vector U from U_<tag>.vtk.

Outputs
- One PNG per height: ENVI theta, OpenFOAM theta, ?theta (wrapTo180).
- One Markdown summary with per-height circular error stats.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare wind direction ENVI-met vs OpenFOAM slices")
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
        default=Path("/home/leezai/lcs/openfoam/microClimate_vox/case_voxel_aoti8_noVeg"),
        help="OpenFOAM case path",
    )
    ap.add_argument("--foam-time", default="28800", help="OpenFOAM reportSlices time folder")
    ap.add_argument(
        "--auto-envi-time-map",
        action="store_true",
        help="Auto-select ENVI AT file by foam-time (25200->07:00:00, 28800->07:59:59)",
    )
    ap.add_argument(
        "--apply-model-rotation",
        action="store_true",
        help="Apply ENVI model_rotation to ENVI grids before overlap comparison",
    )
    ap.add_argument(
        "--mirror-y",
        action="store_true",
        help=(
            "Apply ENVI->OpenFOAM mirrorY transform before comparison "
            "(flip ENVI grid in Y and invert v component)."
        ),
    )
    ap.add_argument(
        "--swap-uv",
        action="store_true",
        help="Swap ENVI u/v components before comparison (u<->v).",
    )
    ap.add_argument("--invert-u", action="store_true", help="Invert ENVI u component sign (u=-u).")
    ap.add_argument("--invert-v", action="store_true", help="Invert ENVI v component sign (v=-v).")
    ap.add_argument(
        "--auto-align-envi",
        action="store_true",
        help=(
            "Auto-search ENVI component transforms (mirror/swap/invert) and pick "
            "the lowest-mean MAE(dtheta) across all heights."
        ),
    )
    ap.add_argument(
        "--z-m",
        type=float,
        nargs="+",
        default=[11.68, 93.515, 143.462],
        help="Heights (m) to compare; VTK tags must exist in reportSlices",
    )
    ap.add_argument(
        "--min-speed",
        type=float,
        default=0.2,
        help="Only evaluate direction where both speeds exceed this (m/s)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/leezai/lcs/openfoam/microClimate_vox/analysis/wind_dir_compare_28800"),
        help="Output directory for PNG and Markdown",
    )
    ap.add_argument("--no-plots", action="store_true", help="Skip PNG output")
    return ap.parse_args()


def _extract_int(tag: str, text: str) -> int:
    m = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", text)
    if not m:
        raise ValueError(f"Cannot find tag <{tag}>")
    return int(m.group(1))


def _extract_float(tag: str, text: str, default: float = 0.0) -> float:
    m = re.search(rf"<{tag}>\s*([0-9Ee+.\-]+)\s*</{tag}>", text)
    if not m:
        return default
    return float(m.group(1))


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
        raise ValueError(f"auto time-map does not support foam-time={foam_time}")
    edx, edt = mapping[foam_time]
    if not edx.exists() or not edt.exists():
        raise FileNotFoundError(f"Auto-mapped ENVI files missing: {edx} / {edt}")
    return edx, edt


def vtk_height_tag(z_m: float) -> str:
    zr = round(float(z_m), 6)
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
    zr10 = round(zr * 10.0)
    if abs(zr * 10.0 - zr10) < 1e-3:
        i = int(zr10 // 10)
        d = int(abs(zr10) % 10)
        return f"z{i}p{d}"
    raise ValueError(f"No VTK naming rule for height {z_m} m")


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


def read_envi_uv(
    edx_path: Path, edt_path: Path, z_target_m: float, apply_rotation: bool
) -> Dict[str, np.ndarray]:
    txt = edx_path.read_text(encoding="utf-8", errors="replace")
    nx = _extract_int("nr_xdata", txt)
    ny = _extract_int("nr_ydata", txt)
    nz = _extract_int("nr_zdata", txt)
    nvar = _extract_int("nr_variables", txt)
    z_layers = _extract_float_list("spacing_z", txt)
    var_names = _extract_var_names(txt)
    if len(var_names) != nvar:
        raise ValueError("nr_variables mismatch vs parsed names")
    if len(z_layers) != nz:
        raise ValueError("nr_zdata mismatch vs spacing_z")

    def find_var(keywords: List[str]) -> int:
        for i, name in enumerate(var_names):
            low = name.lower()
            if all(k.lower() in low for k in keywords):
                return i
        raise ValueError(f"Cannot find variable by keywords: {keywords}")

    oidx = find_var(["objects"])
    uidx = find_var(["flow u"])
    vidx = find_var(["flow v"])

    z_centers = np.cumsum(np.array(z_layers)) - np.array(z_layers) / 2.0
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

    obj_low = data[oidx, z_low, :, :]
    obj_high = data[oidx, z_high, :, :]
    mask_air = np.isfinite(obj_low) & np.isfinite(obj_high) & (obj_low == 0) & (obj_high == 0)

    u = (1.0 - alpha) * data[uidx, z_low, :, :] + alpha * data[uidx, z_high, :, :]
    v = (1.0 - alpha) * data[vidx, z_low, :, :] + alpha * data[vidx, z_high, :, :]
    u = np.where(mask_air, u, np.nan)
    v = np.where(mask_air, v, np.nan)

    model_rotation_deg = _extract_float("model_rotation", txt, 0.0)
    if apply_rotation and abs(model_rotation_deg) > 1e-9:
        u = _rotate_grid_nearest(u, model_rotation_deg)
        v = _rotate_grid_nearest(v, model_rotation_deg)

    return {
        "u": u,
        "v": v,
        "nx": np.array([nx], dtype=np.int32),
        "ny": np.array([ny], dtype=np.int32),
        "model_rotation_deg": np.array([model_rotation_deg], dtype=np.float64),
        "z_low": np.array([z_low], dtype=np.int32),
        "z_high": np.array([z_high], dtype=np.int32),
        "z_alpha": np.array([alpha], dtype=np.float64),
        "z_center_low_m": np.array([z_centers[z_low]], dtype=np.float64),
        "z_center_high_m": np.array([z_centers[z_high]], dtype=np.float64),
    }


def apply_mirror_y(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mirror the field along Y for coordinate mapping:
    - reverse Y axis (rows)
    - invert v component sign
    """
    u2 = u[::-1, :]
    v2 = -v[::-1, :]
    return u2, v2


def apply_component_ops(
    u: np.ndarray, v: np.ndarray, *, swap_uv: bool, invert_u: bool, invert_v: bool
) -> Tuple[np.ndarray, np.ndarray]:
    if swap_uv:
        u, v = v, u
    if invert_u:
        u = -u
    if invert_v:
        v = -v
    return u, v


def read_vtk_u_grid(vtk_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    lines = vtk_path.read_text(encoding="utf-8", errors="replace").splitlines()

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

    field_start = None
    for i, line in enumerate(lines):
        if line.startswith("U "):
            field_start = i + 1
            break
    if field_start is None:
        raise ValueError(f"U field not found in {vtk_path}")

    vals: List[float] = []
    j = field_start
    while len(vals) < n_points * 3 and j < len(lines):
        vals.extend(float(v) for v in lines[j].split())
        j += 1
    if len(vals) < n_points * 3:
        raise ValueError(f"Not enough U values in {vtk_path}")

    uvec = np.array(vals[: n_points * 3], dtype=float).reshape((-1, 3))

    xu = np.unique(x)
    yu = np.unique(y)
    nx = xu.size
    ny = yu.size
    u = np.full((ny, nx), np.nan, dtype=float)
    v = np.full((ny, nx), np.nan, dtype=float)
    x_to_i = {v0: i for i, v0 in enumerate(xu)}
    y_to_j = {v0: j for j, v0 in enumerate(yu)}
    for xi, yi, vec in zip(x, y, uvec):
        u[y_to_j[yi], x_to_i[xi]] = vec[0]
        v[y_to_j[yi], x_to_i[xi]] = vec[1]
    return u, v


def wrap_to_180(deg: np.ndarray) -> np.ndarray:
    out = (deg + 180.0) % 360.0 - 180.0
    # keep -180 as 180 for nicer statistics
    out = np.where(out <= -180.0 + 1e-12, out + 360.0, out)
    return out


def direction_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    th = np.degrees(np.arctan2(v, u))
    return wrap_to_180(th)


def compute_stats(delta_deg: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(delta_deg)
    if not np.any(m):
        return {"mae_deg": float("nan"), "bias_deg": float("nan"), "rmse_deg": float("nan"), "p90_abs_deg": float("nan"), "flip_pct": float("nan")}
    d = delta_deg[m]
    mae = float(np.mean(np.abs(d)))
    bias = float(np.mean(d))
    rmse = float(math.sqrt(np.mean(d**2)))
    p90 = float(np.percentile(np.abs(d), 90))
    flip = float(100.0 * np.mean(np.abs(d) > 90.0))
    return {"mae_deg": mae, "bias_deg": bias, "rmse_deg": rmse, "p90_abs_deg": p90, "flip_pct": flip}


def _iter_align_configs() -> List[Tuple[bool, bool, bool, bool]]:
    configs: List[Tuple[bool, bool, bool, bool]] = []
    for mirror_y in (False, True):
        for swap_uv in (False, True):
            for invert_u in (False, True):
                for invert_v in (False, True):
                    configs.append((mirror_y, swap_uv, invert_u, invert_v))
    return configs


def _apply_align_config(
    u: np.ndarray,
    v: np.ndarray,
    *,
    mirror_y: bool,
    swap_uv: bool,
    invert_u: bool,
    invert_v: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    uu, vv = apply_component_ops(u, v, swap_uv=swap_uv, invert_u=invert_u, invert_v=invert_v)
    if mirror_y:
        uu, vv = apply_mirror_y(uu, vv)
    return uu, vv


def _best_align_config(
    heights_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    min_speed: float,
) -> Tuple[bool, bool, bool, bool, float]:
    """
    heights_data entries: (envi_u, envi_v, foam_u, foam_v) for each z.
    Returns best config and mean MAE.
    """
    best_cfg: Tuple[bool, bool, bool, bool] | None = None
    best_score = float("inf")
    for cfg in _iter_align_configs():
        mirror_y, swap_uv, invert_u, invert_v = cfg
        maes: List[float] = []
        for eu_raw, ev_raw, fu, fv in heights_data:
            eu, ev = _apply_align_config(
                eu_raw,
                ev_raw,
                mirror_y=mirror_y,
                swap_uv=swap_uv,
                invert_u=invert_u,
                invert_v=invert_v,
            )
            ny = min(eu.shape[0], fu.shape[0])
            nx = min(eu.shape[1], fu.shape[1])
            eu = eu[:ny, :nx]
            ev = ev[:ny, :nx]
            fu2 = fu[:ny, :nx]
            fv2 = fv[:ny, :nx]
            sp_envi = np.sqrt(eu**2 + ev**2)
            sp_foam = np.sqrt(fu2**2 + fv2**2)
            theta_envi = direction_deg(eu, ev)
            theta_foam = direction_deg(fu2, fv2)
            m = (
                np.isfinite(theta_envi)
                & np.isfinite(theta_foam)
                & (sp_envi > min_speed)
                & (sp_foam > min_speed)
            )
            if not np.any(m):
                continue
            dtheta = wrap_to_180(theta_foam[m] - theta_envi[m])
            maes.append(float(np.mean(np.abs(dtheta))))
        if not maes:
            continue
        score = float(np.mean(maes))
        if score < best_score:
            best_score = score
            best_cfg = cfg
    if best_cfg is None:
        return (False, False, False, False, float("nan"))
    return (*best_cfg, best_score)


def save_plot(theta_envi: np.ndarray, theta_foam: np.ndarray, dtheta: np.ndarray, out_png: Path, z_label: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    cmap = "twilight"

    im0 = axes[0].imshow(theta_envi, origin="lower", cmap=cmap, vmin=-180, vmax=180)
    axes[0].set_title(f"ENVI WindDir theta ({z_label}) [deg]")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(theta_foam, origin="lower", cmap=cmap, vmin=-180, vmax=180)
    axes[1].set_title(f"OpenFOAM WindDir theta ({z_label}) [deg]")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(dtheta, origin="lower", cmap="coolwarm", vmin=-180, vmax=180)
    axes[2].set_title("dtheta = wrapTo180(FOAM - ENVI) [deg]")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.envi_edx, args.envi_edt = resolve_envi_paths(args)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parts: List[str] = []
    fig_paths: List[str] = []

    preloaded: List[Tuple[float, str, Dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
    for z_m in args.z_m:
        tag = vtk_height_tag(z_m)
        vtk_u = args.foam_case / "postProcessing" / "reportSlices" / args.foam_time / f"U_{tag}.vtk"
        if not vtk_u.exists():
            raise FileNotFoundError(f"Missing OpenFOAM slice: {vtk_u}")
        envi = read_envi_uv(args.envi_edx, args.envi_edt, float(z_m), apply_rotation=args.apply_model_rotation)
        fu, fv = read_vtk_u_grid(vtk_u)
        preloaded.append((float(z_m), tag, envi, fu, fv))

    selected_mirror_y = args.mirror_y
    selected_swap_uv = args.swap_uv
    selected_invert_u = args.invert_u
    selected_invert_v = args.invert_v
    auto_best_mean_mae = float("nan")
    if args.auto_align_envi:
        heights_data = [(d["u"], d["v"], fu, fv) for _, _, d, fu, fv in preloaded]
        (
            selected_mirror_y,
            selected_swap_uv,
            selected_invert_u,
            selected_invert_v,
            auto_best_mean_mae,
        ) = _best_align_config(heights_data, min_speed=args.min_speed)

    header = f"""# Wind direction comparison (ENVI-met vs OpenFOAM)

## Setup
- ENVI EDX: `{args.envi_edx}`
- ENVI EDT: `{args.envi_edt}`
- OpenFOAM case: `{args.foam_case}`
- OpenFOAM time: `{args.foam_time}`
- ENVI auto time map: `{args.auto_envi_time_map}`
- ENVI model rotation applied: `{args.apply_model_rotation}`
- ENVI mirrorY applied: `{selected_mirror_y}`
- ENVI swap_uv: `{selected_swap_uv}`, invert_u: `{selected_invert_u}`, invert_v: `{selected_invert_v}`
- ENVI auto-align searched: `{args.auto_align_envi}`
- ENVI auto-align mean MAE(dtheta): `{auto_best_mean_mae:.3f}` deg
- Heights (m): `{", ".join(str(z) for z in args.z_m)}`
- Direction mask: evaluate only where both speeds > `{args.min_speed}` m/s

## Figures
"""
    for z_m, tag, envi, fu, fv in preloaded:

        eu = envi["u"]
        ev = envi["v"]
        eu, ev = _apply_align_config(
            eu,
            ev,
            mirror_y=selected_mirror_y,
            swap_uv=selected_swap_uv,
            invert_u=selected_invert_u,
            invert_v=selected_invert_v,
        )

        ny = min(eu.shape[0], fu.shape[0])
        nx = min(eu.shape[1], fu.shape[1])
        eu = eu[:ny, :nx]
        ev = ev[:ny, :nx]
        fu = fu[:ny, :nx]
        fv = fv[:ny, :nx]

        sp_envi = np.sqrt(eu**2 + ev**2)
        sp_foam = np.sqrt(fu**2 + fv**2)

        theta_envi = direction_deg(eu, ev)
        theta_foam = direction_deg(fu, fv)

        m = np.isfinite(theta_envi) & np.isfinite(theta_foam) & (sp_envi > args.min_speed) & (sp_foam > args.min_speed)
        dtheta = np.full((ny, nx), np.nan, dtype=float)
        dtheta[m] = wrap_to_180(theta_foam[m] - theta_envi[m])

        stats = compute_stats(dtheta)

        out_png = out_dir / f"winddir_{tag}_{args.foam_time}.png"
        if not args.no_plots:
            save_plot(theta_envi, theta_foam, dtheta, out_png, z_label=f"z={z_m:g}m")
            fig_paths.append(str(out_png.resolve()))

        rot = float(envi["model_rotation_deg"][0])
        zcl = float(envi["z_center_low_m"][0])
        zch = float(envi["z_center_high_m"][0])
        za = float(envi["z_alpha"][0])
        parts.append(
            f"""## Height: {z_m:g} m (`{tag}`)
- Overlap window: `{nx} x {ny}`
- ENVI vertical interpolation: low={zcl:.3f} m, high={zch:.3f} m, alpha={za:.3f}
- ENVI model_rotation: {rot:.5f} deg ({'applied' if args.apply_model_rotation else 'not applied'})

### Direction error stats (dtheta = wrapTo180(FOAM - ENVI))
| Metric | Value | Unit |
|---|---:|---|
| MAE | {stats['mae_deg']:.3f} | deg |
| Bias | {stats['bias_deg']:.3f} | deg |
| RMSE | {stats['rmse_deg']:.3f} | deg |
| P90(|dtheta|) | {stats['p90_abs_deg']:.3f} | deg |
| Flip(|dtheta|>90deg) | {stats['flip_pct']:.3f} | % |
"""
        )

    fig_lines = "\n".join(f"- `{p}`" for p in fig_paths) if fig_paths else "- (plots skipped)"
    out_md = out_dir / f"winddir_compare_{args.foam_time}_summary.md"
    out_md.write_text(header + fig_lines + "\n\n" + "\n".join(parts), encoding="utf-8")
    print(f"[OK] Summary: {out_md}")
    if fig_paths:
        print(f"[OK] Figures: {len(fig_paths)}")


if __name__ == "__main__":
    main()

