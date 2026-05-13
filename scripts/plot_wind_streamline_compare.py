#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def extract_int(tag: str, text: str) -> int:
    m = re.search(rf"<{tag}>\s*([0-9]+)\s*</{tag}>", text)
    if not m:
        raise ValueError(f"Cannot find <{tag}>")
    return int(m.group(1))


def extract_float_list(tag: str, text: str) -> list[float]:
    m = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", text, flags=re.S)
    if not m:
        raise ValueError(f"Cannot find <{tag}>")
    return [float(v.strip()) for v in m.group(1).split(",") if v.strip()]


def extract_var_names(text: str) -> list[str]:
    m = re.search(r"<name_variables>\s*(.*?)\s*</name_variables>", text, flags=re.S)
    if not m:
        raise ValueError("Cannot find <name_variables>")
    return [v.strip() for v in m.group(1).split(",")]


def read_envi_uv(edx_path: Path, edt_path: Path, z_target_m: float) -> tuple[np.ndarray, np.ndarray]:
    txt = edx_path.read_text(encoding="utf-8", errors="replace")
    nx = extract_int("nr_xdata", txt)
    ny = extract_int("nr_ydata", txt)
    nz = extract_int("nr_zdata", txt)
    nvar = extract_int("nr_variables", txt)
    z_layers = extract_float_list("spacing_z", txt)
    var_names = extract_var_names(txt)
    if len(var_names) != nvar:
        raise ValueError("nr_variables mismatch")

    def find_var(name_part: str) -> int:
        low = name_part.lower()
        for i, n in enumerate(var_names):
            if low in n.lower():
                return i
        raise ValueError(f"Cannot find variable containing '{name_part}'")

    uidx = find_var("Flow u")
    vidx = find_var("Flow v")
    oidx = find_var("Objects")

    zc = np.cumsum(np.array(z_layers)) - np.array(z_layers) / 2.0
    z_low = int(np.searchsorted(zc, z_target_m, side="right") - 1)
    z_low = max(0, min(z_low, nz - 1))
    z_high = min(z_low + 1, nz - 1)
    if z_high == z_low:
        alpha = 0.0
    else:
        alpha = float((z_target_m - zc[z_low]) / (zc[z_high] - zc[z_low]))
        alpha = max(0.0, min(1.0, alpha))

    arr = np.fromfile(edt_path, dtype=np.float32)
    expected = nx * ny * nz * nvar
    if arr.size != expected:
        raise ValueError(f"EDT size mismatch: got {arr.size}, expected {expected}")
    data = arr.reshape((nvar, nz, ny, nx))

    obj_low = data[oidx, z_low]
    obj_high = data[oidx, z_high]
    mask_air = np.isfinite(obj_low) & np.isfinite(obj_high) & (obj_low == 0) & (obj_high == 0)

    u = (1.0 - alpha) * data[uidx, z_low] + alpha * data[uidx, z_high]
    v = (1.0 - alpha) * data[vidx, z_low] + alpha * data[vidx, z_high]
    u = np.where(mask_air, u, np.nan)
    v = np.where(mask_air, v, np.nan)
    return u, v


def read_vtk_u_grid(vtk_path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = vtk_path.read_text(encoding="utf-8", errors="replace").splitlines()

    n_points = None
    i_points = None
    for i, line in enumerate(lines):
        if line.startswith("POINTS "):
            parts = line.split()
            n_points = int(parts[1])
            i_points = i + 1
            break
    if n_points is None:
        raise ValueError("POINTS not found")

    nums: list[float] = []
    j = i_points
    while len(nums) < n_points * 3 and j < len(lines):
        nums.extend(float(v) for v in lines[j].split())
        j += 1
    pts = np.array(nums[: n_points * 3], dtype=float).reshape((-1, 3))
    x = pts[:, 0]
    y = pts[:, 1]

    field_start = None
    for i, line in enumerate(lines):
        if line.startswith("U "):
            field_start = i + 1
            break
    if field_start is None:
        raise ValueError("U field not found")

    vals: list[float] = []
    j = field_start
    while len(vals) < n_points * 3 and j < len(lines):
        vals.extend(float(v) for v in lines[j].split())
        j += 1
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


def main() -> None:
    base = Path("/home/leezai/lcs/openfoam/microClimate_vox")
    case_dir = base / "case_voxel_aoti8_noVeg"
    out_dir = base / "analysis" / "wind_compare_28800"
    out_dir.mkdir(parents=True, exist_ok=True)

    edx = base / "AOTI8-1.0_output/atmosphere/AOTI8-1.0_AT_2024-11-09_07.59.59.EDX"
    edt = base / "AOTI8-1.0_output/atmosphere/AOTI8-1.0_AT_2024-11-09_07.59.59.EDT"
    u_dir = case_dir / "postProcessing" / "reportSlices" / "28800"

    pairs = [
        ("z11p68", 11.68),
        ("z93p515", 93.515),
        ("z143p462", 143.462),
    ]

    for tag, z in pairs:
        vtk_u = u_dir / f"U_{tag}.vtk"
        if not vtk_u.exists():
            continue

        envi_u, envi_v = read_envi_uv(edx, edt, z)
        foam_u, foam_v = read_vtk_u_grid(vtk_u)

        ny = min(envi_u.shape[0], foam_u.shape[0])
        nx = min(envi_u.shape[1], foam_u.shape[1])
        envi_u = envi_u[:ny, :nx]
        envi_v = envi_v[:ny, :nx]
        foam_u = foam_u[:ny, :nx]
        foam_v = foam_v[:ny, :nx]

        Y, X = np.mgrid[0:ny, 0:nx]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
        
        # ENVI-met streamline plot
        envi_speed = np.sqrt(envi_u**2 + envi_v**2)
        ax = axes[0]
        ax.set_title(f"AOTI Wind Streamline z={z}m")
        strm_envi = ax.streamplot(
            X, Y, envi_u, envi_v, density=2, color=envi_speed,
            cmap='viridis', linewidth=1, arrowstyle='->', arrowsize=1.5
        )
        ax.set_xlim(0, nx-1)
        ax.set_ylim(0, ny-1)
        ax.invert_yaxis()
        fig.colorbar(strm_envi.lines, ax=ax, fraction=0.046, pad=0.04, label='Wind Speed (m/s)')
        
        # OpenFOAM streamline plot
        foam_speed = np.sqrt(foam_u**2 + foam_v**2)
        ax = axes[1]
        ax.set_title(f"OpenFOAM Wind Streamline z={z}m")
        strm_foam = ax.streamplot(
            X, Y, foam_u, foam_v, density=2, color=foam_speed,
            cmap='viridis', linewidth=1, arrowstyle='->', arrowsize=1.5
        )
        ax.set_xlim(0, nx-1)
        ax.set_ylim(0, ny-1)
        ax.invert_yaxis()
        fig.colorbar(strm_foam.lines, ax=ax, fraction=0.046, pad=0.04, label='Wind Speed (m/s)')
        
        streamline_png = out_dir / f"wind_streamline_compare_{tag}.png"
        fig.savefig(streamline_png, dpi=180)
        plt.close(fig)
        
        print(f"[OK] {tag}  streamline={streamline_png}")


if __name__ == "__main__":
    main()
