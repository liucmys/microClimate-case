#!/usr/bin/env python3
"""Compare OpenFOAM LAD horizontal maps with ENVI-met AT vegetation LAD layers."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_export_lib import read_edt, read_edx_metadata
from scripts.aoti_solid_zoning import compute_cell_centers, compute_cell_z_extents
from scripts.case_input_utils import load_canopy_model, parse_blockmesh_bounds
from scripts.compare_openfoam_envimet_10m import read_envi_slice


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--canopy-model", type=Path, default=None)
    ap.add_argument(
        "--envi-edx",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5_AT_ (initialisation)2024-11-09_07.00.00.EDX"
        ),
    )
    ap.add_argument(
        "--envi-edt",
        type=Path,
        default=Path(
            "/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/atmosphere/"
            "AOTI8-5.5_AT_ (initialisation)2024-11-09_07.00.00.EDT"
        ),
    )
    ap.add_argument("--lad-field", type=Path, default=None, help="OpenFOAM LAD field (default 0/air/LAD)")
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--dy", type=float, default=4.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--z-projection",
        choices=("center", "extent"),
        default="center",
        help="center: cell centroid in [z0,z1) (matches STL tree LAD assignment); "
        "extent: z_min/z_max intersects band (can smear coarse 0-4 m columns)",
    )
    ap.add_argument(
        "--include-reference-bands",
        action="store_true",
        help="Also plot canopy_model.json 1 m reference bands (not ENVI layer-aligned)",
    )
    ap.add_argument("--no-plots", action="store_true")
    return ap.parse_args()


def read_openfoam_lad(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        flags=re.S,
    )
    if not match:
        raise ValueError(f"Cannot parse nonuniform LAD from {path}")
    return np.array([float(v) for v in match.group(2).split()], dtype=float)


def envi_vertical_grid(spacing_z: list[float]) -> tuple[np.ndarray, np.ndarray]:
    layers = np.array(spacing_z, dtype=float)
    edges = np.concatenate([[0.0], np.cumsum(layers)])
    centers = edges[:-1] + 0.5 * layers
    return edges, centers


def envi_k_for_z_band(z0: float, z1: float, edges: np.ndarray) -> tuple[int, float]:
    """Pick ENVI layer k with maximum vertical overlap to [z0, z1)."""
    best_k = 0
    best_overlap = 0.0
    for k in range(len(edges) - 1):
        overlap = max(0.0, min(z1, float(edges[k + 1])) - max(z0, float(edges[k])))
        if overlap > best_overlap:
            best_overlap = overlap
            best_k = k
    return best_k, best_overlap


def build_compare_layers(
    envi_edges: np.ndarray,
    model: dict,
    *,
    include_reference_bands: bool,
) -> list[dict[str, Any]]:
    """Fair ENVI layers first, optional canopy_model 1 m reference bands."""
    layers: list[dict[str, Any]] = [
        {
            "tag": "envi_grass_k0",
            "z0_m": float(envi_edges[0]),
            "z1_m": float(envi_edges[1]),
            "envi_k": 0,
            "kind": "fair",
            "note": "ENVI grass layer (full 0-4 m)",
        },
        {
            "tag": "envi_tree_k1",
            "z0_m": float(envi_edges[1]),
            "z1_m": float(envi_edges[2]),
            "envi_k": 1,
            "kind": "fair",
            "note": "ENVI tree layer (full 4-8.8 m)",
        },
    ]
    if not include_reference_bands:
        return layers

    grass = model.get("grassDefaults", {})
    if grass:
        layers.append(
            {
                "tag": "ref_grass",
                "z0_m": float(grass["z0_m"]),
                "z1_m": float(grass["z1_m"]),
                "envi_k": None,
                "kind": "reference",
                "note": "canopy_model grassDefaults (thin band)",
            }
        )
    for band in model.get("aggregateTreeLadReferenceLayers") or []:
        z0 = float(band["z0_m"])
        z1 = float(band["z1_m"])
        layers.append(
            {
                "tag": f"ref_{z0:g}_{z1:g}",
                "z0_m": z0,
                "z1_m": z1,
                "envi_k": None,
                "kind": "reference",
                "note": "canopy_model tree reference band (1 m)",
            }
        )
    return layers


def project_lad_layer(
    x: np.ndarray,
    y: np.ndarray,
    lad: np.ndarray,
    z0: float,
    z1: float,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    *,
    z: np.ndarray | None = None,
    z_min: np.ndarray | None = None,
    z_max: np.ndarray | None = None,
) -> np.ndarray:
    if z_min is not None and z_max is not None:
        mask = (z_max > z0) & (z_min < z1)
    elif z is not None:
        mask = (z >= z0) & (z < z1)
    else:
        raise ValueError("project_lad_layer needs z or (z_min, z_max)")
    grid = np.full((ny, nx), np.nan, dtype=float)
    if not np.any(mask):
        return grid
    ix = np.clip(np.floor((x[mask] - x_min) / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((y[mask] - y_min) / dy).astype(int), 0, ny - 1)
    sums = np.zeros((ny, nx), dtype=float)
    counts = np.zeros((ny, nx), dtype=int)
    np.add.at(sums, (iy, ix), lad[mask])
    np.add.at(counts, (iy, ix), 1)
    valid = counts > 0
    grid[valid] = sums[valid] / counts[valid]
    return grid


def read_envi_lad_k(edx: Path, edt: Path, k: int, envi_edges: np.ndarray) -> np.ndarray:
    meta = read_edx_metadata(edx)
    var_names = meta["var_names"]
    lad_idx = next(
        (i for i, name in enumerate(var_names) if "lad" in name.lower() and "vegetation" in name.lower()),
        -1,
    )
    if lad_idx < 0:
        raise ValueError("Cannot find vegetation LAD variable in ENVI AT EDX")
    data = read_edt(meta, edt)
    lad = np.array(data[lad_idx, k, :, :], dtype=float)
    z_center = 0.5 * (float(envi_edges[k]) + float(envi_edges[k + 1]))
    slice_pack = read_envi_slice(edx, edt, z_center, apply_rotation=False)
    objects = slice_pack["Objects"]
    return np.where(np.isfinite(objects), lad, np.nan)


def align_grids(of_grid: np.ndarray, envi_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ny = min(of_grid.shape[0], envi_grid.shape[0])
    nx = min(of_grid.shape[1], envi_grid.shape[1])
    return of_grid[:ny, :nx], envi_grid[:ny, :nx]


def layer_metrics(of_grid: np.ndarray, envi_grid: np.ndarray, *, veg_threshold: float = 0.01) -> dict[str, float | int]:
    a, b = align_grids(of_grid, envi_grid)
    both = np.isfinite(a) & np.isfinite(b)
    only_of = both & (a > veg_threshold) & ~(b > veg_threshold)
    only_envi = both & (b > veg_threshold) & ~(a > veg_threshold)
    common_veg = both & (a > veg_threshold) & (b > veg_threshold)

    mae_all = float(np.nanmean(np.abs(a[both] - b[both]))) if both.any() else float("nan")
    mae_veg = (
        float(np.nanmean(np.abs(a[common_veg] - b[common_veg]))) if common_veg.any() else float("nan")
    )

    return {
        "mae": mae_all,
        "mae_common_veg": mae_veg,
        "n_overlap": int(both.sum()),
        "n_only_of": int(only_of.sum()),
        "n_only_envi": int(only_envi.sum()),
        "n_common_veg": int(common_veg.sum()),
        "frac_of_nonzero": float(np.mean(a[both] > veg_threshold)) if both.any() else 0.0,
        "frac_envi_nonzero": float(np.mean(b[both] > veg_threshold)) if both.any() else 0.0,
    }


def save_layer_plot(
    of_grid: np.ndarray,
    envi_grid: np.ndarray,
    out_png: Path,
    title: str,
    mae: float,
    mae_veg: float,
) -> None:
    import matplotlib.pyplot as plt

    of_grid, envi_grid = align_grids(of_grid, envi_grid)
    diff = np.full_like(of_grid, np.nan, dtype=float)
    m = np.isfinite(of_grid) & np.isfinite(envi_grid)
    diff[m] = of_grid[m] - envi_grid[m]

    vmax = max(
        float(np.nanmax(of_grid)) if np.any(np.isfinite(of_grid)) else 1.0,
        float(np.nanmax(envi_grid)) if np.any(np.isfinite(envi_grid)) else 1.0,
        0.1,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("#ffffff")
    for ax, data, label in zip(axes, (of_grid, envi_grid, diff), ("OpenFOAM LAD", "ENVI LAD", "OF - ENVI")):
        im = ax.imshow(
            data,
            origin="lower",
            cmap=cmap if label != "OF - ENVI" else "coolwarm",
            vmin=0 if label != "OF - ENVI" else None,
            vmax=vmax if label != "OF - ENVI" else None,
        )
        ax.set_title(label)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{title} | MAE={mae:.4f} | MAE_veg={mae_veg:.4f}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    canopy_model_path = args.canopy_model or (case_dir / "constant" / "case_inputs" / "canopy_model.json")
    model = load_canopy_model(canopy_model_path)

    lad_path = args.lad_field or (case_dir / "0" / "air" / "LAD")
    lad = read_openfoam_lad(lad_path)
    air_mesh = case_dir / "constant" / "air" / "polyMesh"
    centers = np.asarray(compute_cell_centers(air_mesh), dtype=float)
    z_min, z_max = compute_cell_z_extents(air_mesh)
    if lad.size != centers.shape[0]:
        raise ValueError(f"LAD size {lad.size} != mesh cells {centers.shape[0]}")

    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    nx = int(round((bounds["xMax"] - bounds["xMin"]) / args.dx))
    ny = int(round((bounds["yMax"] - bounds["yMin"]) / args.dy))

    envi_meta = read_edx_metadata(args.envi_edx)
    envi_edges, _ = envi_vertical_grid(envi_meta["spacing_z"])
    compare_layers = build_compare_layers(
        envi_edges,
        model,
        include_reference_bands=args.include_reference_bands,
    )

    out_dir = args.out_dir or (case_dir / "analysis_lad_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    use_center = args.z_projection == "center"
    z_coord = centers[:, 2] if use_center else None
    z_min_arg = None if use_center else z_min
    z_max_arg = None if use_center else z_max

    metrics: list[dict[str, object]] = []
    lines = [
        "# LAD horizontal comparison (OpenFOAM vs ENVI AT)",
        "",
        f"- OF vertical projection: **`{args.z_projection}`** "
        f"({'cell centroid in band' if use_center else 'z_min/z_max intersects band'})",
        "- **Fair rows**: OF band thickness = ENVI `spacing_z` layer (k=0 grass, k=1 trees).",
        "- **Reference rows** (if enabled): 1 m bands from `canopy_model.json`; ENVI k chosen by overlap.",
        "",
        "| Kind | Layer | OF z (m) | ENVI k | ENVI z (m) | MAE | MAE_veg | Figure |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]

    for layer in compare_layers:
        z0 = float(layer["z0_m"])
        z1 = float(layer["z1_m"])
        tag = str(layer["tag"])
        kind = str(layer["kind"])

        if layer.get("envi_k") is not None:
            envi_k = int(layer["envi_k"])
            overlap_m = max(0.0, min(z1, float(envi_edges[envi_k + 1])) - max(z0, float(envi_edges[envi_k])))
        else:
            envi_k, overlap_m = envi_k_for_z_band(z0, z1, envi_edges)

        envi_z_lo = float(envi_edges[envi_k])
        envi_z_hi = float(envi_edges[envi_k + 1])
        envi_z_label = f"{envi_z_lo:g}-{envi_z_hi:g}"

        of_grid = project_lad_layer(
            centers[:, 0],
            centers[:, 1],
            lad,
            z0,
            z1,
            bounds["xMin"],
            bounds["yMin"],
            args.dx,
            args.dy,
            nx,
            ny,
            z=z_coord,
            z_min=z_min_arg,
            z_max=z_max_arg,
        )
        envi_grid = read_envi_lad_k(args.envi_edx, args.envi_edt, envi_k, envi_edges)
        stats = layer_metrics(of_grid, envi_grid)
        png = out_dir / f"lad_compare_{tag}_z{z0:g}_{z1:g}.png"
        envi_note = f"ENVI k={envi_k} ({envi_z_label} m)"
        title = f"OF [{z0:g},{z1:g}) m ({args.z_projection}) vs {envi_note}"
        if kind == "reference":
            title += " [ref band]"
        if not args.no_plots:
            save_layer_plot(of_grid, envi_grid, png, title, stats["mae"], stats["mae_common_veg"])

        entry: dict[str, object] = {
            "tag": tag,
            "kind": kind,
            "z0_m": z0,
            "z1_m": z1,
            "z_projection": args.z_projection,
            "envi_k": envi_k,
            "envi_z_lo_m": envi_z_lo,
            "envi_z_hi_m": envi_z_hi,
            "envi_overlap_m": overlap_m,
            "figure": str(png),
            **stats,
        }
        if layer.get("note"):
            entry["note"] = layer["note"]
        metrics.append(entry)
        lines.append(
            f"| {kind} | {tag} | {z0:g}-{z1:g} | {envi_k} | {envi_z_label} | "
            f"{stats['mae']:.4f} | {stats['mae_common_veg']:.4f} | `{png.name}` |"
        )

    summary_md = out_dir / "lad_compare_summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "lad_compare_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Summary: {summary_md} ({len(metrics)} layers, z_projection={args.z_projection})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
