#!/usr/bin/env python3
"""Plot horizontal grass/tree occupancy from STL (and optional AOTI reference grids)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_solid_zoning import compute_cell_centers, compute_cell_z_extents
from scripts.case_input_utils import load_canopy_model, parse_blockmesh_bounds
from scripts.generate_layered_lad_field import (
    auto_reference_paths,
    build_grass_stl_cell_mask,
    build_stl_band_mask,
    parse_simple_plants_runs,
    parse_tree_entries,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--dy", type=float, default=4.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--with-aoti-reference", action="store_true", help="Also plot INX grass + TreeList grids")
    return ap.parse_args()


def mask_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    grid = np.zeros((ny, nx), dtype=float)
    if not np.any(mask):
        return grid
    ix = np.clip(np.floor((x[mask] - x_min) / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((y[mask] - y_min) / dy).astype(int), 0, ny - 1)
    np.add.at(grid, (iy, ix), 1.0)
    return np.clip(grid, 0.0, 1.0)


def aoti_grass_grid(
    inx_path: Path,
    grass_code: str,
    grass_z1: float,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    grid = np.zeros((ny, nx), dtype=float)
    grass_y_mirror = 1000.0
    for j_idx, i0, i1 in parse_simple_plants_runs(inx_path, grass_code):
        xmin = i0 * dx
        xmax = (i1 + 1) * dx
        ymin = grass_y_mirror - (j_idx + 1) * dy
        ymax = grass_y_mirror - j_idx * dy
        ix0 = max(0, int(np.floor((xmin - x_min) / dx)))
        ix1 = min(nx - 1, int(np.floor((xmax - x_min) / dx)))
        iy0 = max(0, int(np.floor((ymin - y_min) / dy)))
        iy1 = min(ny - 1, int(np.floor((ymax - y_min) / dy)))
        grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = 1.0
    return grid


def aoti_tree_grid(
    tree_list_path: Path,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    grid = np.zeros((ny, nx), dtype=float)
    x_offset = 0.5 * dx
    y_offset = 0.5 * dy
    for entry in parse_tree_entries(tree_list_path):
        xc = int(entry["i"]) * dx + x_offset
        yc = int(entry["j"]) * dy + y_offset
        ix = int(round((xc - x_min) / dx - 0.5))
        iy = int(round((yc - y_min) / dy - 0.5))
        if 0 <= ix < nx and 0 <= iy < ny:
            grid[iy, ix] = 1.0
    return grid


def save_map(grid: np.ndarray, out_png: Path, title: str, cmap: str = "Greens") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("x index (4 m cells)")
    ax.set_ylabel("y index (4 m cells)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="occupied")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_pair(
    left: np.ndarray,
    right: np.ndarray | None,
    out_png: Path,
    left_title: str,
    right_title: str | None = None,
) -> None:
    import matplotlib.pyplot as plt

    cols = 2 if right is not None else 1
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols, 5), constrained_layout=True)
    if cols == 1:
        axes = [axes]
    for ax, data, title in zip(
        axes,
        (left, right) if right is not None else (left,),
        (left_title, right_title) if right is not None else (left_title,),
    ):
        im = ax.imshow(data, origin="lower", cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.03)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    model = load_canopy_model(case_dir / "constant" / "case_inputs" / "canopy_model.json")
    grass = model.get("grassDefaults", {})
    grass_z1 = float(grass.get("z1_m", 0.5))
    grass_code = str(grass.get("code", "0100XX"))

    tree_stl = case_dir / "constant" / "triSurface" / "trees_simplified.stl"
    grass_stl = case_dir / "constant" / "triSurface" / f"grass_simpleplants_{grass_code}_{str(grass_z1).replace('.', 'p')}m.stl"

    air_mesh = case_dir / "constant" / "air" / "polyMesh"
    centers = np.asarray(compute_cell_centers(air_mesh), dtype=float)
    z_min, z_max = compute_cell_z_extents(air_mesh)
    x, y, z = centers[:, 0], centers[:, 1], centers[:, 2]
    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    nx = int(round((bounds["xMax"] - bounds["xMin"]) / args.dx))
    ny = int(round((bounds["yMax"] - bounds["yMin"]) / args.dy))

    out_dir = args.out_dir or (case_dir / "analysis_stl_layout")
    out_dir.mkdir(parents=True, exist_ok=True)

    grass_mask = (
        build_grass_stl_cell_mask(grass_stl, x, y, z_min, z_max, 0.0, grass_z1, args.dx, args.dy)
        if grass_stl.exists()
        else np.zeros_like(x, dtype=bool)
    )
    grass_grid = mask_to_grid(x, y, grass_mask, bounds["xMin"], bounds["yMin"], args.dx, args.dy, nx, ny)

    # Tree STL: union over crown layers + per-layer
    tree_layers = model.get("aggregateTreeLadReferenceLayers") or []
    tree_bands = [(float(L["z0_m"]), float(L["z1_m"])) for L in tree_layers]
    tree_union_mask = np.zeros_like(x, dtype=bool)
    layer_stats: list[dict[str, float]] = []
    if tree_stl.exists() and tree_bands:
        tree_masks = build_stl_band_mask(tree_stl, x, y, z, tree_bands, args.dx, args.dy)
        for z0, z1 in tree_bands:
            band_mask = tree_masks.get((z0, z1), np.zeros_like(x, dtype=bool))
            tree_union_mask |= band_mask
            band_grid = mask_to_grid(x, y, band_mask, bounds["xMin"], bounds["yMin"], args.dx, args.dy, nx, ny)
            save_map(band_grid, out_dir / f"tree_stl_z{z0:g}_{z1:g}.png", f"Tree STL occupancy z={z0:g}-{z1:g} m")
            layer_stats.append({"z0_m": z0, "z1_m": z1, "cells": int(np.count_nonzero(band_mask))})

    tree_grid = mask_to_grid(x, y, tree_union_mask, bounds["xMin"], bounds["yMin"], args.dx, args.dy, nx, ny)

    save_map(grass_grid, out_dir / "grass_stl_z0_0p5m.png", f"Grass STL occupancy z=0-{grass_z1:g} m", cmap="YlGn")
    save_map(tree_grid, out_dir / "tree_stl_union_2_8m.png", "Tree STL occupancy union z=2-8 m", cmap="Greens")

    summary = {
        "grassStl": str(grass_stl),
        "treeStl": str(tree_stl),
        "grassStlCells": int(np.count_nonzero(grass_mask)),
        "treeUnionCells": int(np.count_nonzero(tree_union_mask)),
        "treeLayers": layer_stats,
        "gridNxNy": [nx, ny],
    }

    if args.with_aoti_reference:
        ref = auto_reference_paths(case_dir)
        inx = ref.get("inx")
        tree_list = ref.get("tree_list")
        aoti_grass = np.zeros((ny, nx))
        aoti_trees = np.zeros((ny, nx))
        if inx and inx.exists():
            aoti_grass = aoti_grass_grid(inx, grass_code, grass_z1, bounds["xMin"], bounds["yMin"], args.dx, args.dy, nx, ny)
            save_pair(
                grass_grid,
                aoti_grass,
                out_dir / "grass_stl_vs_aoti_inx.png",
                f"Grass STL z<={grass_z1}m",
                "AOTI INX grass (Y mirror)",
            )
            summary["aotiGrassCells"] = int(np.count_nonzero(aoti_grass))
        if tree_list and tree_list.exists():
            aoti_trees = aoti_tree_grid(tree_list, bounds["xMin"], bounds["yMin"], args.dx, args.dy, nx, ny)
            save_pair(
                tree_grid,
                aoti_trees,
                out_dir / "tree_stl_vs_aoti_treelist.png",
                "Tree STL union 2-8 m",
                "AOTI TreeList grid centers",
            )
            summary["aotiTreeCells"] = int(np.count_nonzero(aoti_trees))

    (out_dir / "stl_layout_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# STL vegetation horizontal layout",
        "",
        f"- Grass STL cells (z 0-{grass_z1} m): **{summary['grassStlCells']}**",
        f"- Tree STL union cells (2-8 m): **{summary['treeUnionCells']}**",
        "",
        "## Figures",
        f"- `{out_dir / 'grass_stl_z0_0p5m.png'}`",
        f"- `{out_dir / 'tree_stl_union_2_8m.png'}`",
    ]
    for layer in layer_stats:
        lines.append(f"- `tree_stl_z{layer['z0_m']:g}_{layer['z1_m']:g}.png` ({int(layer['cells'])} cells)")
    if args.with_aoti_reference:
        lines.extend(
            [
                f"- `{out_dir / 'grass_stl_vs_aoti_inx.png'}`",
                f"- `{out_dir / 'tree_stl_vs_aoti_treelist.png'}`",
            ]
        )
    (out_dir / "stl_layout_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote layout maps to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
