#!/usr/bin/env python3
"""
Write only two STL files under constant/triSurface:
  - trees.stl          (EDB Plant3D LAD + TreeList, dedupe)
  - buildings_refined.stl  (AOTI.INX zTop extrusion, then Y mirror about domain or bbox center)

Removes any other *.stl / *.json / *.txt / *.obj in that folder (optional --clean).
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _load_vsr():
    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("vsr", root / "voxel_export_split_regions_topoSetDict.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["vsr"] = mod
    spec.loader.exec_module(mod)
    return mod


def mirror_ascii_stl_y(path: Path, *, y_min: float | None = None, y_max: float | None = None) -> None:
    """
    Reflect ASCII STL about the plane y = (ymin + ymax) / 2.

    If y_min/y_max are None, ymin/ymax are taken from vertex Y in the file (geometry bbox).
    If both are set (e.g. domain 0 .. ny*dy from INX), reflection is about the **domain** center.
    """
    txt = path.read_text(encoding="utf-8", errors="replace")
    vert_re = re.compile(
        r"^(\s*vertex\s+)([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*$", re.MULTILINE
    )
    if y_min is not None and y_max is not None:
        ymin, ymax = float(y_min), float(y_max)
    else:
        ys = [float(m.group(3)) for m in vert_re.finditer(txt)]
        if not ys:
            raise ValueError(f"No vertices in {path}")
        ymin, ymax = min(ys), max(ys)

    def repl_vertex(m: re.Match) -> str:
        x, y, z = float(m.group(2)), float(m.group(3)), float(m.group(4))
        y2 = ymin + ymax - y
        return f"{m.group(1)}{x} {y2} {z}"

    txt = vert_re.sub(repl_vertex, txt)
    norm_re = re.compile(
        r"^(facet normal\s+)([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*$", re.MULTILINE
    )

    def repl_norm(m: re.Match) -> str:
        nx, ny, nz = float(m.group(2)), float(m.group(3)), float(m.group(4))
        return f"{m.group(1)}{nx} {-ny} {nz}"

    txt = norm_re.sub(repl_norm, txt)
    path.write_text(txt, encoding="utf-8")


def clip_triangle_plane(
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    z_clip: float,
) -> list[tuple[tuple[float, float, float], ...]]:
    """Clip a triangle against z=z_clip plane. Returns 0, 1, or 2 triangles."""
    above = [v for v in (v0, v1, v2) if v[2] >= z_clip]
    below = [v for v in (v0, v1, v2) if v[2] < z_clip]

    if len(below) == 0:
        return [(v0, v1, v2)]
    if len(above) == 0:
        return []

    def intersect(va: tuple, vb: tuple) -> tuple:
        """va is above z_clip, vb is below."""
        t = (z_clip - vb[2]) / (va[2] - vb[2])
        return (vb[0] + t * (va[0] - vb[0]),
                vb[1] + t * (va[1] - vb[1]),
                z_clip)

    if len(above) == 2:
        a0, a1 = above
        b = below[0]
        i0 = intersect(a0, b)
        i1 = intersect(a1, b)
        return [(a0, a1, i0), (a1, i1, i0)]
    else:
        a = above[0]
        b0, b1 = below
        i0 = intersect(a, b0)
        i1 = intersect(a, b1)
        return [(a, i0, i1)]


def clip_stl_z(path: Path, z_clip: float) -> int:
    """Clip all triangles in an ASCII STL at z=z_clip (remove below). Returns removed count."""
    txt = path.read_text(encoding="utf-8", errors="replace")

    solid_match = re.search(r"^solid\s+(\S+)", txt, re.MULTILINE)
    solid_name = solid_match.group(1) if solid_match else "clipped"

    facet_re = re.compile(
        r"facet normal\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\n"
        r"\s*outer loop\s*\n"
        r"\s*vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\n"
        r"\s*vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\n"
        r"\s*vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\n"
        r"\s*endloop\s*\n"
        r"\s*endfacet",
    )

    out_facets: list[tuple] = []
    n_removed = 0

    for m in facet_re.finditer(txt):
        nx, ny, nz = float(m.group(1)), float(m.group(2)), float(m.group(3))
        v0 = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
        v1 = (float(m.group(7)), float(m.group(8)), float(m.group(9)))
        v2 = (float(m.group(10)), float(m.group(11)), float(m.group(12)))

        clipped = clip_triangle_plane(v0, v1, v2, z_clip)
        if not clipped:
            n_removed += 1
            continue
        for tri in clipped:
            out_facets.append((nx, ny, nz, tri))

    out_lines = []
    for nx, ny, nz, (t0, t1, t2) in out_facets:
        out_lines.append(f"facet normal {nx:.10e} {ny:.10e} {nz:.10e}")
        out_lines.append("  outer loop")
        out_lines.append(f"    vertex {t0[0]:.10e} {t0[1]:.10e} {t0[2]:.10e}")
        out_lines.append(f"    vertex {t1[0]:.10e} {t1[1]:.10e} {t1[2]:.10e}")
        out_lines.append(f"    vertex {t2[0]:.10e} {t2[1]:.10e} {t2[2]:.10e}")
        out_lines.append("  endloop")
        out_lines.append("endfacet")

    result = f"solid {solid_name}\n" + "\n".join(out_lines) + f"\nendsolid {solid_name}\n"
    path.write_text(result, encoding="utf-8")
    return n_removed


def clean_tri_dir(d: Path, keep: set[str]) -> None:
    for p in d.iterdir():
        if p.name in keep:
            continue
        if p.suffix.lower() in {".stl", ".json", ".txt", ".obj", ".vtk"}:
            try:
                p.unlink()
            except OSError as exc:
                print(f"[WARN] skip delete {p}: {exc}")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--triDir", type=Path, default=root / "case_voxel/constant/triSurface")
    ap.add_argument("--inx", type=Path, default=root / "AOTI8-1.0_output/inputData/AOTI.INX")
    ap.add_argument("--edb", type=Path, default=root / "AOTI8-1.0_output/inputData/projectdatabase.edb")
    ap.add_argument(
        "--treeList",
        type=Path,
        default=root / "AOTI8-1.0_output/vegetation/static/AOTI8-1.0_TreeList.ListX",
    )
    ap.add_argument("--clean", action="store_true", default=True, help="Remove other triSurface junk (default on)")
    ap.add_argument("--no-clean", dest="clean", action="store_false")
    ap.add_argument(
        "--dy",
        type=float,
        default=4.0,
        help="Horizontal Y cell size (m), must match export_buildings_stl_from_inx (default 4).",
    )
    ap.add_argument(
        "--building-y-mirror",
        choices=("none", "domain", "bbox"),
        default="domain",
        help="Y mirror for buildings_refined: about INX domain center y=(ny*dy)/2 (default), or about vertex bbox center.",
    )
    ap.add_argument(
        "--trees-y-mirror",
        choices=("none", "domain", "bbox"),
        default="domain",
        help="Y mirror for trees.stl. Default aligns with buildings (domain center).",
    )
    ap.add_argument("--zOffset", type=float, default=0.0, help="Global base elevation offset in meters.")
    ap.add_argument(
        "--zClip",
        type=float,
        default=4.0,
        help="Clip STL triangles below this z-coordinate (default 4.0 m = ground top).",
    )
    args = ap.parse_args()

    d = args.triDir.resolve()
    d.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    py = sys.executable

    trees_out = d / "trees.stl"
    tmp_b = d / "._tmp_buildings_envi.stl"

    subprocess.run(
        [
            py,
            str(scripts / "export_veg_stl_from_edb.py"),
            "--edb",
            str(args.edb),
            "--treeList",
            str(args.treeList),
            "--inx",
            str(args.inx),
            "--dedupe",
            "--zOffset",
            str(args.zOffset),
            "--outStl",
            str(trees_out),
        ],
        check=True,
        cwd=str(root),
    )

    if args.trees_y_mirror != "none":
        if args.trees_y_mirror == "domain":
            vsr = _load_vsr()
            _nx, ny, _zt = vsr.parse_zTop_matrix(args.inx)
            y0, y1 = 0.0, float(ny) * float(args.dy)
            mirror_ascii_stl_y(trees_out, y_min=y0, y_max=y1)
            trees_mirror_note = f"domain Y in [{y0}, {y1}] m (center y={0.5 * (y0 + y1):.3f})"
        else:
            mirror_ascii_stl_y(trees_out)
            trees_mirror_note = "vertex bbox center"
    else:
        trees_mirror_note = "none"

    n_tree_clipped = clip_stl_z(trees_out, args.zClip)
    if n_tree_clipped:
        print(f"Trees STL: clipped {n_tree_clipped} triangles below z={args.zClip} m")

    subprocess.run(
        [
            py,
            str(scripts / "export_buildings_stl_from_inx.py"),
            "--inx",
            str(args.inx),
            "--zOffset",
            str(args.zOffset),
            "--outStl",
            str(tmp_b),
            "--no-mirrorY",
        ],
        check=True,
        cwd=str(root),
    )

    br = d / "buildings_refined.stl"
    shutil.move(str(tmp_b), str(br))
    if args.building_y_mirror == "domain":
        vsr = _load_vsr()
        _nx, ny, _zt = vsr.parse_zTop_matrix(args.inx)
        y0, y1 = 0.0, float(ny) * float(args.dy)
        mirror_ascii_stl_y(br, y_min=y0, y_max=y1)
        mirror_note = f"domain Y in [{y0}, {y1}] m (center y={0.5 * (y0 + y1):.3f})"
    elif args.building_y_mirror == "bbox":
        mirror_ascii_stl_y(br)
        mirror_note = "vertex bbox center"
    else:
        mirror_note = "none"

    n_bld_clipped = clip_stl_z(br, args.zClip)
    if n_bld_clipped:
        print(f"Buildings STL: clipped {n_bld_clipped} triangles below z={args.zClip} m")

    keep = {"trees.stl", "buildings_refined.stl"}
    if args.clean:
        clean_tri_dir(d, keep)

    print(
        f"OK: {trees_out} (trees Y-mirror: {trees_mirror_note}) and {br} "
        f"(buildings Y-mirrored about {mirror_note}), z-clip at z={args.zClip} m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
