#!/usr/bin/env python3
"""Generate blockMeshDict using AOTI spacing_z as 40 exact layers."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate blockMeshDict with AOTI 40-layer vertical grid")
    ap.add_argument("--edx", type=Path, required=True, help="AOTI AT EDX file path")
    ap.add_argument("--out", type=Path, required=True, help="Output blockMeshDict path")
    ap.add_argument("--x-min", type=float, default=0.0)
    ap.add_argument("--x-max", type=float, default=535.0)
    ap.add_argument("--y-min", type=float, default=0.0)
    ap.add_argument("--y-max", type=float, default=1000.0)
    ap.add_argument("--x-cells", type=int, required=True)
    ap.add_argument("--y-cells", type=int, required=True)
    ap.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Keep only the first N AOTI vertical layers",
    )
    return ap.parse_args()


def parse_spacing_z(edx_path: Path) -> list[float]:
    txt = edx_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<spacing_z>\s*([^<]+?)\s*</spacing_z>", txt, re.S)
    if not m:
        raise ValueError("Cannot find <spacing_z> in EDX")
    return [float(v.strip()) for v in m.group(1).split(",") if v.strip()]


def build_blockmesh(args: argparse.Namespace, spacing_z: list[float]) -> str:
    z_levels = [0.0]
    for dz in spacing_z:
        z_levels.append(z_levels[-1] + dz)

    lines: list[str] = []
    lines.extend(
        [
            "FoamFile",
            "{",
            "    version     2.0;",
            "    format      ascii;",
            "    class       dictionary;",
            "    object      blockMeshDict;",
            "}",
            "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //",
            "",
            "backgroundMesh",
            "{",
            f"    xMin    {args.x_min:.6f};",
            f"    xMax    {args.x_max:.6f};",
            f"    yMin    {args.y_min:.6f};",
            f"    yMax    {args.y_max:.6f};",
            "    zMin    0.000000;",
            f"    zMax    {z_levels[-1]:.6f};",
            f"    xCells  {args.x_cells};",
            f"    yCells  {args.y_cells};",
            "}",
            "",
            "convertToMeters 1;",
            "",
            "vertices",
            "(",
        ]
    )

    vid = 0
    for zi, z in enumerate(z_levels):
        lines.append(f"    // z{zi} = {z:.6f}")
        lines.append(f"    ($:backgroundMesh.xMin $:backgroundMesh.yMin {z:.6f}) // {vid}")
        lines.append(f"    ($:backgroundMesh.xMax $:backgroundMesh.yMin {z:.6f}) // {vid+1}")
        lines.append(f"    ($:backgroundMesh.xMax $:backgroundMesh.yMax {z:.6f}) // {vid+2}")
        lines.append(f"    ($:backgroundMesh.xMin $:backgroundMesh.yMax {z:.6f}) // {vid+3}")
        vid += 4
    lines.extend([");", "", "blocks", "("])

    for k in range(len(spacing_z)):
        b = 4 * k
        t = 4 * (k + 1)
        lines.extend(
            [
                f"    // layer {k+1:02d}: dz = {spacing_z[k]:.5f}",
                f"    hex ({b} {b+1} {b+2} {b+3} {t} {t+1} {t+2} {t+3})",
                "    (",
                "        $:backgroundMesh.xCells",
                "        $:backgroundMesh.yCells",
                "        1",
                "    )",
                "    simpleGrading (1 1 1)",
                "",
            ]
        )
    lines.extend(
        [
            ");",
            "",
            "edges",
            "(",
            ");",
            "",
            "boundary",
            "(",
            "    west",
            "    {",
            "        type patch;",
            "        faces",
            "        (",
        ]
    )
    for k in range(len(spacing_z)):
        b = 4 * k
        t = 4 * (k + 1)
        lines.append(f"            ({b} {b+3} {t+3} {t})")
    lines.extend(
        [
            "        );",
            "    }",
            "",
            "    east",
            "    {",
            "        type patch;",
            "        faces",
            "        (",
        ]
    )
    for k in range(len(spacing_z)):
        b = 4 * k
        t = 4 * (k + 1)
        lines.append(f"            ({b+1} {t+1} {t+2} {b+2})")
    lines.extend(
        [
            "        );",
            "    }",
            "",
            "    north",
            "    {",
            "        type patch;",
            "        faces",
            "        (",
        ]
    )
    for k in range(len(spacing_z)):
        b = 4 * k
        t = 4 * (k + 1)
        lines.append(f"            ({b+3} {b+2} {t+2} {t+3})")
    lines.extend(
        [
            "        );",
            "    }",
            "",
            "    south",
            "    {",
            "        type patch;",
            "        faces",
            "        (",
        ]
    )
    for k in range(len(spacing_z)):
        b = 4 * k
        t = 4 * (k + 1)
        lines.append(f"            ({b} {t} {t+1} {b+1})")
    top_base = 4 * len(spacing_z)
    lines.extend(
        [
            "        );",
            "    }",
            "",
            "    ground",
            "    {",
            "        type wall;",
            "        faces",
            "        (",
            "            (0 1 2 3)",
            "        );",
            "    }",
            "",
            "    top",
            "    {",
            "        type patch;",
            "        faces",
            "        (",
            f"            ({top_base} {top_base+3} {top_base+2} {top_base+1})",
            "        );",
            "    }",
            "",
            ");",
            "",
            "mergePatchPairs",
            "(",
            ");",
            "",
            "// ************************************************************************* //",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    spacing_z = parse_spacing_z(args.edx)
    if args.max_layers is not None:
        if args.max_layers <= 0:
            raise ValueError("--max-layers must be > 0")
        spacing_z = spacing_z[: args.max_layers]
    if not spacing_z:
        raise ValueError("No vertical layers available after filtering")
    txt = build_blockmesh(args, spacing_z)
    args.out.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {args.out} with {len(spacing_z)} vertical layers; zMax={sum(spacing_z):.6f} m")


if __name__ == "__main__":
    main()
