#!/usr/bin/env python3
"""
Generate a simple rectangular ground OBJ from blockMeshDict backgroundMesh extents.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _read_scalar(text: str, key: str) -> float:
    m = re.search(rf"\b{re.escape(key)}\s+([-\d.eE+]+)\s*;", text)
    if not m:
        raise ValueError(f"Cannot find '{key}' in blockMeshDict")
    return float(m.group(1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blockMeshDict", type=Path, required=True)
    ap.add_argument("--outObj", type=Path, required=True)
    ap.add_argument("--z", type=float, default=0.0, help="Ground elevation in meters.")
    args = ap.parse_args()

    txt = args.blockMeshDict.read_text(encoding="utf-8", errors="replace")
    x_min = _read_scalar(txt, "xMin")
    x_max = _read_scalar(txt, "xMax")
    y_min = _read_scalar(txt, "yMin")
    y_max = _read_scalar(txt, "yMax")
    z = args.z

    args.outObj.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ground plane generated from blockMeshDict",
        "o ground",
        f"v {x_min} {y_min} {z}",
        f"v {x_max} {y_min} {z}",
        f"v {x_max} {y_max} {z}",
        f"v {x_min} {y_max} {z}",
        "vn 0 0 1",
        "f 1//1 2//1 3//1",
        "f 1//1 3//1 4//1",
        "",
    ]
    args.outObj.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.outObj} from x:[{x_min},{x_max}], y:[{y_min},{y_max}], z={z}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
