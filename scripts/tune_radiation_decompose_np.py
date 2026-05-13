#!/usr/bin/env python3
"""Patch system/decomposeParDict: numberOfSubdomains + hierarchicalCoeffs.n (product = np)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

PRESETS: dict[int, tuple[int, int, int]] = {
    32: (4, 4, 2),
    16: (4, 4, 1),
    8: (2, 2, 2),
    4: (2, 2, 1),
    2: (2, 1, 1),
}


def patch_hierarchical_n(lines: list[str], ni: int, nj: int, nk: int) -> list[str]:
    in_hier = False
    out: list[str] = []
    for line in lines:
        if re.search(r"^\s*hierarchicalCoeffs\s*$", line):
            in_hier = True
        if in_hier and re.match(r"\s*n\s+\(", line):
            line = re.sub(r"\(\s*\d+\s+\d+\s+\d+\s*\)", f"( {ni} {nj} {nk} )", line, count=1)
        if in_hier and re.match(r"^\s*}\s*$", line):
            in_hier = False
        out.append(line)
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: tune_radiation_decompose_np.py <np> [decomposeParDict]", file=sys.stderr)
        return 2
    np = int(sys.argv[1])
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("system/decomposeParDict")
    if np not in PRESETS:
        print(f"ERROR: unsupported np={np}, use {sorted(PRESETS)}", file=sys.stderr)
        return 1
    ni, nj, nk = PRESETS[np]
    text = path.read_text(encoding="utf-8", errors="replace")
    text2, nsub = re.subn(
        r"(numberOfSubdomains\s+)\d+(\s*;)",
        rf"\g<1>{np}\2",
        text,
        count=1,
    )
    if nsub != 1:
        print("ERROR: numberOfSubdomains patch failed", file=sys.stderr)
        return 1
    bare = [ln.rstrip("\n") for ln in text2.splitlines()]
    patched = patch_hierarchical_n(bare, ni, nj, nk)
    path.write_text("\n".join(patched) + ("\n" if text.endswith("\n") else ""), encoding="utf-8")
    print(f"Patched {path}: np={np}, hierarchical n=({ni} {nj} {nk})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
