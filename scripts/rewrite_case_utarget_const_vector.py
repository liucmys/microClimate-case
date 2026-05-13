#!/usr/bin/env python3
"""Rewrite air region Utarget_* time files with a constant freestream vector (count preserved).

If blending is re-enabled, Utarget must match 0/air U (inletOutlet inletValue).
Default vector matches AOTI Inflow1D 11.68 m: (-0.5713, -0.8208, 0).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_VLINE = re.compile(r"^\s*\([^)]+\)\s*$")


def find_vector_list_start(lines: list[str]) -> tuple[int, int] | None:
    for i in range(len(lines) - 1):
        a, b = lines[i].strip(), lines[i + 1].strip()
        if a.isdigit() and b == "(":
            return i, int(a)
    return None


def rewrite_text(content: str, path: Path, u: float, v: float, w: float) -> str:
    lines = content.splitlines()
    start = find_vector_list_start(lines)
    if start is None:
        raise ValueError(f"{path}: could not find N + '(' vector list start")
    n_idx, n_expect = start
    out: list[str] = list(lines[: n_idx + 2])
    i = n_idx + 2
    n_written = 0
    while i < len(lines):
        s = lines[i]
        st = s.strip()
        if st == ")":
            if n_written != n_expect:
                raise ValueError(
                    f"{path}: expected {n_expect} vectors, got {n_written} before ')'"
                )
            out.append(s)
            i += 1
            out.extend(lines[i:])
            break
        if _VLINE.match(s):
            out.append(f"( {u} {v} {w} )")
            n_written += 1
        else:
            out.append(s)
        i += 1
    else:
        raise ValueError(f"{path}: no closing ')' for vector list")
    return "\n".join(out) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("utarget_dir", type=Path, help="e.g. case_.../constant/air")
    p.add_argument("--ux", type=float, default=-0.5713)
    p.add_argument("--uy", type=float, default=-0.8208)
    p.add_argument("--uz", type=float, default=0.0)
    args = p.parse_args()
    base: Path = args.utarget_dir
    if not base.is_dir():
        print(f"Not a directory: {base}", file=sys.stderr)
        return 1
    nfiles = 0
    for d in sorted(base.glob("Utarget_*")):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("Utarget_*_*")):
            t = f.read_text(encoding="utf-8", errors="replace")
            if "vectorList" not in t:
                continue
            new_t = rewrite_text(t, f, args.ux, args.uy, args.uz)
            f.write_text(new_t, encoding="utf-8")
            nfiles += 1
    print(f"Updated {nfiles} Utarget files under {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
