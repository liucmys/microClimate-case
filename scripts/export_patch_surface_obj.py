#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import re
from pathlib import Path


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
            return f.read()
    return path.read_text(encoding="ascii", errors="replace")


def parse_points(path: Path) -> list[tuple[float, float, float]]:
    raw = read_text(path)
    m = re.search(r"(\d+)\s*\n\s*\(", raw)
    if not m:
        raise ValueError("Cannot parse points header")
    n = int(m.group(1))
    start = raw.find("(", m.start()) + 1
    depth = 1
    end = start
    for i in range(start, len(raw)):
        if raw[i] == "(":
            depth += 1
        elif raw[i] == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    body = raw[start:end]
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)]
    if len(vals) != n * 3:
        raise ValueError(f"Expected {n*3} point scalars, got {len(vals)}")
    return [(vals[i], vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]


def parse_faces(path: Path) -> list[list[int]]:
    raw = read_text(path)
    m = re.search(r"\n\s*(\d+)\s*\n", raw)
    if not m:
        raise ValueError("Cannot parse faces header")
    n = int(m.group(1))
    open_idx = raw.find("(", m.end())
    depth = 0
    close_idx = -1
    for i in range(open_idx, len(raw)):
        ch = raw[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    body = raw[open_idx + 1 : close_idx]
    faces: list[list[int]] = []
    for fm in re.finditer(r"(\d+)\s*\(([^)]*)\)", body):
        ids = [int(x) for x in re.findall(r"-?\d+", fm.group(2))]
        faces.append(ids)
    if len(faces) != n:
        raise ValueError(f"Expected {n} faces, got {len(faces)}")
    return faces


def parse_boundary_patch(boundary_path: Path, patch_name: str) -> tuple[int, int]:
    raw = read_text(boundary_path)
    m = re.search(
        rf"{re.escape(patch_name)}\s*\{{.*?nFaces\s+(\d+)\s*;.*?startFace\s+(\d+)\s*;",
        raw,
        flags=re.S,
    )
    if not m:
        raise ValueError(f"Cannot find patch {patch_name!r} in boundary")
    return int(m.group(1)), int(m.group(2))


def write_obj(points: list[tuple[float, float, float]], faces: list[list[int]], out_path: Path, object_name: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"o {object_name}\n")
        for x, y, z in points:
            f.write(f"v {x} {y} {z}\n")
        for face in faces:
            obj_ids = " ".join(str(i + 1) for i in face)
            f.write(f"f {obj_ids}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export one OpenFOAM boundary patch to OBJ polygon surface")
    ap.add_argument("--polyMesh", type=Path, required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    poly = args.polyMesh
    points = parse_points(poly / "points.gz")
    faces = parse_faces(poly / "faces.gz")
    n_faces, start_face = parse_boundary_patch(poly / "boundary", args.patch)
    patch_faces = faces[start_face : start_face + n_faces]
    write_obj(points, patch_faces, args.out, args.patch)
    print({"patch": args.patch, "faces": n_faces, "out": str(args.out)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
