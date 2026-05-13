#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import trimesh


def run_surface_check(path: Path) -> str:
    proc = subprocess.run(
        ["surfaceCheck", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"surfaceCheck failed for {path}\n{proc.stdout}")
    return proc.stdout


def parse_face_count(surface_check_output: str) -> int | None:
    for pattern in (r"Number of triangles:\s*(\d+)", r"Number of faces:\s*(\d+)"):
        m = re.search(pattern, surface_check_output, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless STL simplification with trimesh.")
    parser.add_argument("--input", required=True, type=Path, help="Input STL path")
    parser.add_argument("--ratio", type=float, default=0.30, help="Kept face ratio (0,1]")
    parser.add_argument("--output", type=Path, default=None, help="Output STL path")
    parser.add_argument("--report", type=Path, default=None, help="Summary report path")
    args = parser.parse_args()

    if not (0.0 < args.ratio <= 1.0):
        raise ValueError("--ratio must be in range (0,1].")

    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input STL not found: {input_path}")

    output_path = (
        args.output.resolve()
        if args.output
        else input_path.with_name(f"{input_path.stem}_simplified.stl")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report_path = (
        args.report.resolve()
        if args.report
        else output_path.with_name(f"{output_path.stem}_simplify_report.txt")
    )
    precheck_log = output_path.with_name(f"{output_path.stem}_surfaceCheck_before.log")
    postcheck_log = output_path.with_name(f"{output_path.stem}_surfaceCheck_after.log")

    precheck = run_surface_check(input_path)
    precheck_log.write_text(precheck, encoding="utf-8")

    mesh = trimesh.load_mesh(str(input_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError("Input mesh is not a single Trimesh.")
    target_faces = max(4, int(len(mesh.faces) * args.ratio))
    simplified = mesh.simplify_quadric_decimation(target_faces)
    simplified.export(str(output_path))

    postcheck = run_surface_check(output_path)
    postcheck_log.write_text(postcheck, encoding="utf-8")

    pre_faces = parse_face_count(precheck)
    post_faces = parse_face_count(postcheck)

    lines = [
        "STL Simplification Report (trimesh)",
        "",
        f"Input:  {input_path}",
        f"Output: {output_path}",
        f"Ratio:  {args.ratio:.4f}",
        f"Target face count: {target_faces}",
        "",
        f"surfaceCheck(before): {precheck_log}",
        f"surfaceCheck(after):  {postcheck_log}",
        "",
    ]
    if pre_faces is not None and post_faces is not None and pre_faces > 0:
        reduction = 100.0 * (1.0 - (post_faces / pre_faces))
        lines += [
            f"Faces before: {pre_faces}",
            f"Faces after:  {post_faces}",
            f"Reduction:    {reduction:.2f}%",
        ]
    else:
        lines += ["Face count parse: unavailable (see surfaceCheck logs)."]

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
