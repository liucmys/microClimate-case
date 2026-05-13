#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None, extra_env: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}"
        )
    return proc.stdout


def parse_face_count(surface_check_output: str) -> int | None:
    patterns = [
        r"Number of triangles:\s*(\d+)",
        r"Number of faces:\s*(\d+)",
        r"faces:\s*(\d+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, surface_check_output, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def build_meshlab_filter_xml(ratio: float) -> str:
    # Keep boundaries/normals to reduce risk for CFD meshing.
    # Note: some meshlab versions abort if extra/unknown params are provided.
    return f"""<!DOCTYPE FilterScript>
<FilterScript>
 <filter name="Simplification: Quadric Edge Collapse Decimation">
  <Param type="RichInt" name="TargetFaceNum" value="0"/>
  <Param type="RichFloat" name="TargetPerc" value="{ratio:.6f}"/>
  <Param type="RichFloat" name="QualityThr" value="0.300000"/>
  <Param type="RichBool" name="PreserveBoundary" value="true"/>
  <Param type="RichFloat" name="BoundaryWeight" value="1.000000"/>
  <Param type="RichBool" name="PreserveNormal" value="true"/>
  <Param type="RichBool" name="OptimalPlacement" value="true"/>
  <Param type="RichBool" name="PlanarQuadric" value="true"/>
  <Param type="RichBool" name="QualityWeight" value="false"/>
  <Param type="RichBool" name="AutoClean" value="true"/>
  <Param type="RichBool" name="SelectedOnly" value="false"/>
 </filter>
</FilterScript>
"""


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required tool not found in PATH: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Simplify STL with meshlabserver and validate with surfaceCheck."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input STL path")
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.30,
        help="Target face ratio kept by decimation (0<ratio<=1), default: 0.30",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output STL path (default: <input_stem>_simplified.stl)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Summary report path (default: same directory as output)",
    )
    args = parser.parse_args()

    if not (0.0 < args.ratio <= 1.0):
        raise ValueError("--ratio must be in range (0, 1].")

    require_tool("meshlabserver")
    require_tool("surfaceCheck")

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
    meshlab_log = output_path.with_name(f"{output_path.stem}_meshlab.log")

    precheck = run_cmd(["surfaceCheck", str(input_path)])
    precheck_log.write_text(precheck, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmpdir:
        filter_path = Path(tmpdir) / "decimate.mlx"
        filter_path.write_text(build_meshlab_filter_xml(args.ratio), encoding="utf-8")
        meshlab_env = {}
        # In headless terminals, try offscreen mode.
        if not os.environ.get("DISPLAY"):
            meshlab_env["QT_QPA_PLATFORM"] = "offscreen"
        meshlab_out = run_cmd(
            [
                "meshlabserver",
                "-i",
                str(input_path),
                "-o",
                str(output_path),
                "-s",
                str(filter_path),
            ],
            extra_env=meshlab_env or None,
        )
    meshlab_log.write_text(meshlab_out, encoding="utf-8")

    postcheck = run_cmd(["surfaceCheck", str(output_path)])
    postcheck_log.write_text(postcheck, encoding="utf-8")

    pre_faces = parse_face_count(precheck)
    post_faces = parse_face_count(postcheck)

    lines = [
        "STL Simplification Report",
        "",
        f"Input:  {input_path}",
        f"Output: {output_path}",
        f"Ratio:  {args.ratio:.4f}",
        "",
        f"surfaceCheck(before): {precheck_log}",
        f"meshlabserver log:    {meshlab_log}",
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
        lines += [
            "Face count parse: unavailable (see surfaceCheck logs).",
        ]

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
