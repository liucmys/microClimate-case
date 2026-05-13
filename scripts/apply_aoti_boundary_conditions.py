#!/usr/bin/env python3
"""Apply AOTI forcing and Utarget-driven wind BCs to an OpenFOAM case."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Tuple


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sync AOTI forcing and wind BCs into 0/air")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory")
    ap.add_argument("--simx", type=Path, required=True, help="AOTI SIMX path")
    ap.add_argument("--fox", type=Path, required=True, help="AOTI FOX path")
    ap.add_argument(
        "--template-case",
        type=Path,
        default=None,
        help="Template case containing 0/ and 0/air.bckp when missing",
    )
    ap.add_argument(
        "--wind-dir-convention",
        choices=("math_to_x_ccw", "met_from_north_cw"),
        default="met_from_north_cw",
        help=(
            "How to interpret SIMX windDir. "
            "math_to_x_ccw: 0deg along +x, CCW positive; "
            "met_from_north_cw: meteorological 'from' direction (0deg=north, clockwise)."
        ),
    )
    ap.add_argument(
        "--reverse-flow",
        action="store_true",
        help="Reverse computed wind vector direction (u,v,w -> -u,-v,-w).",
    )
    ap.add_argument(
        "--side-bc-mode",
        choices=("fixedAll", "relaxedOutlet"),
        default="relaxedOutlet",
        help=(
            "Side boundary mode for U. "
            "fixedAll: west/east/north/south all fixedValue; "
            "relaxedOutlet: west fixedValue, east/north/south inletOutlet."
        ),
    )
    ap.add_argument(
        "--side-vector-source",
        choices=("internal", "utarget"),
        default="internal",
        help=(
            "Vector source for side boundary values. "
            "internal: use SIMX-derived internal vector; "
            "utarget: use mean vector from Utarget_* files."
        ),
    )
    return ap.parse_args()


def _run(cmd: str) -> None:
    import subprocess

    subprocess.run(cmd, shell=True, check=True)


def _ensure_initial_fields(case_dir: Path, template_case: Path | None) -> None:
    zero_dir = case_dir / "0"
    if (zero_dir / "air" / "U").exists():
        return
    nested_zero = zero_dir / "0"
    if (nested_zero / "air" / "U").exists():
        _run(f'cp -r "{nested_zero}/"* "{zero_dir}/"')
        _run(f'rm -rf "{nested_zero}"')
        return
    if template_case is None:
        raise FileNotFoundError("Missing 0/air/U and no --template-case provided")
    src0 = template_case / "0"
    if not src0.exists():
        raise FileNotFoundError(f"Template 0 directory missing: {src0}")
    zero_dir.mkdir(parents=True, exist_ok=True)
    _run(f'cp -r "{src0}/"* "{zero_dir}/"')


def _read_utarget_mean(path: Path) -> Tuple[float, float, float]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    vecs = re.findall(
        r"\(\s*([-+0-9Ee.]+)\s+([-+0-9Ee.]+)\s+([-+0-9Ee.]+)\s*\)",
        txt,
    )
    if not vecs:
        raise ValueError(f"No vectors found in {path}")
    vals = [(float(a), float(b), float(c)) for a, b, c in vecs]
    n = float(len(vals))
    sx = sum(v[0] for v in vals) / n
    sy = sum(v[1] for v in vals) / n
    sz = sum(v[2] for v in vals) / n
    return sx, sy, sz


def _format_vec(v: Tuple[float, float, float]) -> str:
    return f"({v[0]:.6f} {v[1]:.6f} {v[2]:.6f})"


def _simx_wind(simx_path: Path) -> Tuple[float, float]:
    txt = simx_path.read_text(encoding="utf-8", errors="replace")
    ms = re.search(r"<windSpeed>\s*([-+0-9Ee.]+)\s*</windSpeed>", txt)
    md = re.search(r"<windDir>\s*([-+0-9Ee.]+)\s*</windDir>", txt)
    if not ms or not md:
        raise ValueError(f"Cannot parse windSpeed/windDir from {simx_path}")
    return float(ms.group(1)), float(md.group(1))


def _simx_wind_vector(
    wind_speed: float,
    wind_dir_deg: float,
    convention: str = "met_from_north_cw",
    reverse_flow: bool = False,
) -> Tuple[float, float, float]:
    """
    Convert SIMX windSpeed/windDir to OpenFOAM (Ux, Uy, Uz).

    - math_to_x_ccw:
        dir is mathematical heading from +x, CCW positive.
        flow points to heading.
    - met_from_north_cw:
        dir is meteorological "from" direction, clockwise from north.
        Convert to "to" vector in (x=east, y=north):
          ux = -speed * sin(dir_from)
          uy = -speed * cos(dir_from)
    """
    if convention == "math_to_x_ccw":
        rad = math.radians(wind_dir_deg)
        vec = (wind_speed * math.cos(rad), wind_speed * math.sin(rad), 0.0)
    elif convention == "met_from_north_cw":
        rad = math.radians(wind_dir_deg)
        vec = (-wind_speed * math.sin(rad), -wind_speed * math.cos(rad), 0.0)
    else:
        raise ValueError(f"Unsupported wind direction convention: {convention}")

    if reverse_flow:
        return (-vec[0], -vec[1], -vec[2])
    return vec


def _replace_patch_block(text: str, patch: str, block: str) -> str:
    pattern = rf"(^\s*{re.escape(patch)}\s*\n\s*\{{\n)(.*?)(^\s*\}})"
    repl = rf"\1{block}\3"
    new_txt, n = re.subn(pattern, repl, text, flags=re.M | re.S)
    if n == 0:
        raise ValueError(f"Patch '{patch}' not found in U file")
    return new_txt


def _update_u_file(
    u_path: Path,
    vectors: Dict[str, Tuple[float, float, float]],
    internal_vec: Tuple[float, float, float],
    side_bc_mode: str = "relaxedOutlet",
    side_vector_source: str = "internal",
) -> None:
    txt = u_path.read_text(encoding="utf-8", errors="replace")
    txt = re.sub(
        r"(^\s*internalField\s+uniform\s+)\([^)]*\)(\s*;)",
        rf"\1{_format_vec(internal_vec)}\2",
        txt,
        flags=re.M,
    )
    for patch in ("west", "east", "north", "south"):
        vec = internal_vec if side_vector_source == "internal" else vectors[patch]
        val = _format_vec(vec)
        if side_bc_mode == "fixedAll":
            block = (
                "        type            fixedValue;\n"
                f"        value           uniform {val};\n"
            )
        elif side_bc_mode == "relaxedOutlet":
            if patch == "west":
                block = (
                    "        type            fixedValue;\n"
                    f"        value           uniform {val};\n"
                )
            else:
                block = (
                    "        type            inletOutlet;\n"
                    f"        inletValue      uniform {val};\n"
                    f"        value           uniform {val};\n"
                )
        else:
            raise ValueError(f"Unsupported side_bc_mode: {side_bc_mode}")
        txt = _replace_patch_block(txt, patch, block)
    u_path.write_text(txt, encoding="utf-8")


def _sync_start_time(case_dir: Path, start_time: str = "25200") -> None:
    for region in ("air", "buildings", "ground", "vegetation"):
        src = case_dir / "0" / region
        dst = case_dir / start_time / region
        dst.mkdir(parents=True, exist_ok=True)
        if src.exists():
            _run(f'cp -f "{src}"/* "{dst}/" 2>/dev/null || true')


def main() -> None:
    args = parse_args()
    case_dir = args.case.resolve()
    _ensure_initial_fields(case_dir, args.template_case.resolve() if args.template_case else None)

    gen_script = Path(__file__).resolve().parent / "generate_aoti_forcing_tables.py"
    _run(
        f'python3 "{gen_script}" --case "{case_dir}" --simx "{args.simx.resolve()}" --fox "{args.fox.resolve()}"'
    )

    c_air = case_dir / "constant" / "air"
    vectors = {
        "west": _read_utarget_mean(c_air / "Utarget_west" / "Utarget_west_0"),
        "east": _read_utarget_mean(c_air / "Utarget_east" / "Utarget_east_0"),
        "north": _read_utarget_mean(c_air / "Utarget_north" / "Utarget_north_0"),
        "south": _read_utarget_mean(c_air / "Utarget_south" / "Utarget_south_0"),
    }
    wind_speed, wind_dir = _simx_wind(args.simx.resolve())
    internal_vec = _simx_wind_vector(
        wind_speed,
        wind_dir,
        convention=args.wind_dir_convention,
        reverse_flow=args.reverse_flow,
    )
    _update_u_file(
        case_dir / "0" / "air" / "U",
        vectors,
        internal_vec,
        side_bc_mode=args.side_bc_mode,
        side_vector_source=args.side_vector_source,
    )
    _sync_start_time(case_dir, start_time="25200")
    print(
        "[OK] Applied Tambient/wambient/cloudCover and SIMX-based uniform side BCs. "
        f"windDirConvention={args.wind_dir_convention}, reverseFlow={args.reverse_flow}, "
        f"sideBCMode={args.side_bc_mode}, sideVectorSource={args.side_vector_source}, "
        f"internalU={_format_vec(internal_vec)}"
    )


if __name__ == "__main__":
    main()
