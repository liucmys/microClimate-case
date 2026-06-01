#!/usr/bin/env python3
"""Apply AOTI profile-driven initial and boundary conditions to an OpenFOAM case."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from aoti_solid_zoning import compute_cell_centers
from meteo_utils import (
    find_inflow_files_for_date,
    interpolate_profile,
    read_inflow_profile,
    sec_of_day,
    simx_start_datetime,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sync AOTI profile forcing into 0/air and start-time air fields")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory")
    ap.add_argument("--simx", type=Path, required=True, help="AOTI SIMX path")
    ap.add_argument("--fox", type=Path, required=True, help="AOTI FOX path")
    ap.add_argument(
        "--template-case",
        type=Path,
        default=None,
        help="Template case containing 0/ when missing",
    )
    ap.add_argument(
        "--start-time",
        default="25200",
        help="OpenFOAM start-time folder to populate from 0/",
    )
    ap.add_argument(
        "--inflow",
        type=Path,
        default=None,
        help="Optional explicit AOTI Inflow1D file. Defaults to the SIMX start-time profile.",
    )
    ap.add_argument(
        "--wind-dir-convention",
        choices=("math_to_x_ccw", "met_from_north_cw"),
        default="met_from_north_cw",
        help="Fallback convention used only when no Inflow1D profile can be found.",
    )
    ap.add_argument(
        "--reverse-flow",
        action="store_true",
        help="Reverse computed fallback wind vector direction.",
    )
    ap.add_argument(
        "--side-bc-mode",
        choices=("fixedAll", "relaxedOutlet"),
        default="relaxedOutlet",
        help="Fallback side boundary mode when no Inflow1D profile is available.",
    )
    ap.add_argument(
        "--side-vector-source",
        choices=("internal", "utarget"),
        default="internal",
        help="Fallback vector source when no Inflow1D profile is available.",
    )
    return ap.parse_args()


def _run(cmd: str) -> None:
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
    return (
        sum(v[0] for v in vals) / n,
        sum(v[1] for v in vals) / n,
        sum(v[2] for v in vals) / n,
    )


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
    match = re.search(rf"(^[ \t]*{re.escape(patch)}[ \t]*\n[ \t]*\{{\n)", text, flags=re.M)
    if not match:
        raise ValueError(f"Patch '{patch}' not found")
    patch_indent = re.match(r"^([ \t]*)", match.group(1)).group(1)
    body_start = match.end()
    tail = text[body_start:]
    next_patch = re.search(
        rf"(?m)^{re.escape(patch_indent)}[A-Za-z_][A-Za-z0-9_]*\s*$\n{re.escape(patch_indent)}\{{",
        tail,
    )
    next_boundary_close = re.search(r"(?m)^}\s*$", tail)
    if next_patch is not None:
        entry_end = body_start + next_patch.start()
    elif next_boundary_close is not None:
        entry_end = body_start + next_boundary_close.start()
    else:
        entry_end = len(text)

    return text[:body_start] + block + f"{patch_indent}}}\n" + text[entry_end:]


def _set_internal_vector(path: Path, values: np.ndarray) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    body = "\n".join(f"({float(v[0]):.9g} {float(v[1]):.9g} {float(v[2]):.9g})" for v in values)
    repl = f"internalField   nonuniform List<vector>\n{values.shape[0]}\n(\n{body}\n)\n;"
    text, n = re.subn(
        r"internalField\s+(?:uniform\s+(?:\([^;]+?\)|\$[A-Za-z_][A-Za-z0-9_]*)|nonuniform\s+List<vector>\s+\d+\s*\(.*?\)\s*)\s*;",
        repl,
        text,
        count=1,
        flags=re.S,
    )
    if n == 0:
        raise ValueError(f"Failed to replace internalField in {path}")
    path.write_text(text, encoding="utf-8")


def _set_internal_scalar(path: Path, values: np.ndarray) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    body = "\n".join(f"{float(v):.9g}" for v in values)
    repl = f"internalField   nonuniform List<scalar>\n{values.size}\n(\n{body}\n)\n;"
    text, n = re.subn(
        r"internalField\s+(?:uniform\s+[^;]+|nonuniform\s+List<scalar>\s+\d+\s*\(.*?\)\s*)\s*;",
        repl,
        text,
        count=1,
        flags=re.S,
    )
    if n == 0:
        raise ValueError(f"Failed to replace internalField in {path}")
    path.write_text(text, encoding="utf-8")


def _set_uinlet_macro(text: str, vec: Tuple[float, float, float]) -> str:
    return re.sub(
        r"(^\s*Uinlet\s+)\([^;]+\)(\s*;)",
        rf"\1{_format_vec(vec)}\2",
        text,
        count=1,
        flags=re.M,
    )


def _vector_profile_block(name: str, default_vec: Tuple[float, float, float], profile: dict[str, np.ndarray]) -> str:
    table_rows = ",\n".join(
        f"                {{{z:.2f}, {u:.6f}, {v:.6f}}}"
        for z, u, v in zip(profile["z"], profile["u"], profile["v"])
    )
    return (
        "        type            codedFixedValue;\n"
        f"        value           uniform {_format_vec(default_vec)};\n"
        f"        name            {name};\n"
        "        code\n"
        "        #{\n"
        "            static const scalar table[][3] = {\n"
        f"{table_rows}\n"
        "            };\n"
        f"            static const label nPts = {len(profile['z'])};\n"
        "            const vectorField& Cf = patch().Cf();\n"
        "            forAll(Cf, faceI)\n"
        "            {\n"
        "                scalar z = Cf[faceI].z();\n"
        "                if (z < table[0][0]) z = table[0][0];\n"
        "                if (z > table[nPts-1][0]) z = table[nPts-1][0];\n"
        "                label lo = 0;\n"
        "                for (label i = 1; i < nPts; ++i)\n"
        "                {\n"
        "                    if (table[i][0] > z) break;\n"
        "                    lo = i;\n"
        "                }\n"
        "                label hi = lo + 1;\n"
        "                if (hi >= nPts) hi = nPts - 1;\n"
        "                if (lo == hi)\n"
        "                {\n"
        "                    operator[](faceI) = vector(table[lo][1], table[lo][2], 0);\n"
        "                }\n"
        "                else\n"
        "                {\n"
        "                    scalar f = (z - table[lo][0]) / (table[hi][0] - table[lo][0]);\n"
        "                    scalar u = table[lo][1] + f * (table[hi][1] - table[lo][1]);\n"
        "                    scalar v = table[lo][2] + f * (table[hi][2] - table[lo][2]);\n"
        "                    operator[](faceI) = vector(u, v, 0);\n"
        "                }\n"
        "            }\n"
        "        #};\n"
    )


def _scalar_profile_block(name: str, default_value: float, z_nodes: np.ndarray, values: np.ndarray) -> str:
    table_rows = ",\n".join(
        f"                {{{z:.2f}, {value:.9g}}}"
        for z, value in zip(z_nodes, values)
    )
    return (
        "        type            codedFixedValue;\n"
        f"        value           uniform {default_value:.9g};\n"
        f"        name            {name};\n"
        "        code\n"
        "        #{\n"
        "            static const scalar table[][2] = {\n"
        f"{table_rows}\n"
        "            };\n"
        f"            static const label nPts = {len(z_nodes)};\n"
        "            const vectorField& Cf = patch().Cf();\n"
        "            forAll(Cf, faceI)\n"
        "            {\n"
        "                scalar z = Cf[faceI].z();\n"
        "                if (z < table[0][0]) z = table[0][0];\n"
        "                if (z > table[nPts-1][0]) z = table[nPts-1][0];\n"
        "                label lo = 0;\n"
        "                for (label i = 1; i < nPts; ++i)\n"
        "                {\n"
        "                    if (table[i][0] > z) break;\n"
        "                    lo = i;\n"
        "                }\n"
        "                label hi = lo + 1;\n"
        "                if (hi >= nPts) hi = nPts - 1;\n"
        "                if (lo == hi)\n"
        "                {\n"
        "                    operator[](faceI) = table[lo][1];\n"
        "                }\n"
        "                else\n"
        "                {\n"
        "                    scalar f = (z - table[lo][0]) / (table[hi][0] - table[lo][0]);\n"
        "                    operator[](faceI) = table[lo][1] + f * (table[hi][1] - table[lo][1]);\n"
        "                }\n"
        "            }\n"
        "        #};\n"
    )


def _update_u_file_uniform_fallback(
    u_path: Path,
    vectors: Dict[str, Tuple[float, float, float]],
    internal_vec: Tuple[float, float, float],
    side_bc_mode: str = "relaxedOutlet",
    side_vector_source: str = "internal",
) -> None:
    txt = u_path.read_text(encoding="utf-8", errors="replace")
    txt = _set_uinlet_macro(txt, internal_vec)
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


def _find_start_inflow_path(simx_path: Path) -> Path | None:
    simx_text = simx_path.read_text(encoding="utf-8", errors="replace")
    start_date, start_time = simx_start_datetime(simx_text)
    inflow_dir = simx_path.resolve().parent.parent / "inflow"
    if not inflow_dir.exists():
        return None
    target_sec = sec_of_day(start_time)
    matches = find_inflow_files_for_date(inflow_dir, start_date)
    for sec, _hms, path in matches:
        if sec == target_sec:
            return path
    if matches:
        return min(matches, key=lambda item: abs(item[0] - target_sec))[2]
    return None


def _profile_initial_fields(case_dir: Path, profile: dict[str, np.ndarray]) -> dict[str, float]:
    mesh_dir = case_dir / "constant" / "air" / "polyMesh"
    if not mesh_dir.exists():
        raise FileNotFoundError(f"Missing air polyMesh at {mesh_dir}")
    centers = np.asarray(compute_cell_centers(mesh_dir), dtype=float)
    z = centers[:, 2]
    u = interpolate_profile(z, profile["z"], profile["u"])
    v = interpolate_profile(z, profile["z"], profile["v"])
    t_k = interpolate_profile(z, profile["z"], profile["t_k"])
    q = interpolate_profile(z, profile["z"], profile["q"])
    u_field = np.column_stack((u, v, np.zeros_like(u)))

    _set_internal_vector(case_dir / "0" / "air" / "U", u_field)
    _set_internal_scalar(case_dir / "0" / "air" / "T", t_k)
    _set_internal_scalar(case_dir / "0" / "air" / "w", q)
    return {
        "n_cells": float(u_field.shape[0]),
        "mean_u": float(np.mean(u)),
        "mean_v": float(np.mean(v)),
        "mean_t_k": float(np.mean(t_k)),
        "mean_q": float(np.mean(q)),
    }


def _update_u_file_profile(u_path: Path, profile: dict[str, np.ndarray]) -> None:
    txt = u_path.read_text(encoding="utf-8", errors="replace")
    low_vec = (float(profile["u"][0]), float(profile["v"][0]), 0.0)
    txt = _set_uinlet_macro(txt, low_vec)
    txt = _replace_patch_block(txt, "east", _vector_profile_block("aotiProfileInletEast", low_vec, profile))
    txt = _replace_patch_block(txt, "north", _vector_profile_block("aotiProfileInletNorth", low_vec, profile))
    u_path.write_text(txt, encoding="utf-8")


def _update_scalar_file_profile(field_path: Path, patch_names: tuple[str, ...], profile_name: str, z_nodes: np.ndarray, values: np.ndarray) -> None:
    txt = field_path.read_text(encoding="utf-8", errors="replace")
    default_value = float(values[0])
    for patch in patch_names:
        txt = _replace_patch_block(
            txt,
            patch,
            _scalar_profile_block(f"{profile_name}_{patch}", default_value, z_nodes, values),
        )
    field_path.write_text(txt, encoding="utf-8")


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

    inflow_path = args.inflow.resolve() if args.inflow else _find_start_inflow_path(args.simx.resolve())
    mapping_summary = None
    if inflow_path is not None and inflow_path.exists():
        profile = read_inflow_profile(inflow_path)
        mapping_summary = _profile_initial_fields(case_dir, profile)
        _update_u_file_profile(case_dir / "0" / "air" / "U", profile)
        _update_scalar_file_profile(case_dir / "0" / "air" / "T", ("east", "north"), "aotiProfileT", profile["z"], profile["t_k"])
        _update_scalar_file_profile(case_dir / "0" / "air" / "w", ("east", "north"), "aotiProfileW", profile["z"], profile["q"])
    else:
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
        _update_u_file_uniform_fallback(
            case_dir / "0" / "air" / "U",
            vectors,
            internal_vec,
            side_bc_mode=args.side_bc_mode,
            side_vector_source=args.side_vector_source,
        )

    _sync_start_time(case_dir, start_time=args.start_time)

    if inflow_path is not None and inflow_path.exists():
        low_profile = read_inflow_profile(inflow_path)
        print(
            "[OK] Applied AOTI Inflow1D 1D profiles to 0/air and start-time air fields. "
            f"inflow={inflow_path} "
            f"U2m={_format_vec((float(low_profile['u'][0]), float(low_profile['v'][0]), 0.0))} "
            f"T2m={float(low_profile['t_k'][0]):.6f}K "
            f"q2m={float(low_profile['q'][0]):.9f}kg/kg "
            f"nCells={int(mapping_summary['n_cells']) if mapping_summary else 0}"
        )
    else:
        print("[OK] Inflow1D start profile not found; kept fallback uniform U side BC sync.")


if __name__ == "__main__":
    main()
