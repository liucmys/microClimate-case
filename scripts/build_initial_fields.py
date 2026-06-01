#!/usr/bin/env python3
"""Build case-local initial fields from runtime profile and anomaly inputs."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_solid_zoning import compute_cell_centers
from scripts.case_input_utils import (
    load_anomaly_rows,
    parse_blockmesh_bounds,
    read_profile_csv,
    write_scalar_time_table,
)
from scripts.meteo_utils import interpolate_profile


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--profile-file", type=Path, required=True)
    ap.add_argument("--boundary-profile-file", type=Path, default=None)
    ap.add_argument("--anomaly-file", type=Path, default=None)
    ap.add_argument("--start-time", default="25200")
    ap.add_argument("--end-time", type=int, default=28800)
    ap.add_argument("--grid-dx", type=float, default=4.0)
    ap.add_argument("--grid-dy", type=float, default=4.0)
    ap.add_argument("--smooth-radius-cells", type=int, default=2)
    ap.add_argument("--max-delta-u", type=float, default=1.5)
    ap.add_argument("--max-delta-t", type=float, default=2.0)
    ap.add_argument("--max-delta-q-gkg", type=float, default=2.0)
    ap.add_argument(
        "--skip-ambient-tables",
        action="store_true",
        help="Do not overwrite Tambient/wambient (use generate_aoti_forcing_tables.py output)",
    )
    return ap.parse_args()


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
    text, count = re.subn(
        r"internalField\s+(?:uniform\s+(?:\([^;]+?\)|\$[A-Za-z_][A-Za-z0-9_]*)|nonuniform\s+List<vector>\s+\d+\s*\(.*?\)\s*)\s*;",
        repl,
        text,
        count=1,
        flags=re.S,
    )
    if count == 0:
        raise ValueError(f"Failed to replace internalField in {path}")
    path.write_text(text, encoding="utf-8")


def _set_internal_scalar(path: Path, values: np.ndarray) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    body = "\n".join(f"{float(v):.9g}" for v in values)
    repl = f"internalField   nonuniform List<scalar>\n{values.size}\n(\n{body}\n)\n;"
    text, count = re.subn(
        r"internalField\s+(?:uniform\s+[^;]+|nonuniform\s+List<scalar>\s+\d+\s*\(.*?\)\s*)\s*;",
        repl,
        text,
        count=1,
        flags=re.S,
    )
    if count == 0:
        raise ValueError(f"Failed to replace internalField in {path}")
    path.write_text(text, encoding="utf-8")


def _format_vec(vec: tuple[float, float, float]) -> str:
    return f"({vec[0]:.6f} {vec[1]:.6f} {vec[2]:.6f})"


def _set_uinlet_macro(text: str, vec: tuple[float, float, float]) -> str:
    return re.sub(
        r"(^\s*Uinlet\s+)\([^;]+\)(\s*;)",
        rf"\1{_format_vec(vec)}\2",
        text,
        count=1,
        flags=re.M,
    )


def _vector_profile_block(name: str, default_vec: tuple[float, float, float], profile: dict[str, np.ndarray]) -> str:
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


def _scalar_profile_block(name: str, default_value: float, profile: dict[str, np.ndarray], key: str) -> str:
    table_rows = ",\n".join(
        f"                {{{z:.2f}, {value:.9g}}}"
        for z, value in zip(profile["z"], profile[key])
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


def _update_u_boundary(path: Path, profile: dict[str, np.ndarray]) -> None:
    low_vec = (float(profile["u"][0]), float(profile["v"][0]), 0.0)
    text = path.read_text(encoding="utf-8", errors="replace")
    text = _set_uinlet_macro(text, low_vec)
    text = _replace_patch_block(text, "east", _vector_profile_block("caseInputProfileEast", low_vec, profile))
    text = _replace_patch_block(text, "north", _vector_profile_block("caseInputProfileNorth", low_vec, profile))
    path.write_text(text, encoding="utf-8")


def _update_scalar_boundary(path: Path, profile: dict[str, np.ndarray], field_key: str, prefix: str) -> None:
    default_value = float(profile[field_key][0])
    text = path.read_text(encoding="utf-8", errors="replace")
    text = _replace_patch_block(text, "east", _scalar_profile_block(f"{prefix}_east", default_value, profile, field_key))
    text = _replace_patch_block(text, "north", _scalar_profile_block(f"{prefix}_north", default_value, profile, field_key))
    path.write_text(text, encoding="utf-8")


def _box_smooth(data: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.where(valid, data, 0.0)
    total = np.zeros_like(data, dtype=float)
    count = np.zeros_like(data, dtype=float)
    for dj in range(-radius, radius + 1):
        src_j = slice(max(0, -dj), min(data.shape[0], data.shape[0] - dj))
        dst_j = slice(max(0, dj), min(data.shape[0], data.shape[0] + dj))
        for di in range(-radius, radius + 1):
            src_i = slice(max(0, -di), min(data.shape[1], data.shape[1] - di))
            dst_i = slice(max(0, di), min(data.shape[1], data.shape[1] + di))
            chunk_valid = valid[src_j, src_i]
            total[dst_j, dst_i] += np.where(chunk_valid, data[src_j, src_i], 0.0)
            count[dst_j, dst_i] += chunk_valid.astype(float)
    out = np.zeros_like(data, dtype=float)
    good = count > 0.0
    out[good] = total[good] / count[good]
    return out


def _load_smoothed_anomaly_grids(
    anomaly_path: Path | None,
    nx: int,
    ny: int,
    radius: int,
    max_delta_u: float,
    max_delta_t: float,
    max_delta_q: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    if anomaly_path is None or not anomaly_path.exists():
        return None

    rows = load_anomaly_rows(anomaly_path)
    if not rows:
        return None

    z_layers = sorted({row["z_m"] for row in rows})
    z_index = {z_m: idx for idx, z_m in enumerate(z_layers)}
    grids = {
        "du": np.zeros((len(z_layers), ny, nx), dtype=float),
        "dv": np.zeros((len(z_layers), ny, nx), dtype=float),
        "dT": np.zeros((len(z_layers), ny, nx), dtype=float),
        "dq": np.zeros((len(z_layers), ny, nx), dtype=float),
    }
    valid = np.zeros((len(z_layers), ny, nx), dtype=bool)

    for row in rows:
        ix = row["ix"]
        iy = row["iy"]
        if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
            continue
        k = z_index[row["z_m"]]
        grids["du"][k, iy, ix] = row["du_ms"]
        grids["dv"][k, iy, ix] = row["dv_ms"]
        grids["dT"][k, iy, ix] = row["dT_k"]
        grids["dq"][k, iy, ix] = row["dq_kgkg"]
        valid[k, iy, ix] = True

    smoothed = {
        "du": np.zeros_like(grids["du"]),
        "dv": np.zeros_like(grids["dv"]),
        "dT": np.zeros_like(grids["dT"]),
        "dq": np.zeros_like(grids["dq"]),
    }
    for level in range(len(z_layers)):
        layer_valid = valid[level]
        smoothed["du"][level] = np.clip(_box_smooth(grids["du"][level], layer_valid, radius), -max_delta_u, max_delta_u)
        smoothed["dv"][level] = np.clip(_box_smooth(grids["dv"][level], layer_valid, radius), -max_delta_u, max_delta_u)
        smoothed["dT"][level] = np.clip(_box_smooth(grids["dT"][level], layer_valid, radius), -max_delta_t, max_delta_t)
        smoothed["dq"][level] = np.clip(_box_smooth(grids["dq"][level], layer_valid, radius), -max_delta_q, max_delta_q)
    return np.asarray(z_layers, dtype=float), smoothed


def _sample_anomaly(
    z_layers: np.ndarray,
    grids: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
) -> dict[str, np.ndarray]:
    ix = np.clip(np.floor((x - x_min) / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((y - y_min) / dy).astype(int), 0, ny - 1)
    hi = np.searchsorted(z_layers, z, side="left")
    hi = np.clip(hi, 0, len(z_layers) - 1)
    lo = np.clip(hi - 1, 0, len(z_layers) - 1)
    same = lo == hi

    out: dict[str, np.ndarray] = {}
    for key, grid in grids.items():
        lo_vals = grid[lo, iy, ix]
        hi_vals = grid[hi, iy, ix]
        vals = lo_vals.copy()
        interp = ~same
        if np.any(interp):
            z_lo = z_layers[lo[interp]]
            z_hi = z_layers[hi[interp]]
            alpha = (z[interp] - z_lo) / np.maximum(z_hi - z_lo, 1e-9)
            vals[interp] = lo_vals[interp] + alpha * (hi_vals[interp] - lo_vals[interp])
        out[key] = vals
    return out


def _sync_start_time_air(case_dir: Path, start_time: str) -> None:
    src = case_dir / "0" / "air"
    dst = case_dir / start_time / "air"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("U", "T", "w"):
        shutil.copy2(src / name, dst / name)


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    air_mesh = case_dir / "constant" / "air" / "polyMesh"
    if not air_mesh.exists():
        raise FileNotFoundError(f"Missing air polyMesh at {air_mesh}")

    profile = read_profile_csv(args.profile_file.resolve())
    boundary_profile = (
        read_profile_csv(args.boundary_profile_file.resolve())
        if args.boundary_profile_file is not None
        else profile
    )
    centers = np.asarray(compute_cell_centers(air_mesh), dtype=float)
    x = centers[:, 0]
    y = centers[:, 1]
    z = centers[:, 2]

    u = interpolate_profile(z, profile["z"], profile["u"])
    v = interpolate_profile(z, profile["z"], profile["v"])
    t_k = interpolate_profile(z, profile["z"], profile["t_k"])
    q = interpolate_profile(z, profile["z"], profile["q"])

    bounds = parse_blockmesh_bounds(case_dir / "system" / "blockMeshDict")
    nx = int(round((bounds["xMax"] - bounds["xMin"]) / args.grid_dx))
    ny = int(round((bounds["yMax"] - bounds["yMin"]) / args.grid_dy))
    anomaly_payload = _load_smoothed_anomaly_grids(
        args.anomaly_file.resolve() if args.anomaly_file else None,
        nx,
        ny,
        args.smooth_radius_cells,
        args.max_delta_u,
        args.max_delta_t,
        args.max_delta_q_gkg / 1000.0,
    )
    if anomaly_payload is not None:
        z_layers, anomaly_grids = anomaly_payload
        sampled = _sample_anomaly(
            z_layers,
            anomaly_grids,
            x,
            y,
            z,
            bounds["xMin"],
            bounds["yMin"],
            args.grid_dx,
            args.grid_dy,
            nx,
            ny,
        )
        u += sampled["du"]
        v += sampled["dv"]
        t_k += sampled["dT"]
        q += sampled["dq"]

    u_field = np.column_stack((u, v, np.zeros_like(u)))
    zero_air = case_dir / "0" / "air"
    _set_internal_vector(zero_air / "U", u_field)
    _set_internal_scalar(zero_air / "T", t_k)
    _set_internal_scalar(zero_air / "w", q)

    _update_u_boundary(zero_air / "U", boundary_profile)
    _update_scalar_boundary(zero_air / "T", boundary_profile, "t_k", "caseInputProfileT")
    _update_scalar_boundary(zero_air / "w", boundary_profile, "q", "caseInputProfileW")

    if not args.skip_ambient_tables:
        ambient_t = float(boundary_profile["t_k"][0])
        ambient_q = float(boundary_profile["q"][0])
        end_time_minus_one = max(int(args.start_time), int(args.end_time) - 1)
        scalar_rows_t = [
            (int(args.start_time), ambient_t),
            (end_time_minus_one, ambient_t),
            (int(args.end_time), ambient_t),
            (86400, ambient_t),
        ]
        scalar_rows_q = [
            (int(args.start_time), ambient_q),
            (end_time_minus_one, ambient_q),
            (int(args.end_time), ambient_q),
            (86400, ambient_q),
        ]
        write_scalar_time_table(zero_air / "Tambient", scalar_rows_t, "{:.6f}")
        write_scalar_time_table(zero_air / "wambient", scalar_rows_q, "{:.9f}")

    _sync_start_time_air(case_dir, args.start_time)
    if not args.skip_ambient_tables:
        for name in ("Tambient", "wambient"):
            src = zero_air / name
            dst = case_dir / args.start_time / "air" / name
            if src.exists():
                shutil.copy2(src, dst)

    anomaly_mode = "profilePlusAnomaly" if anomaly_payload is not None else "profileOnly"
    print(
        "[OK] Built case-local initial air fields: "
        f"mode={anomaly_mode} "
        f"nCells={u_field.shape[0]} "
        f"meanU=({float(np.mean(u)):.6f},{float(np.mean(v)):.6f},0.000000) "
        f"meanT={float(np.mean(t_k)):.6f} "
        f"meanQ={float(np.mean(q)):.9f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
