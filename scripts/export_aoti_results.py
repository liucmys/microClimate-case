#!/usr/bin/env python3
"""Create an AOTI-aligned export package from microClimate_v1 outputs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_export_lib import (
    build_slice_profile,
    find_var_index,
    interpolate_profile,
    layer_centers,
    load_case_env,
    load_contract,
    preserve_template_fields,
    read_edx_metadata,
    read_edt,
    read_field_mean,
    read_inflow_rows,
    template_paths,
    write_edt,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export microClimate_v1 results to an AOTI-aligned package")
    ap.add_argument("--case", type=Path, default=Path.cwd(), help="Case directory")
    ap.add_argument("--time", default=None, help="OpenFOAM time folder to export")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override export root")
    return ap.parse_args()


def _scalar(mean_value: np.ndarray) -> float:
    arr = np.atleast_1d(mean_value).astype(float)
    return float(arr[0]) if arr.size == 1 else float(np.nanmean(arr))


def _read_static_mean(case_dir: Path, export_time: str, region: str, field: str) -> np.ndarray:
    try:
        return read_field_mean(case_dir, export_time, region, field)
    except FileNotFoundError:
        pass

    candidates = []
    target = float(export_time)
    for child in case_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            value = float(child.name)
        except ValueError:
            continue
        if value <= target:
            candidates.append((value, child.name))
    for _value, time_name in sorted(candidates, reverse=True):
        try:
            return read_field_mean(case_dir, time_name, region, field)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"Missing field '{field}' in {export_time}/{region} and earlier times")


def _copy_static_inputs(paths: dict[str, Path], export_root: Path) -> None:
    (export_root / "inputData").mkdir(parents=True, exist_ok=True)
    for key in ("INX", "INXGRID_EDX", "INXGRID_EDT", "SIMX"):
        shutil.copy2(paths[key], export_root / "inputData" / paths[key].name)


def _fill_layered_field(data: np.ndarray, idx: int, values: np.ndarray) -> None:
    data[idx] = values[:, None, None]


def main() -> None:
    args = parse_args()
    case_dir = args.case.resolve()
    env = load_case_env(case_dir)
    contract = load_contract(case_dir)
    export_time = args.time or env["EXPORT_TIME"]
    aoti_root = Path(env["AOTI_ROOT"])
    export_root = (args.out_dir or (case_dir / "exports" / export_time)).resolve()
    export_root.mkdir(parents=True, exist_ok=True)

    paths = template_paths(aoti_root, export_time)
    _copy_static_inputs(paths, export_root)

    slice_profile = build_slice_profile(case_dir, export_time, contract["sliceHeightsM"])
    k_mean = _scalar(read_field_mean(case_dir, export_time, "air", "k"))
    eps_mean = _scalar(read_field_mean(case_dir, export_time, "air", "epsilon"))
    nut_mean = _scalar(read_field_mean(case_dir, export_time, "air", "nut"))
    ground_ts = _scalar(read_field_mean(case_dir, export_time, "ground", "Ts")) - 273.15
    building_ts = _scalar(read_field_mean(case_dir, export_time, "buildings", "Ts")) - 273.15
    leaf_temp = _scalar(read_field_mean(case_dir, export_time, "air", "T")) - 273.15
    lad_mean = _scalar(_read_static_mean(case_dir, export_time, "air", "LAD"))
    qs_mean = _scalar(read_field_mean(case_dir, export_time, "air", "qs"))
    qr_mean = _scalar(read_field_mean(case_dir, export_time, "air", "qr"))
    near_surface_temp = float(slice_profile["temp_c"][0])
    near_surface_q = float(slice_profile["q_gkg"][0])
    near_surface_ws = float(slice_profile["ws_xy"][0])
    near_surface_rh = float(slice_profile["rh_pct"][0])

    manifests: dict[str, object] = {
        "exportTime": export_time,
        "sourceCase": str(case_dir),
        "sourceAotiRoot": str(aoti_root),
        "sliceProfile": {k: np.asarray(v).tolist() for k, v in slice_profile.items()},
        "means": {
            "k": k_mean,
            "epsilon": eps_mean,
            "nut": nut_mean,
            "groundTsC": ground_ts,
            "buildingTsC": building_ts,
            "leafTempC": leaf_temp,
            "ladMean": lad_mean,
            "qsMean": qs_mean,
            "qrMean": qr_mean,
        },
    }

    for prefix in ("AT", "FX", "RD", "VEG"):
        edx_key = f"{prefix}_EDX"
        edt_key = f"{prefix}_EDT"
        meta = read_edx_metadata(paths[edx_key])
        template = read_edt(meta, paths[edt_key])
        output = np.full_like(template, np.nan, dtype=np.float32)
        preserve_template_fields(
            output,
            template,
            meta["var_names"],
            contract["preserveTemplateKeywords"][prefix],
        )

        var_names = meta["var_names"]
        z_centers = layer_centers(meta["spacing_z"]) if meta["spacing_z"] else np.array([0.0])

        if prefix == "AT":
            profile_u = interpolate_profile(slice_profile, z_centers, "u")
            profile_v = interpolate_profile(slice_profile, z_centers, "v")
            profile_w = interpolate_profile(slice_profile, z_centers, "w")
            profile_ws = interpolate_profile(slice_profile, z_centers, "ws_xy")
            profile_tc = interpolate_profile(slice_profile, z_centers, "temp_c")
            profile_q = interpolate_profile(slice_profile, z_centers, "q_gkg")
            profile_rh = interpolate_profile(slice_profile, z_centers, "rh_pct")
            profile_dir = (np.degrees(np.arctan2(-profile_u, -profile_v)) + 360.0) % 360.0

            _fill_layered_field(output, find_var_index(var_names, ["flow u"]), profile_u)
            _fill_layered_field(output, find_var_index(var_names, ["flow v"]), profile_v)
            _fill_layered_field(output, find_var_index(var_names, ["flow w"]), profile_w)
            _fill_layered_field(output, find_var_index(var_names, ["wind speed"]), profile_ws)
            _fill_layered_field(output, find_var_index(var_names, ["wind direction"]), profile_dir)
            _fill_layered_field(output, find_var_index(var_names, ["potential air temperature"]), profile_tc)
            _fill_layered_field(output, find_var_index(var_names, ["specific humidity"]), profile_q)
            _fill_layered_field(output, find_var_index(var_names, ["relative humidity"]), profile_rh)
            _fill_layered_field(output, find_var_index(var_names, ["tke"]), np.full_like(z_centers, k_mean))
            _fill_layered_field(output, find_var_index(var_names, ["tke dissipation"]), np.full_like(z_centers, eps_mean))
            _fill_layered_field(output, find_var_index(var_names, ["vertical exchange coef"]), np.full_like(z_centers, nut_mean))
            _fill_layered_field(output, find_var_index(var_names, ["horizontal exchange coef"]), np.full_like(z_centers, nut_mean))
            _fill_layered_field(output, find_var_index(var_names, ["vegetation lad"]), np.full_like(z_centers, lad_mean))
            _fill_layered_field(output, find_var_index(var_names, ["mean radiant temp"]), profile_tc)

        elif prefix == "FX":
            building_height_idx = find_var_index(var_names, ["building height"], required=False)
            if building_height_idx >= 0:
                building_mask = np.isfinite(template[building_height_idx, 0]) & (template[building_height_idx, 0] > 0)
            else:
                building_mask = np.zeros((int(meta["ny"]), int(meta["nx"])), dtype=bool)
            surface_temp_idx = find_var_index(var_names, ["t surface"])
            output[surface_temp_idx, 0] = np.where(building_mask, building_ts, ground_ts)
            output[find_var_index(var_names, ["q surface"]), 0] = near_surface_q
            output[find_var_index(var_names, ["uv above surface"]), 0] = near_surface_ws
            output[find_var_index(var_names, ["t air biomet"]), 0] = near_surface_temp
            output[find_var_index(var_names, ["q air biomet"]), 0] = near_surface_q
            output[find_var_index(var_names, ["tmrt biomet"]), 0] = near_surface_temp
            output[find_var_index(var_names, ["wind speed biomet"]), 0] = near_surface_ws
            output[find_var_index(var_names, ["direct sw radiation"]), 0] = qs_mean
            output[find_var_index(var_names, ["direct sw radiation horizontal"]), 0] = qs_mean
            output[find_var_index(var_names, ["diffuse sw radiation horizontal"]), 0] = 0.5 * qs_mean
            output[find_var_index(var_names, ["lw radiation budget"]), 0] = qr_mean
            output[find_var_index(var_names, ["lw radiation sum all fluxes"]), 0] = qr_mean

        elif prefix == "RD":
            output[find_var_index(var_names, ["direct sw radation"]), :, :, :] = qs_mean
            output[find_var_index(var_names, ["direct sw radation horizontal"]), :, :, :] = qs_mean
            output[find_var_index(var_names, ["diffuse sw radiation"]), :, :, :] = 0.5 * qs_mean
            output[find_var_index(var_names, ["sum sw radiation"]), :, :, :] = 1.5 * qs_mean
            output[find_var_index(var_names, ["lw radiation from upper hemisphere"]), :, :, :] = qr_mean
            output[find_var_index(var_names, ["lw radiation from lower hemisphere"]), :, :, :] = qr_mean
            output[find_var_index(var_names, ["mean radiant temperature"]), :, :, :] = near_surface_temp

        elif prefix == "VEG":
            profile_u = interpolate_profile(slice_profile, z_centers, "u")
            profile_v = interpolate_profile(slice_profile, z_centers, "v")
            profile_w = interpolate_profile(slice_profile, z_centers, "w")
            profile_ws = interpolate_profile(slice_profile, z_centers, "ws_xy")
            profile_tc = interpolate_profile(slice_profile, z_centers, "temp_c")
            profile_q = interpolate_profile(slice_profile, z_centers, "q_gkg")
            profile_rh = interpolate_profile(slice_profile, z_centers, "rh_pct")
            profile_dir = (np.degrees(np.arctan2(-profile_u, -profile_v)) + 360.0) % 360.0

            _fill_layered_field(output, find_var_index(var_names, ["flow u"]), profile_u)
            _fill_layered_field(output, find_var_index(var_names, ["flow v"]), profile_v)
            _fill_layered_field(output, find_var_index(var_names, ["flow w"]), profile_w)
            _fill_layered_field(output, find_var_index(var_names, ["wind speed at vegetation"]), profile_ws)
            _fill_layered_field(output, find_var_index(var_names, ["wind direction at vegetation"]), profile_dir)
            _fill_layered_field(output, find_var_index(var_names, ["air temperature at vegetation"]), profile_tc)
            _fill_layered_field(output, find_var_index(var_names, ["spec. humidity at vegetation"]), profile_q)
            _fill_layered_field(output, find_var_index(var_names, ["relative humidity at vegetation"]), profile_rh)
            _fill_layered_field(output, find_var_index(var_names, ["tke at vegetation"]), np.full_like(z_centers, k_mean))
            _fill_layered_field(output, find_var_index(var_names, ["vegetation lad"]), np.full_like(z_centers, lad_mean))
            _fill_layered_field(output, find_var_index(var_names, ["direct sw radiation"]), np.full_like(z_centers, qs_mean))
            _fill_layered_field(output, find_var_index(var_names, ["diffuse sw radiation"]), np.full_like(z_centers, 0.5 * qs_mean))
            _fill_layered_field(output, find_var_index(var_names, ["reflected sw radiation"]), np.full_like(z_centers, 0.0))
            _fill_layered_field(output, find_var_index(var_names, ["mean radiant temperature"]), profile_tc)
            _fill_layered_field(output, find_var_index(var_names, ["leaf temperature"]), np.full_like(z_centers, leaf_temp))

        out_subdir = {
            "AT": "atmosphere",
            "FX": "surface",
            "RD": "radiation",
            "VEG": "vegetation",
        }[prefix]
        target_dir = export_root / out_subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths[edx_key], target_dir / paths[edx_key].name)
        write_edt(target_dir / paths[edt_key].name, output)

    inflow_rows = read_inflow_rows(paths["INFLOW"])
    inflow_target = export_root / "inflow"
    inflow_target.mkdir(parents=True, exist_ok=True)
    inflow_path = inflow_target / paths["INFLOW"].name
    with inflow_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(inflow_rows[0].keys())
        temp_key = next(name for name in fieldnames if "potential air temperature" in name.lower())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        z_axis = np.array([float(row["Z (m)"]) for row in inflow_rows], dtype=float)
        profile_u = np.interp(z_axis, slice_profile["z"], slice_profile["u"], left=slice_profile["u"][0], right=slice_profile["u"][-1])
        profile_v = np.interp(z_axis, slice_profile["z"], slice_profile["v"], left=slice_profile["v"][0], right=slice_profile["v"][-1])
        profile_tc = np.interp(z_axis, slice_profile["z"], slice_profile["temp_c"], left=slice_profile["temp_c"][0], right=slice_profile["temp_c"][-1])
        profile_q = np.interp(z_axis, slice_profile["z"], slice_profile["q_gkg"], left=slice_profile["q_gkg"][0], right=slice_profile["q_gkg"][-1])
        for row, u_val, v_val, t_val, q_val in zip(inflow_rows, profile_u, profile_v, profile_tc, profile_q):
            row["Flow u (m/s)"] = f"{u_val:.5f}"
            row["Flow v (m/s)"] = f"{v_val:.5f}"
            row[temp_key] = f"{t_val:.5f}"
            row["Specific Humidity (g/kg)"] = f"{q_val:.5f}"
            row["Km vertical (m2/s)"] = f"{nut_mean:.5f}"
            row["TKE (m2/m3)"] = f"{k_mean:.5f}"
            row["Turbulence Dissipation (m3/m3)"] = f"{eps_mean:.5f}"
            writer.writerow(row)

    (export_root / "export_manifest.json").write_text(
        json.dumps(manifests, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(export_root)


if __name__ == "__main__":
    main()
