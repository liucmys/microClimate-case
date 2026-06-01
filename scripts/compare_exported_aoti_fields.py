#!/usr/bin/env python3
"""Compare exported AOTI-style files against the reference AOTI package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.aoti_export_lib import (
    find_var_index,
    load_case_env,
    load_contract,
    read_edx_metadata,
    read_edt,
    template_paths,
)
from scripts.compare_openfoam_envimet_10m import read_envi_slice


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare exported AOTI-style outputs with the reference package")
    ap.add_argument("--case", type=Path, default=Path.cwd(), help="Case directory")
    ap.add_argument("--time", default=None, help="OpenFOAM/export time folder")
    ap.add_argument("--export-dir", type=Path, default=None, help="Override export directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory for markdown summary")
    return ap.parse_args()


def _mae(lhs: np.ndarray, rhs: np.ndarray) -> float:
    ny = min(lhs.shape[0], rhs.shape[0])
    nx = min(lhs.shape[1], rhs.shape[1])
    a = np.array(lhs[:ny, :nx], dtype=float, copy=True)
    b = np.array(rhs[:ny, :nx], dtype=float, copy=True)
    a[a <= -900.0] = np.nan
    b[b <= -900.0] = np.nan
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return float("nan")
    return float(np.nanmean(np.abs(a[mask] - b[mask])))


def _pass(value: float, threshold: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return "pass" if value <= threshold else "fail"


def main() -> None:
    args = parse_args()
    case_dir = args.case.resolve()
    env = load_case_env(case_dir)
    contract = load_contract(case_dir)
    export_time = args.time or env["EXPORT_TIME"]
    reference = template_paths(Path(env["AOTI_ROOT"]), export_time)
    export_root = (args.export_dir or (case_dir / "exports" / export_time)).resolve()
    out_dir = (args.out_dir or (case_dir / f"analysis_{export_time}")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_at_edx = export_root / "atmosphere" / reference["AT_EDX"].name
    exported_at_edt = export_root / "atmosphere" / reference["AT_EDT"].name
    reference_at_edx = reference["AT_EDX"]
    reference_at_edt = reference["AT_EDT"]

    slice_metrics: list[tuple[float, float, float, float]] = []
    for z_m in (1.5, 10.0):
        ref_slice = read_envi_slice(reference_at_edx, reference_at_edt, z_m, apply_rotation=False)
        exp_slice = read_envi_slice(exported_at_edx, exported_at_edt, z_m, apply_rotation=False)
        t_mae = _mae(exp_slice["T_c"], ref_slice["T_c"])
        rh_mae = _mae(exp_slice["RH_pct"], ref_slice["RH_pct"])
        ws_mae = _mae(exp_slice["WS"], ref_slice["WS"])
        slice_metrics.append((z_m, t_mae, rh_mae, ws_mae))

    fx_ref_meta = read_edx_metadata(reference["FX_EDX"])
    fx_ref = read_edt(fx_ref_meta, reference["FX_EDT"])
    fx_exp = read_edt(fx_ref_meta, export_root / "surface" / reference["FX_EDT"].name)
    fx_t_idx = find_var_index(fx_ref_meta["var_names"], ["t surface"])
    surface_t_mae = _mae(fx_exp[fx_t_idx, 0], fx_ref[fx_t_idx, 0])

    rd_ref_meta = read_edx_metadata(reference["RD_EDX"])
    rd_ref = read_edt(rd_ref_meta, reference["RD_EDT"])
    rd_exp = read_edt(rd_ref_meta, export_root / "radiation" / reference["RD_EDT"].name)
    rd_mrt_idx = find_var_index(rd_ref_meta["var_names"], ["mean radiant temperature"])
    mrt_mae = _mae(rd_exp[rd_mrt_idx, 0], rd_ref[rd_mrt_idx, 0])

    thresholds = contract["gateThresholds"]
    summary = {
        "time": export_time,
        "sliceMetrics": [
            {
                "z_m": z_m,
                "temperatureMaeC": t_mae,
                "relativeHumidityMaePct": rh_mae,
                "windSpeedMaeMs": ws_mae,
            }
            for z_m, t_mae, rh_mae, ws_mae in slice_metrics
        ],
        "surfaceTemperatureMaeC": surface_t_mae,
        "mrtMaeC": mrt_mae,
    }

    lines = [
        f"# Export Compare {export_time}",
        "",
        "| Quantity | Value | Gate | Result |",
        "| --- | ---: | ---: | --- |",
    ]
    for z_m, t_mae, rh_mae, ws_mae in slice_metrics:
        lines.append(
            f"| Temperature MAE @ {z_m:g} m (degC) | {t_mae:.3f} | {thresholds['temperatureMae']:.1f} | {_pass(t_mae, thresholds['temperatureMae'])} |"
        )
        lines.append(
            f"| RH MAE @ {z_m:g} m (%) | {rh_mae:.3f} | {thresholds['relativeHumidityMae']:.1f} | {_pass(rh_mae, thresholds['relativeHumidityMae'])} |"
        )
        lines.append(
            f"| Wind speed MAE @ {z_m:g} m (m/s) | {ws_mae:.3f} | {thresholds['windSpeedMae']:.1f} | {_pass(ws_mae, thresholds['windSpeedMae'])} |"
        )
    lines.append(
        f"| Surface temperature MAE (degC) | {surface_t_mae:.3f} | {thresholds['surfaceTemperatureMae']:.1f} | {_pass(surface_t_mae, thresholds['surfaceTemperatureMae'])} |"
    )
    lines.append(
        f"| MRT MAE (degC) | {mrt_mae:.3f} | {thresholds['mrtMae']:.1f} | {_pass(mrt_mae, thresholds['mrtMae'])} |"
    )
    lines.append("")
    lines.append("Surface sensible/latent/soil fluxes are intentionally left unmapped in this v1 export and are not gated yet.")

    (out_dir / f"export_compare_{export_time}.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / f"export_compare_{export_time}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_dir / f"export_compare_{export_time}.md")


if __name__ == "__main__":
    main()
