#!/usr/bin/env python3
"""Generate OpenFOAM ambient forcing tables from AOTI SIMX + FOX + Inflow1D.

Outputs (under --case):
  - 0/air/Tambient   [K]
  - 0/air/wambient   [kg/kg]
  - 0/air/cloudCover [0-1]

Temperature and humidity prefer the AOTI Inflow1D low-level profile so the
OpenFOAM scalar forcing stays on the same evidence chain as the AOTI outputs.
Cloud cover still comes from FOX.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meteo_utils import (
    find_inflow_files_for_date,
    read_inflow_profile,
    sec_of_day,
    simx_start_datetime,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Tambient/wambient/cloudCover from AOTI forcing")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory")
    ap.add_argument("--simx", type=Path, required=True, help="AOTI SIMX path")
    ap.add_argument("--fox", type=Path, required=True, help="AOTI FOX path")
    ap.add_argument(
        "--reference-height-m",
        type=float,
        default=2.0,
        help="Reference height used when collapsing Inflow1D to scalar ambient tables",
    )
    return ap.parse_args()


def _cover_fraction(step: dict) -> float:
    vals = []
    for key in ("lClouds", "mClouds", "hClouds"):
        val = step.get(key, -999)
        if isinstance(val, (int, float)) and val >= 0:
            vals.append(float(val))
    if not vals:
        return 0.0
    return max(0.0, min(1.0, sum(vals) / len(vals) / 100.0))


def _write_table(path: Path, pairs: list[tuple[int, float]], fmt: str) -> None:
    lines = ["("]
    for t_sec, value in pairs:
        lines.append(f"( {t_sec} {fmt.format(value)} )")
    lines.append(");")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pick_reference_value(profile: dict[str, object], reference_height_m: float) -> tuple[float, float]:
    z = profile["z"]
    t_k = profile["t_k"]
    q = profile["q"]
    idx = min(range(len(z)), key=lambda i: abs(float(z[i]) - reference_height_m))
    return float(t_k[idx]), float(q[idx])


def _load_fox_rows(fox_path: Path, target_date: str) -> dict[int, dict[str, float]]:
    fox = json.loads(fox_path.read_text(encoding="utf-8", errors="replace"))
    steps_all = fox.get("timestepList", [])
    steps = [step for step in steps_all if step.get("date") == target_date]
    if not steps:
        mmdd = target_date[5:]
        fallback_dates = sorted({step.get("date", "") for step in steps_all if step.get("date", "")[5:] == mmdd})
        if not fallback_dates:
            raise ValueError(f"No FOX timesteps for SIMX startDate={target_date} (or same MM-DD)")
        chosen = fallback_dates[-1]
        steps = [step for step in steps_all if step.get("date") == chosen]

    rows: dict[int, dict[str, float]] = {}
    for step in steps:
        t_sec = sec_of_day(step["time"])
        rows[t_sec] = {
            "cloud_cover": _cover_fraction(step),
            "t_k": float(step["tProfile"][0]["value"]),
            "q": float(step["qProfile"][0]["value"]) / 1000.0,
        }
    return rows


def _find_nearest_fox_step(fox_rows: dict[int, dict[str, float]], target_sec: int) -> tuple[int, dict[str, float]]:
    best_sec = min(fox_rows, key=lambda sec: abs(sec - target_sec))
    return best_sec, fox_rows[best_sec]


def _load_inflow_rows(simx_path: Path, target_date: str, reference_height_m: float) -> list[tuple[int, float, float, str]]:
    inflow_dir = simx_path.resolve().parent.parent / "inflow"
    if not inflow_dir.exists():
        return []

    rows: list[tuple[int, float, float, str]] = []
    for t_sec, hms, path in find_inflow_files_for_date(inflow_dir, target_date):
        profile = read_inflow_profile(path)
        t_k, q = _pick_reference_value(profile, reference_height_m)
        rows.append((t_sec, t_k, q, hms))
    return rows


def main() -> None:
    args = parse_args()
    case = args.case.resolve()
    air0 = case / "0" / "air"
    air0.mkdir(parents=True, exist_ok=True)

    simx_text = args.simx.read_text(encoding="utf-8", errors="replace")
    target_date, target_time = simx_start_datetime(simx_text)
    target_start_sec = sec_of_day(target_time)

    fox_rows = _load_fox_rows(args.fox.resolve(), target_date)
    inflow_rows = _load_inflow_rows(args.simx.resolve(), target_date, args.reference_height_m)

    if inflow_rows:
        scalar_rows: list[tuple[int, float, float, float]] = []
        for t_sec, t_k, q, _hms in inflow_rows:
            _fox_sec, fox_step = _find_nearest_fox_step(fox_rows, t_sec)
            scalar_rows.append((t_sec, t_k, q, fox_step["cloud_cover"]))

        # Avoid a 28799 -> 86400 ramp when the case ends at 28800.
        if scalar_rows and scalar_rows[-1][0] == 28799:
            last = scalar_rows[-1]
            scalar_rows.append((28800, last[1], last[2], last[3]))
        source_label = "Inflow1D(low-level)+FOX(cloud)"
    else:
        scalar_rows = [
            (t_sec, step["t_k"], step["q"], step["cloud_cover"])
            for t_sec, step in sorted(fox_rows.items())
        ]
        source_label = "FOX-only fallback"

    scalar_rows.sort(key=lambda row: row[0])
    if not scalar_rows:
        raise ValueError("No forcing rows available")
    if scalar_rows[0][0] > target_start_sec:
        first = scalar_rows[0]
        scalar_rows.insert(0, (target_start_sec, first[1], first[2], first[3]))
    if scalar_rows[-1][0] < 86400:
        last = scalar_rows[-1]
        scalar_rows.append((86400, last[1], last[2], last[3]))

    _write_table(air0 / "Tambient", [(t, t_k) for t, t_k, _q, _cc in scalar_rows], "{:.6f}")
    _write_table(air0 / "wambient", [(t, q) for t, _t_k, q, _cc in scalar_rows], "{:.9f}")
    _write_table(air0 / "cloudCover", [(t, cc) for t, _t_k, _q, cc in scalar_rows], "{:.6f}")

    row_07 = next((row for row in scalar_rows if row[0] == target_start_sec), scalar_rows[0])
    print(
        f"[OK] source={source_label} startDate={target_date} startTime={target_time} "
        f"T@{target_start_sec}={row_07[1]:.6f}K q@{target_start_sec}={row_07[2]:.9f}kg/kg "
        f"referenceHeight={args.reference_height_m:.2f}m"
    )


if __name__ == "__main__":
    main()
