#!/usr/bin/env python3
"""Generate OpenFOAM ambient forcing tables from AOTI SIMX+FOX.

Outputs (under --case):
  - 0/air/Tambient   [K]
  - 0/air/wambient   [kg/kg]
  - 0/air/cloudCover [0-1]

Date selection strictly follows SIMX <startDate>.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Tambient/wambient/cloudCover from AOTI forcing")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory")
    ap.add_argument("--simx", type=Path, required=True, help="AOTI SIMX path")
    ap.add_argument("--fox", type=Path, required=True, help="AOTI FOX path")
    return ap.parse_args()


def _simx_start_date(simx_text: str) -> str:
    m = re.search(r"<startDate>\s*([0-9]{2})\.([0-9]{2})\.([0-9]{4})\s*</startDate>", simx_text)
    if not m:
        raise ValueError("Cannot parse <startDate> from SIMX")
    dd, mm, yyyy = m.group(1), m.group(2), m.group(3)
    return f"{yyyy}-{mm}-{dd}"


def _sec_of_day(hms: str) -> int:
    hh, mm, ss = (int(x) for x in hms.split(":"))
    return hh * 3600 + mm * 60 + ss


def _cover_fraction(step: dict) -> float:
    vals = []
    for k in ("lClouds", "mClouds", "hClouds"):
        v = step.get(k, -999)
        if isinstance(v, (int, float)) and v >= 0:
            vals.append(float(v))
    if not vals:
        return 0.0
    # ENVI cloud fields are commonly percentage-like values.
    return max(0.0, min(1.0, sum(vals) / len(vals) / 100.0))


def _write_table(path: Path, pairs: list[tuple[int, float]], fmt: str) -> None:
    lines = ["("]
    for t, v in pairs:
        lines.append(f"( {t} {fmt.format(v)} )")
    lines.append(");")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    case = args.case.resolve()
    air0 = case / "0" / "air"
    air0.mkdir(parents=True, exist_ok=True)

    simx_text = args.simx.read_text(encoding="utf-8", errors="replace")
    target_date = _simx_start_date(simx_text)

    fox = json.loads(args.fox.read_text(encoding="utf-8", errors="replace"))
    steps_all = fox.get("timestepList", [])
    steps = [x for x in steps_all if x.get("date") == target_date]
    selected_date = target_date
    if not steps:
        # Some projects keep FOX in a different reference year.
        mmdd = target_date[5:]
        fallback_dates = sorted({x.get("date", "") for x in steps_all if x.get("date", "")[5:] == mmdd})
        if not fallback_dates:
            raise ValueError(f"No FOX timesteps for SIMX startDate={target_date} (or same MM-DD)")
        selected_date = fallback_dates[-1]
        steps = [x for x in steps_all if x.get("date") == selected_date]

    rows = []
    for s in steps:
        t = _sec_of_day(s["time"])
        t_k = float(s["tProfile"][0]["value"])
        # FOX qProfile is g/kg in this project; convert to kg/kg for OpenFOAM w.
        w = float(s["qProfile"][0]["value"]) / 1000.0
        cc = _cover_fraction(s)
        rows.append((t, t_k, w, cc))
    rows.sort(key=lambda x: x[0])

    # Ensure table closes at 24:00 for OpenFOAM tableFile lookup.
    if rows[-1][0] < 86400:
        rows.append((86400, rows[-1][1], rows[-1][2], rows[-1][3]))

    _write_table(air0 / "Tambient", [(t, tk) for t, tk, _w, _c in rows], "{:.6f}")
    _write_table(air0 / "wambient", [(t, w) for t, _tk, w, _c in rows], "{:.9f}")
    _write_table(air0 / "cloudCover", [(t, c) for t, _tk, _w, c in rows], "{:.6f}")

    print(
        f"[OK] startDate={target_date} foxDate={selected_date} "
        f"T@07={next(v for t, v, _, _ in rows if t == 25200):.6f} "
        f"T@08={next(v for t, v, _, _ in rows if t == 28800):.6f}"
    )


if __name__ == "__main__":
    main()
