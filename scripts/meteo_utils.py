#!/usr/bin/env python3
"""Shared meteorological helper functions for scripts."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np


def rh_from_q_t_p(q: float | np.ndarray, t_k: np.ndarray, p_pa: float) -> np.ndarray:
    """Compute RH ratio from specific humidity, temperature (K), and pressure (Pa)."""
    e = q * p_pa / (0.622 + 0.378 * q)
    t_c = t_k - 273.15
    es = 610.94 * np.exp((17.625 * t_c) / (t_c + 243.04))
    return np.clip(e / es, 0.0, 1.2)


def sec_of_day(hms: str) -> int:
    hh, mm, ss = (int(x) for x in hms.split(":"))
    return hh * 3600 + mm * 60 + ss


def simx_start_datetime(simx_text: str) -> tuple[str, str]:
    md = re.search(r"<startDate>\s*([0-9]{2})\.([0-9]{2})\.([0-9]{4})\s*</startDate>", simx_text)
    mt = re.search(r"<startTime>\s*([0-9]{2}:[0-9]{2}:[0-9]{2})\s*</startTime>", simx_text)
    if not md:
        raise ValueError("Cannot parse <startDate> from SIMX")
    if not mt:
        raise ValueError("Cannot parse <startTime> from SIMX")
    dd, mm, yyyy = md.group(1), md.group(2), md.group(3)
    return f"{yyyy}-{mm}-{dd}", mt.group(1)


def find_inflow_files_for_date(inflow_dir: Path, target_date: str) -> list[tuple[int, str, Path]]:
    pattern = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.Inflow1D$")
    dated: list[tuple[str, int, str, Path]] = []
    for path in sorted(inflow_dir.glob("*.Inflow1D")):
        match = pattern.search(path.name)
        if not match:
            continue
        date = match.group(1)
        hms = f"{match.group(2)}:{match.group(3)}:{match.group(4)}"
        dated.append((date, sec_of_day(hms), hms, path))

    selected = [item for item in dated if item[0] == target_date]
    if not selected:
        mmdd = target_date[5:]
        fallback_dates = sorted({date for date, *_rest in dated if date[5:] == mmdd})
        if not fallback_dates:
            return []
        chosen_date = fallback_dates[-1]
        selected = [item for item in dated if item[0] == chosen_date]

    return [(sec, hms, path) for _date, sec, hms, path in sorted(selected, key=lambda item: item[1])]


def read_inflow_profile(path: Path) -> dict[str, np.ndarray]:
    rows: list[tuple[float, float, float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 6:
                continue
            rows.append(
                (
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]) + 273.15,
                    float(row[5]) / 1000.0,
                )
            )

    if not rows:
        raise ValueError(f"No profile rows found in {path}")

    arr = np.asarray(rows, dtype=float)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    return {
        "z": arr[:, 0],
        "u": arr[:, 1],
        "v": arr[:, 2],
        "t_k": arr[:, 3],
        "q": arr[:, 4],
    }


def interpolate_profile(z_query: np.ndarray, z_nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.interp(
        np.asarray(z_query, dtype=float),
        np.asarray(z_nodes, dtype=float),
        np.asarray(values, dtype=float),
        left=float(values[0]),
        right=float(values[-1]),
    )
