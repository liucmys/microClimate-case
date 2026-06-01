#!/usr/bin/env python3
"""Refresh boundary profile and ambient forcing tables from AOTI Inflow1D + FOX."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from scripts.case_input_utils import load_case_and_reference_env, write_profile_csv
from scripts.meteo_utils import find_inflow_files_for_date, read_inflow_profile, simx_start_datetime


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--boundary-sec", type=int, default=None, help="Second-of-day for boundary Inflow1D (default BOUNDARY_FORCING_SEC or END_TIME)")
    ap.add_argument("--reference-height-m", type=float, default=2.0)
    ap.add_argument("--skip-forcing-tables", action="store_true", help="Only update boundary_profile.csv")
    return ap.parse_args()


def _load_aoti_paths(case_dir: Path) -> dict[str, Path]:
    env_file = case_dir / "reference_sources.env"
    paths: dict[str, Path] = {}
    shell_env: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if key.startswith("export "):
                key = key.replace("export ", "", 1).strip()
            shell_env[key] = value
        for key, value in shell_env.items():
            expanded = value
            for env_key, env_val in shell_env.items():
                expanded = expanded.replace(f"${{{env_key}}}", env_val).replace(f"${env_key}", env_val)
            if key.startswith("AOTI_"):
                paths[key] = Path(expanded)
    manifest = case_dir / "constant" / "case_inputs" / "reference_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        simx = case_dir / "constant" / "case_inputs" / "reference" / "AOTI.SIMX"
        if simx.exists():
            paths["SIMX"] = simx
    return paths


def _pick_inflow(inflow_dir: Path, target_date: str, boundary_sec: int) -> Path:
    rows = find_inflow_files_for_date(inflow_dir, target_date)
    if not rows:
        raise FileNotFoundError(f"No Inflow1D files for date {target_date} under {inflow_dir}")
    best = min(rows, key=lambda item: abs(item[0] - boundary_sec))
    return best[2]


def main() -> int:
    args = parse_args()
    case_dir = args.case.resolve()
    case_env = load_case_and_reference_env(case_dir)
    boundary_sec = args.boundary_sec
    if boundary_sec is None:
        boundary_sec = int(os.environ.get("BOUNDARY_FORCING_SEC", case_env.get("END_TIME", "28800")))

    aoti = _load_aoti_paths(case_dir)
    simx = aoti.get("AOTI_SIMX") or case_dir / "constant" / "case_inputs" / "reference" / "AOTI.SIMX"
    fox = aoti.get("AOTI_FOX") or Path("/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output/inputData/QUANYUNHUI-REVIEW-A.FOX")
    if not simx.exists():
        raise FileNotFoundError(f"Missing SIMX: {simx}")

    target_date, _start_hms = simx_start_datetime(simx.read_text(encoding="utf-8", errors="replace"))
    inflow_dir = simx.resolve().parent.parent / "inflow"
    inflow_path = _pick_inflow(inflow_dir, target_date, boundary_sec)
    boundary_profile = read_inflow_profile(inflow_path)

    case_inputs = case_dir / "constant" / "case_inputs"
    write_profile_csv(case_inputs / "boundary_profile.csv", boundary_profile)

    manifest = {
        "boundaryForcingSec": boundary_sec,
        "boundaryInflow": str(inflow_path),
        "boundaryProfileRows": int(len(boundary_profile["z"])),
    }

    if not args.skip_forcing_tables:
        gen = SCRIPT_DIR / "generate_aoti_forcing_tables.py"
        subprocess.run(
            [
                sys.executable,
                str(gen),
                "--case",
                str(case_dir),
                "--simx",
                str(simx),
                "--fox",
                str(fox),
                "--reference-height-m",
                str(args.reference_height_m),
            ],
            check=True,
        )
        manifest["forcingTables"] = "0/air/Tambient,wambient,cloudCover"

    out = case_inputs / "forcing_refresh_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(
        f"[OK] boundary_profile from {inflow_path.name} ({boundary_sec}s) "
        f"rows={manifest['boundaryProfileRows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
