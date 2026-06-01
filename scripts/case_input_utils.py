#!/usr/bin/env python3
"""Helpers for case-local runtime inputs and optional offline reference env files."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _expand_shell_vars(value: str, env: Dict[str, str]) -> str:
    pattern = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")

    current = value
    while True:
        updated = pattern.sub(
            lambda match: env.get(
                match.group(1) or match.group(2),
                os.environ.get(match.group(1) or match.group(2), match.group(0)),
            ),
            current,
        )
        if updated == current:
            return updated
        current = updated


def load_export_env_file(path: Path, base_env: Dict[str, str] | None = None) -> Dict[str, str]:
    env: Dict[str, str] = dict(base_env or {})
    if not path.exists():
        return env

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line.startswith("export "):
            continue
        key, raw_value = line[len("export "):].split("=", 1)
        env[key.strip()] = _expand_shell_vars(_strip_quotes(raw_value), env)
    return env


def load_case_and_reference_env(case_dir: Path) -> Dict[str, str]:
    env = {"FOAM_CASE": str(case_dir.resolve())}
    env = load_export_env_file(case_dir / "case_config.env", env)
    env = load_export_env_file(case_dir / "reference_sources.env", env)
    return env


def parse_blockmesh_bounds(block_mesh_dict: Path) -> dict[str, float]:
    text = block_mesh_dict.read_text(encoding="utf-8", errors="replace")
    out: dict[str, float] = {}
    for key in ("xMin", "xMax", "yMin", "yMax", "zMin", "zMax"):
        match = re.search(rf"\b{re.escape(key)}\s+([-\d.eE+]+)\s*;", text)
        if not match:
            raise ValueError(f"Cannot parse {key} from {block_mesh_dict}")
        out[key] = float(match.group(1))
    return out


def read_profile_csv(path: Path) -> dict[str, np.ndarray]:
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["z_m", "u_ms", "v_ms", "t_k", "q_kgkg"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path} must have columns {expected}, got {reader.fieldnames}")
        for row in reader:
            rows.append([float(row[key]) for key in expected])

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


def write_profile_csv(path: Path, profile: dict[str, Iterable[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["z_m", "u_ms", "v_ms", "t_k", "q_kgkg"])
        for z, u, v, t_k, q in zip(
            profile["z"],
            profile["u"],
            profile["v"],
            profile["t_k"],
            profile["q"],
        ):
            writer.writerow(
                [
                    f"{float(z):.6f}",
                    f"{float(u):.6f}",
                    f"{float(v):.6f}",
                    f"{float(t_k):.6f}",
                    f"{float(q):.9f}",
                ]
            )


def write_anomaly_csv(path: Path, rows: Iterable[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ix", "iy", "z_m", "du_ms", "dv_ms", "dT_k", "dq_kgkg"])
        for row in rows:
            writer.writerow(
                [
                    int(row["ix"]),
                    int(row["iy"]),
                    f"{float(row['z_m']):.6f}",
                    f"{float(row['du_ms']):.6f}",
                    f"{float(row['dv_ms']):.6f}",
                    f"{float(row['dT_k']):.6f}",
                    f"{float(row['dq_kgkg']):.9f}",
                ]
            )


def load_anomaly_rows(path: Path) -> List[dict[str, float]]:
    rows: List[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["ix", "iy", "z_m", "du_ms", "dv_ms", "dT_k", "dq_kgkg"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path} must have columns {expected}, got {reader.fieldnames}")
        for row in reader:
            rows.append(
                {
                    "ix": int(row["ix"]),
                    "iy": int(row["iy"]),
                    "z_m": float(row["z_m"]),
                    "du_ms": float(row["du_ms"]),
                    "dv_ms": float(row["dv_ms"]),
                    "dT_k": float(row["dT_k"]),
                    "dq_kgkg": float(row["dq_kgkg"]),
                }
            )
    return rows


def load_canopy_model(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_canopy_model(path: Path, model: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def load_canopy_layout(path: Path) -> List[dict[str, float | str]]:
    rows: List[dict[str, float | str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["x_m", "y_m", "z0_m", "z1_m", "lad", "tag"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path} must have columns {expected}, got {reader.fieldnames}")
        for row in reader:
            rows.append(
                {
                    "x_m": float(row["x_m"]),
                    "y_m": float(row["y_m"]),
                    "z0_m": float(row["z0_m"]),
                    "z1_m": float(row["z1_m"]),
                    "lad": float(row["lad"]),
                    "tag": row["tag"].strip(),
                }
            )
    return rows


def write_canopy_layout(path: Path, rows: Iterable[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x_m", "y_m", "z0_m", "z1_m", "lad", "tag"])
        for row in rows:
            writer.writerow(
                [
                    f"{float(row['x_m']):.6f}",
                    f"{float(row['y_m']):.6f}",
                    f"{float(row['z0_m']):.6f}",
                    f"{float(row['z1_m']):.6f}",
                    f"{float(row['lad']):.6f}",
                    str(row["tag"]),
                ]
            )


def write_scalar_time_table(path: Path, rows: Iterable[tuple[int, float]], fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["("]
    for time_value, scalar in rows:
        lines.append(f"( {int(time_value)} {fmt.format(float(scalar))} )")
    lines.append(");")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
