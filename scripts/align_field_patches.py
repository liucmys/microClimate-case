#!/usr/bin/env python3
"""Align OpenFOAM field boundaryField patches to match mesh boundary.

Two modes:
  --field PATH --boundary PATH   Fix single field file against mesh boundary
  --case DIR --start-time T      Fix all fields in 0/* and T/* for all regions
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def read_boundary_patches(boundary_path: Path) -> dict[str, str]:
    """Return dict: patch_name -> patch_type from polyMesh/boundary."""
    if not boundary_path.exists():
        return {}
    txt = boundary_path.read_text(encoding="utf-8", errors="ignore")
    info: dict[str, str] = {}
    for pm in re.finditer(r"^\s*([A-Za-z_]\w*)\s*\n\s*\{", txt, flags=re.M):
        name = pm.group(1)
        if name == "FoamFile":
            continue
        p0 = txt.find("{", pm.start())
        depth = 0
        p1 = None
        for i in range(p0, len(txt)):
            if txt[i] == "{":
                depth += 1
            elif txt[i] == "}":
                depth -= 1
                if depth == 0:
                    p1 = i
                    break
        block = txt[pm.start():p1 + 1] if p1 else ""
        mtype = re.search(r"type\s+([A-Za-z_]\w*)\s*;", block)
        info[name] = mtype.group(1) if mtype else "patch"
    return info


def fix_field_file(field_path: Path, mesh_patches: dict[str, str], *, quiet: bool = False) -> bool:
    """Align a single field file's boundaryField with mesh patches.  Returns True if changed."""
    if not field_path.exists():
        return False
    # Skip large volScalarField dumps (>1MB)
    if field_path.stat().st_size > 1_000_000:
        return False

    txt = field_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"boundaryField\s*\{", txt)
    if not m:
        return False

    start = m.start()
    brace_start = txt.find("{", m.start())
    depth = 0
    end = None
    for i in range(brace_start, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        return False

    body = txt[brace_start + 1:end]
    entries: dict[str, tuple[str, str]] = {}
    for pm in re.finditer(r"(\s*)([A-Za-z_]\w*)\s*\n\s*\{", body):
        name = pm.group(2)
        indent = pm.group(1)
        p0 = body.find("{", pm.start())
        depth2 = 0
        p1 = None
        for j in range(p0, len(body)):
            if body[j] == "{":
                depth2 += 1
            elif body[j] == "}":
                depth2 -= 1
                if depth2 == 0:
                    p1 = j
                    break
        if p1 is not None:
            entries[name] = (indent, body[pm.start():p1 + 1])

    out_lines = ["boundaryField", "{"]
    changed = False
    for pname in sorted(mesh_patches.keys()):
        mesh_type = mesh_patches[pname]
        if pname in entries:
            indent, block = entries[pname]
            fld_type = re.search(r"type\s+([A-Za-z_]\w*)\s*;", block)
            fld_type_name = fld_type.group(1) if fld_type else ""
            if fld_type_name in ("mapped", "mappedFixedValue") and mesh_type != "mappedWall":
                if not quiet:
                    print(f"    WARNING: {field_path}: patch {pname} type={fld_type_name} mesh={mesh_type} -> zeroGradient")
                out_lines.append(f"    {pname}")
                out_lines.append("    {")
                out_lines.append("        type            zeroGradient;")
                out_lines.append("    }")
                changed = True
            else:
                out_lines.append(indent + block.rstrip())
        else:
            out_lines.append(f"    {pname}")
            out_lines.append("    {")
            out_lines.append("        type            zeroGradient;")
            out_lines.append("    }")
            changed = True
    out_lines.append("}")

    if not changed:
        return False

    new_txt = txt[:start] + "\n".join(out_lines) + txt[end + 1:]
    field_path.write_text(new_txt, encoding="utf-8")
    return True


def fix_lad_field(lad_path: Path, boundary_path: Path) -> bool:
    """Fix LAD boundaryField: add missing patches as fixedValue uniform 0."""
    if not lad_path.exists() or not boundary_path.exists():
        return False

    mesh_names = list(read_boundary_patches(boundary_path).keys())
    if not mesh_names:
        return False

    txt = lad_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"boundaryField\s*\{", txt)
    if not m:
        return False

    start = m.start()
    brace_start = txt.find("{", m.start())
    depth = 0
    end = None
    for i in range(brace_start, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        return False

    body = txt[brace_start + 1:end]
    entries: dict[str, str] = {}
    for pm in re.finditer(r"(\s*)([A-Za-z_]\w*)\s*\n\s*\{", body):
        name = pm.group(2)
        indent = pm.group(1)
        p0 = body.find("{", pm.start())
        depth2 = 0
        p1 = None
        for j in range(p0, len(body)):
            if body[j] == "{":
                depth2 += 1
            elif body[j] == "}":
                depth2 -= 1
                if depth2 == 0:
                    p1 = j
                    break
        if p1 is not None:
            entries[name] = indent + body[pm.start():p1 + 1]

    out = ["boundaryField", "{"]
    changed = False
    for p in mesh_names:
        if p in entries:
            out.append(entries[p].rstrip())
        else:
            out.extend([
                f"    {p}",
                "    {",
                "        type            fixedValue;",
                "        value           uniform 0;",
                "    }",
            ])
            changed = True
    out.append("}")

    if not changed:
        return False

    new_txt = txt[:start] + "\n".join(out) + txt[end + 1:]
    lad_path.write_text(new_txt, encoding="utf-8")
    return True


def fix_all_regions(case_dir: Path, start_time: str) -> int:
    """Align fields for all regions in 0/ and start_time/ directories."""
    fixed = 0
    for region in ["air", "buildings", "ground", "vegetation"]:
        boundary = case_dir / f"constant/{region}/polyMesh/boundary"
        patches = read_boundary_patches(boundary)
        if not patches:
            print(f"  WARNING: no mesh patches found for {region}")
            continue
        print(f"  {region}: {len(patches)} patches")
        for time_dir in [case_dir / "0", case_dir / start_time]:
            region_dir = time_dir / region
            if not region_dir.is_dir():
                continue
            for fp in region_dir.iterdir():
                if fp.is_file() and not fp.name.startswith("."):
                    if fix_field_file(fp, patches, quiet=True):
                        fixed += 1
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", type=Path, help="Single field file to fix")
    ap.add_argument("--boundary", type=Path, help="polyMesh/boundary file for mesh patches")
    ap.add_argument("--lad", action="store_true", help="Use LAD-specific fix (fixedValue uniform 0 for missing)")
    ap.add_argument("--case", type=Path, help="Case directory (for --fix-all mode)")
    ap.add_argument("--start-time", type=str, default="25200", help="Start time directory name")
    ap.add_argument("--fix-all", action="store_true", help="Fix all fields for all regions in 0/ and start-time/")
    args = ap.parse_args()

    if args.fix_all and args.case:
        n = fix_all_regions(args.case.resolve(), args.start_time)
        print(f"  Fixed {n} field(s)")
        return 0

    if args.field and args.boundary:
        patches = read_boundary_patches(args.boundary)
        if args.lad:
            fix_lad_field(args.field, args.boundary)
        else:
            fix_field_file(args.field, patches)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
