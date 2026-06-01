#!/usr/bin/env python3
"""
Regression smoke: vegetation radiation chain — parallel VFG (H4) vs reconstruct + serial VFG (H17).
See docs/RADIATION_PARALLEL_DEBUG.md. Prints summary lines to stdout; exit 1 if any variant fails.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def patch_vf_block(path: Path, block: str, n_faces: int, feature_angle: float) -> None:
    txt = path.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(
        rf"({re.escape(block)}\s*\{{\s*nFacesInCoarsestLevel\s+)\d+(\s*;\s*featureAngle\s+)[\d.]+(\s*;)",
        re.MULTILINE | re.DOTALL,
    )
    if not pat.search(txt):
        raise RuntimeError(f"Could not find block {block!r} in viewFactorsDict")
    txt2 = pat.sub(rf"\g<1>{n_faces}\g<2>{feature_angle}\g<3>", txt, count=1)
    path.write_text(txt2, encoding="utf-8")


def parse_vfg_fatal(case: Path) -> dict:
    logp = case / "log.viewFactorsGen"
    if not logp.is_file():
        return {"found": False, "reason": "no log.viewFactorsGen"}
    txt = logp.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"agglomeration does not create[^\n]+", txt)
    if m:
        return {"found": True, "fatalLine": m.group(0).strip(), "kind": "vfg_non_manifold", "hasMPIAbort": "MPI_ABORT" in txt}
    m3 = re.search(r"FOAM FATAL ERROR:[^\n]*", txt)
    return {
        "found": bool(m3),
        "fatalLine": (m3.group(0).strip() if m3 else None),
        "kind": "vfg_other",
        "hasMPIAbort": "MPI_ABORT" in txt,
    }


def parse_fa_fatal(case: Path) -> dict:
    logp = case / "log.faceAgglomerate"
    if not logp.is_file():
        return {"found": False, "reason": "no log.faceAgglomerate"}
    txt = logp.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[\d+\]\s*\((\d+\s+\d+)\)\s+not found in table", txt)
    if m:
        return {"found": True, "fatalLine": m.group(0).strip(), "kind": "fa_table", "pair": m.group(1)}
    m2 = re.search(r"agglomeration does not create[^\n]+", txt)
    if m2:
        return {"found": True, "fatalLine": m2.group(0).strip(), "kind": "fa_non_manifold"}
    m3 = re.search(r"FOAM FATAL ERROR:", txt)
    if m3:
        return {"found": True, "fatalLine": "FOAM FATAL ERROR (see log.faceAgglomerate)", "kind": "fa_other"}
    return {"found": False, "fatalLine": None, "kind": "fa_ok"}


def run_chain(
    case: Path,
    rad_np: int,
    *,
    skip_second_fa: bool = False,
    skip_calc_lai: bool = False,
    serial_veg_vfg: bool = False,
    serial_fa: bool = False,
) -> int:
    bashrc = Path(os.environ.get("HOME", "/home/leezai")) / "OpenFOAM" / "OpenFOAM-12" / "etc" / "bashrc"
    if serial_fa:
        fa_cmd = (
            "runApplication faceAgglomerate -region vegetation\n"
            "runApplication decomposePar -region vegetation\n"
        )
    else:
        fa_cmd = (
            "runApplication decomposePar -region vegetation\n"
            f"runParallel -np {rad_np} faceAgglomerate -region vegetation\n"
            "reconstructPar -region vegetation -constant -noLagrangian -noSets > log.reconstructPar.vfdbg.pre 2>&1\n"
        )
    second_fa = (
        ""
        if skip_second_fa
        else (
            """
rm -f log.faceAgglomerate
runApplication faceAgglomerate -region vegetation
"""
            if serial_fa
            else f"""
rm -f log.faceAgglomerate
runParallel -np {rad_np} faceAgglomerate -region vegetation
"""
        )
    )
    calc_lai = "" if skip_calc_lai else "runApplication calcLAI -region air\n"
    vfg = (
        """
reconstructPar -region vegetation -latestTime -noLagrangian -noSets > log.reconstructPar.vfdbg.serialVFG 2>&1
rm -rf processor*
runApplication viewFactorsGen -region vegetation
"""
        if serial_veg_vfg
        else f"runParallel -np {rad_np} viewFactorsGen -region vegetation\n"
    )
    cmd = f"""
set +e
source '{bashrc}'
. "$WM_PROJECT_DIR/bin/tools/RunFunctions"
set -e
if [ -z "${{WM_PROJECT_DIR:-}}" ]; then echo "OpenFOAM env not loaded"; exit 1; fi
cd '{case}'
[ -f ./case_config.env ] && . ./case_config.env
export START_TIME="${{START_TIME:-25200}}"
python3 scripts/tune_radiation_decompose_np.py {rad_np} system/vegetation/decomposeParDict
python3 scripts/tune_radiation_decompose_np.py {rad_np} system/decomposeParDict
rm -rf processor*
rm -f log.decomposePar log.faceAgglomerate log.calcLAI log.viewFactorsGen
rm -f "${{START_TIME}}/vegetation/facesAgglomeration" "${{START_TIME}}/vegetation/facesAgglomeration.gz"
rm -f constant/vegetation/facesAgglomeration constant/vegetation/facesAgglomeration.gz
rm -f 0/vegetation/facesAgglomeration 0/vegetation/facesAgglomeration.gz
{fa_cmd}{calc_lai}{second_fa}
{vfg}
"""
    p = subprocess.run(["bash", "-lc", cmd], cwd=str(case))
    return int(p.returncode)


def main() -> int:
    case = Path(__file__).resolve().parent.parent
    vf = case / "system" / "vegetation" / "viewFactorsDict"
    bak = case / "system" / "vegetation" / "viewFactorsDict.debug_bak"
    dp = case / "system" / "vegetation" / "decomposeParDict"
    dp_bak = case / "system" / "vegetation" / "decomposeParDict.debug_bak"

    shutil.copy2(vf, bak)
    shutil.copy2(dp, dp_bak)

    print(f"[vf-smoke] case={case}", flush=True)

    # hid, label, rad_np, b_nf, b_ang, ground_nf, atv_nf, atv_ang, top_nf, skip2, skip_lai, serial_veg_vfg, serial_fa
    variants = [
        ("H4", "np8_parallel_vfg_baseline", 8, 800, 10.0, None, None, None, None, False, False, False, False),
        ("H17", "serial_fa_reconstruct_serial_vfg", 8, 800, 10.0, None, None, None, None, False, False, True, True),
    ]

    h17_failed = False
    for hid, label, rad_np, b_nf, b_ang, g_nf, atv_nf, atv_ang, top_nf, skip2, skip_lai, serial_vfg, serial_fa in variants:
        shutil.copy2(bak, vf)
        patch_vf_block(vf, "buildings", b_nf, b_ang)
        if g_nf is not None:
            patch_vf_block(vf, "ground", int(g_nf), 10.0)
        if atv_nf is not None and atv_ang is not None:
            patch_vf_block(vf, "air_to_vegetation", int(atv_nf), float(atv_ang))
        if top_nf is not None:
            patch_vf_block(vf, "top", int(top_nf), 10.0)
        print(
            f"[vf-smoke] {hid} {label} radNp={rad_np} serialVegVFG={serial_vfg} serialFA={serial_fa} "
            f"skipSecondFA={skip2} skipCalcLAI={skip_lai}",
            flush=True,
        )
        rc = run_chain(
            case,
            rad_np,
            skip_second_fa=skip2,
            skip_calc_lai=skip_lai,
            serial_veg_vfg=serial_vfg,
            serial_fa=serial_fa,
        )
        fa_fatal = parse_fa_fatal(case)
        fatal = parse_vfg_fatal(case)
        # H4: parallel VFG expected to fail on this case; H17: serial path must succeed (see RADIATION_PARALLEL_DEBUG.md).
        if hid == "H17" and (rc != 0 or fatal.get("found")):
            h17_failed = True
        print(
            f"[vf-smoke] {hid} result exit={rc} fa_fatal={fa_fatal.get('found')} vfg_fatal={fatal.get('found')} "
            f"vfg_line={fatal.get('fatalLine')!r}",
            flush=True,
        )
        shutil.copy2(dp_bak, dp)

    shutil.copy2(bak, vf)
    bak.unlink(missing_ok=True)
    shutil.copy2(dp_bak, dp)
    dp_bak.unlink(missing_ok=True)
    subprocess.run(["bash", "-lc", f"rm -rf '{case}/processor*'"], check=False)
    print("[vf-smoke] restored viewFactorsDict + decomposeParDict; done", flush=True)
    return 1 if h17_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
