#!/usr/bin/env bash
# 冒烟：仅测 vegetation 域 decomposePar + 并行 faceAgglomerate（可选一步 viewFactorsGen）
# 用法：在算例根目录 ./scripts/smoke_parallel_radiation.sh
# 环境变量：
#   SMOKE_RAD_NP_LIST   默认 "16 8 4 2"（从大到小试，先停于首次成功）
#   SMOKE_RAD_TRY_VFG   设为 1 时在 FA 成功后额外 runParallel viewFactorsGen（较慢）

cd "${0%/*}/.." || exit 1
set -e

[ -z "$WM_PROJECT_DIR" ] && source "${HOME}/OpenFOAM/OpenFOAM-12/etc/bashrc"
. "$WM_PROJECT_DIR/bin/tools/RunFunctions"

if [ -f ./case_config.env ]; then
    . ./case_config.env
fi

NP_LIST="${SMOKE_RAD_NP_LIST:-16 8 4 2}"
LOG=log.smoke_parallel_radiation
: > "$LOG"

echo "smoke_parallel_radiation: NP_LIST=$NP_LIST try_vfg=${SMOKE_RAD_TRY_VFG:-0}" | tee -a "$LOG"

if [ ! -f constant/vegetation/polyMesh/owner.gz ] && [ ! -f constant/vegetation/polyMesh/owner ]; then
    echo "ERROR: constant/vegetation/polyMesh missing — run Allprepare first" | tee -a "$LOG"
    exit 1
fi

VEG_DECOMPOSE_DICT="system/vegetation/decomposeParDict"
TOP_DECOMPOSE_DICT="system/decomposeParDict"
cp -f "$VEG_DECOMPOSE_DICT" "${VEG_DECOMPOSE_DICT}.smoke_bak"
cp -f "$TOP_DECOMPOSE_DICT" "${TOP_DECOMPOSE_DICT}.smoke_bak"

restore_dict() {
    cp -f "${VEG_DECOMPOSE_DICT}.smoke_bak" "$VEG_DECOMPOSE_DICT"
    cp -f "${TOP_DECOMPOSE_DICT}.smoke_bak" "$TOP_DECOMPOSE_DICT"
}

fa_ok=0
fa_np=""
trap restore_dict EXIT

for np in $NP_LIST; do
    echo "--- try np=$np ---" | tee -a "$LOG"
    python3 scripts/tune_radiation_decompose_np.py "$np" "$VEG_DECOMPOSE_DICT" >> "$LOG" 2>&1
    python3 scripts/tune_radiation_decompose_np.py "$np" "$TOP_DECOMPOSE_DICT" >> "$LOG" 2>&1
    rm -rf processor*
    rm -f log.decomposePar log.decomposePar.vegetation log.faceAgglomerate log.viewFactorsGen
    rm -f "${START_TIME}/vegetation/facesAgglomeration" "${START_TIME}/vegetation/facesAgglomeration.gz"
    rm -f constant/vegetation/facesAgglomeration constant/vegetation/facesAgglomeration.gz
    rm -f 0/vegetation/facesAgglomeration 0/vegetation/facesAgglomeration.gz

    if ! runApplication decomposePar -region vegetation >> "$LOG" 2>&1; then
        echo "decomposePar_fail np=$np" | tee -a "$LOG"
        continue
    fi

    set +e
    runParallel -np "$np" faceAgglomerate -region vegetation >> "$LOG" 2>&1
    rc=$?
    set -e
    echo "faceAgglomerate_parallel rc=$rc np=$np" | tee -a "$LOG"

    if [ "$rc" -eq 0 ]; then
        fa_ok=1
        fa_np=$np
        if [ -f processor0/constant/vegetation/finalAgglom ] || [ -f processor0/constant/vegetation/finalAgglom.gz ]; then
            echo "processor0 finalAgglom: yes" | tee -a "$LOG"
        else
            echo "processor0 finalAgglom: MISSING" | tee -a "$LOG"
        fi

        if [ "${SMOKE_RAD_TRY_VFG:-0}" = "1" ]; then
            set +e
            runParallel -np "$np" viewFactorsGen -region vegetation >> "$LOG" 2>&1
            vrc=$?
            set -e
            echo "viewFactorsGen_parallel rc=$vrc" | tee -a "$LOG"
        fi
        break
    fi
done

restore_dict
trap - EXIT
rm -f "${VEG_DECOMPOSE_DICT}.smoke_bak" "${TOP_DECOMPOSE_DICT}.smoke_bak"
rm -rf processor*

if [ "$fa_ok" -eq 1 ]; then
    echo "SMOKE_RESULT: parallel_faceAgglomerate_OK np=$fa_np" | tee -a "$LOG"
    exit 0
fi

echo "SMOKE_RESULT: parallel_faceAgglomerate_FAIL all_np_in_list" | tee -a "$LOG"
exit 1
