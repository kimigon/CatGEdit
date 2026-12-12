#!/bin/bash
# Fig. 2 From-scratch baseline for one seed (experiments/baselines/from_scratch.py): generation (GPU) -> validation -> UMA E_ads
# (uma-s-1p1, fmax 0.05, 500 steps) -> hit scoring. Resumable (tasks with a manifest and computed E_ads are skipped).
#   CATGEDIT_CKPT=<ckpt> bash experiments/baselines/run_from_scratch.sh 777      # 777 | 778 | 779
# -> runs/generated/from_scratch_benchmark_s<seed>/, runs/reports/sun_from_scratch_benchmark_s<seed>.json
# env: PYTHON (default python), DENOVO_EVAL_PAR (tasks evaluated at once, default 4)
set -uo pipefail
cd "$(dirname "$0")/../.."
S=${1:?usage: $0 <seed 777|778|779>}
export DENOVO_SEED=$S PYTHONPATH=$PWD
PY=${PYTHON:-python}
OUT=runs/generated/from_scratch_benchmark_s$S
CELLS="Cu:O Ni:O Cu:OH Ni:OH Ni:CH3 Ni:C NiPt:O NiCu:O NiPt:OH NiCu:OH NiPt:CH3 NiPt:C"
$PY -u experiments/baselines/from_scratch.py gen $OUT $CELLS || exit 1
eval_cell() {
    $PY -u -m catgedit.validate "$1" &&
    $PY -u -m catgedit.evaluate_edits "$1" --fmax 0.05 --max_steps 500 --model uma-s-1p1 --device cuda
}
rc=0 running=0
for c in $OUT/*/gs_10p0__denovo; do
    if (( running >= ${DENOVO_EVAL_PAR:-4} )); then wait -n || rc=1; running=$((running - 1)); fi
    eval_cell "$c" > "$OUT/$(basename "$(dirname "$c")")_eval.log" 2>&1 &
    running=$((running + 1))
done
while (( running > 0 )); do wait -n || rc=1; running=$((running - 1)); done
(( rc == 0 )) || { echo "[from_scratch] evaluation failed, see $OUT/*_eval.log"; exit 1; }
$PY experiments/baselines/from_scratch.py score $OUT runs/reports/sun_from_scratch_benchmark_s$S.json
