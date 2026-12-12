#!/bin/bash
# Fig. 2 CatGEdit-GA (experiments/baselines/catgedit_ga.py): per round, edit (tournament draws -> CatGEdit -> dedupe until 100 per
# lineage) then validation + UMA E_ads, EVAL_PAR tasks at once; finally scoring of rounds 1..last. Resumable.
#   CATGEDIT_CKPT=<ckpt> bash experiments/baselines/run_catgedit_ga.sh [task ...]     # tasks default: all 12, e.g. Ni:O:abs NiPt:OH:abs
# env: PYTHON (default python), ROUNDS (default "2 3"), GEN_PAR (catgedit.edit processes, default 2), EVAL_PAR (default 3)
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
PY=${PYTHON:-python}
read -ra ROUND_LIST <<< "${ROUNDS:-2 3}"
CELLS=("$@")
(( ${#CELLS[@]} )) || CELLS=(all)
(( ${#CELLS[@]} == 1 )) && [[ ${CELLS[0]} == all ]] && \
    read -ra CELLS <<< "$($PY -c 'from experiments.baselines import catgedit_ga as R; print(" ".join(R.CELLS))')"
LOG=runs/edited/catgedit_ga; mkdir -p "$LOG"
for R in "${ROUND_LIST[@]}"; do
    $PY -u experiments/baselines/catgedit_ga.py edit "$R" --cells "${CELLS[@]}" || exit 1
    rc=0 running=0
    for c in "${CELLS[@]}"; do
        if (( running >= ${EVAL_PAR:-3} )); then wait -n || rc=1; running=$((running - 1)); fi
        $PY -u experiments/baselines/catgedit_ga.py eval "$R" --cells "$c" > "$LOG/eval_r${R}_${c//:/_}.log" 2>&1 &
        running=$((running + 1))
    done
    while (( running > 0 )); do wait -n || rc=1; running=$((running - 1)); done
    (( rc == 0 )) || { echo "[rbr] evaluation failed in round $R, see $LOG/eval_r${R}_*.log"; exit 1; }
    echo "[rbr] round $R done $(date)"
done
$PY -u experiments/baselines/catgedit_ga.py score --rounds "${ROUND_LIST[-1]}" --cells all
