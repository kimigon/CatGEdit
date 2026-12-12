#!/bin/bash
# Fig. 2 GA baseline, rounds 2..GA_ROUNDS (default 3) for the 12 tasks x 3 lineages, then scoring (experiments/baselines/ga.py).
# Round 1 = the Fig. 2 Random batches (random_substitution.py fig2, evaluated first). Resumable: existing rounds and computed E_ads are skipped.
#   bash experiments/baselines/run_ga.sh [GA seed]      # no seed = the first GA; 2 / 3 = the repeats (runs/doped/ga_seed<s>)
# env: PYTHON (default python), EVAL_WORKERS (UMA processes, default 2)
set -euo pipefail
cd "$(dirname "$0")/../.."
export GA_SEED=${1:-${GA_SEED:-}} PYTHONPATH=$PWD
PY=${PYTHON:-python}
ROUNDS=${GA_ROUNDS:-3}
for r in $(seq 2 "$ROUNDS"); do
    $PY -u experiments/baselines/ga.py propose "$r"
    $PY -u experiments/baselines/ga.py eval
    echo "[ga] round $r done $(date)"
done
$PY -u experiments/baselines/ga.py score "$ROUNDS"
