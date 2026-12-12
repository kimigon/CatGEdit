#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=f3denovo
#SBATCH --time=07-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
#SBATCH --gres=gpu:l40s:1
#
# Fig. 3 From-scratch baseline for one adsorbate (experiments/baselines/from_scratch.py, the Fig. 2 settings with 50 accepted per input):
# for each seed, generation of the 30 inputs -> validation -> UMA E_ads, two inputs at a time. Resubmitting resumes.
#   CATGEDIT_CKPT=<ckpt> sbatch -J f3dn_O experiments/baselines/submit_from_scratch_transfer.sh O [seed ...]      # seeds default 777 778 779
# then, per seed:  python experiments/baselines/from_scratch.py score runs/generated/from_scratch_transfer_s<seed> runs/reports/sun_from_scratch_transfer_s<seed>.json
set -uo pipefail
mkdir -p output
ADS=${1:?usage: sbatch experiments/baselines/submit_from_scratch_transfer.sh <ads> [seed ...]}
shift
SEEDS=${*:-777 778 779}
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${CATGEDIT_ENV:-catgedit}"
export PYTHONPATH="$PWD"
echo "[f3denovo] $ADS seeds $SEEDS on $(hostname), $(date)"
eval_cell() {
    python -u -m catgedit.validate "$1" &&
    python -u -m catgedit.evaluate_edits "$1" --fmax 0.05 --max_steps 500 --model uma-s-1p1 --device cuda
}
rc=0
for SEED in $SEEDS; do
    export DENOVO_SEED=$SEED
    OUT=runs/generated/from_scratch_transfer_s$SEED
    python -u experiments/baselines/from_scratch.py gen "$OUT" $(python experiments/baselines/from_scratch.py exp2specs "$ADS") || { rc=1; continue; }
    running=0
    for c in $(find "$OUT/$ADS" -type d -name gs_10p0__denovo | sort); do
        if (( running >= 2 )); then wait -n || rc=1; running=$((running - 1)); fi
        eval_cell "$c" > "$c/eval.log" 2>&1 &
        running=$((running + 1))
    done
    while (( running > 0 )); do wait -n || rc=1; running=$((running - 1)); done
    echo "[f3denovo] seed $SEED done $(date)"
done
exit $rc
