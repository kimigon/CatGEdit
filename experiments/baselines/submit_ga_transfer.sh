#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=f3ga
#SBATCH --time=07-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
#SBATCH --gres=gpu:l40s:1
#
# Fig. 3 GA baseline, one adsorbate per job: rounds 2..3 of experiments/baselines/ga_transfer.py (propose on CPU, then UMA evaluation).
# Round 1 = the Fig. 3 Random batches (random_substitution.py fig3, evaluated first). Resubmitting resumes. Score afterwards:
#   python experiments/baselines/ga_transfer.py score
#   sbatch -J f3ga_O experiments/baselines/submit_ga_transfer.sh O        # O | OH | C | CH3
set -euo pipefail
mkdir -p output
ADS=${1:?usage: sbatch experiments/baselines/submit_ga_transfer.sh <O|OH|C|CH3>}
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${CATGEDIT_ENV:-catgedit}"
export PYTHONPATH="$PWD" EVAL_WORKERS=2
echo "[f3ga] $ADS on $(hostname), $(date)"
for r in 2 3; do
    python -u experiments/baselines/ga_transfer.py propose "$ADS" "$r"
    python -u experiments/baselines/ga_transfer.py eval "$ADS"
    echo "[f3ga] $ADS round $r done $(date)"
done
