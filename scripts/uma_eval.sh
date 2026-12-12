#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=uma_eval
#SBATCH --time=02-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
#SBATCH --gres=gpu:l40s:1
#
# UMA evaluation of baseline structures (Random, GA, CatGEdit+Random) on one GPU: runs `python -u <script> <args>`.
# The doped CIFs are built on CPU first (e.g. random_substitution.py build fig3); evaluate_edits skips computed structures, so
# resubmitting the same command resumes.
#   sbatch -J rnd_f3_O scripts/uma_eval.sh experiments/baselines/random_substitution.py eval fig3 O
#   sbatch -J f2_matched scripts/uma_eval.sh experiments/baselines/random_matched.py eval
set -uo pipefail
mkdir -p output
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${CATGEDIT_ENV:-catgedit}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" EVAL_WORKERS=${EVAL_WORKERS:-2}
echo "[uma_eval] $(hostname) $(date): $*"
python -u "$@"
rc=$?
echo "[uma_eval] finished $(date) (exit $rc)"
exit $rc
