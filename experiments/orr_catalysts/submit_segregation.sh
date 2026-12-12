#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=eseg_stab
#SBATCH --time=07-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
#SBATCH --gres=gpu:l40s:1
# Fig. 4 UMA E_seg of every ORR hit (experiments/segregation.py orr; hit list = build_eseg_hits.py), one job per group of runs.
# RUNS = '+'-joined runs of this job; TAG names its own cache files (concurrent jobs never share a JSON). Resumable.
#   sbatch -J eseg_orr_a --export=ALL,RUNS=orr_set1+orr_set2+orr_set3,TAG=orr_a experiments/orr_catalysts/submit_segregation.sh
#   sbatch -J eseg_orr_b --export=ALL,RUNS=orr_set4+orr_set5+orr_set6,TAG=orr_b experiments/orr_catalysts/submit_segregation.sh

mkdir -p output

echo "Running on host: $(hostname)"
echo "Job started at: $(date)"

cd $SLURM_SUBMIT_DIR

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CATGEDIT_ENV:-catgedit}"

RUNS="${RUNS:?RUNS=run1+run2}"; TAG="${TAG:?TAG=name}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ESEG_SITES_PARENT_JSON=runs/reports/eseg_sites_parent_stab_$TAG.json
export ESEG_BULKREF_JSON=runs/reports/eseg_bulkref_stab_$TAG.json
python -u experiments/segregation.py orr --runs "${RUNS//+/,}" > output/eseg_stab_$TAG.log 2>&1
rc=$?

echo "Job completed at: $(date) rc=$rc"
exit $rc
