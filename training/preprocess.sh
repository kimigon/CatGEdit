#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=catflow_preprocess
#SBATCH --time=02-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err

# OC20 IS2RES LMDB -> CatFlow dataset.lmdb (upstream CatFlow preprocessing, CPU only):
# extract_metadata.py writes metadata/${SPLIT}_metadata.csv, processing.py writes
# processing_results/${SPLIT}/dataset.lmdb. Output feeds finetune.sh (DATA_ROOT).
#   RAW_LMDB_PATH=<OC20 LMDB file or dir> SPLIT=train sbatch training/preprocess.sh

set -euo pipefail
mkdir -p output metadata processing_results
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CATGEDIT_ENV:-catgedit}"
export PYTHONPATH="$PWD:$PWD/scripts/data_processing:${PYTHONPATH:-}"

: "${RAW_LMDB_PATH:?set RAW_LMDB_PATH to an OC20 LMDB file or directory}"
SPLIT="${SPLIT:-train}"
MAPPING_PATH="${MAPPING_PATH:-}"
START="${START:-0}"
END="${END:-}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SAVE_EVERY="${SAVE_EVERY:-10000}"
CHUNKSIZE="${CHUNKSIZE:-100}"
echo "RAW_LMDB_PATH=$RAW_LMDB_PATH SPLIT=$SPLIT NUM_WORKERS=$NUM_WORKERS"

python -u scripts/data_processing/extract_metadata.py \
    --lmdb-path "$RAW_LMDB_PATH" \
    --output-csv "metadata/${SPLIT}_metadata.csv" \
    --start "$START" \
    --num-workers "$NUM_WORKERS" \
    --save-every "$SAVE_EVERY" \
    ${MAPPING_PATH:+--mapping-path "$MAPPING_PATH"} \
    ${END:+--end "$END"}

python -u scripts/data_processing/processing.py \
    --split "$SPLIT" \
    --start "$START" \
    --num-workers "$NUM_WORKERS" \
    --chunksize "$CHUNKSIZE" \
    ${END:+--end "$END"}

echo "Processed LMDB: processing_results/${SPLIT}/dataset.lmdb"
