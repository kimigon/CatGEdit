#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=catgedit_finetune
#SBATCH --time=07-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err

# Paper fine-tune end to end (Methods: CatFlow fine-tuning): OC20 IS2RES restricted to
# O/OH/H/CH3/C/NNH/N on OC20 classes 0+1 (intermetallics + metalloids), 48,897 train.
#   1. subset LMDBs (train / val_id / test_id; test gets ref_ads_pos backfilled)
#   2. primitive-slab atom-count histogram (dng sampling only)
#   3. fine-tune via finetune_conditioned.sh, energy stats from the train report
#
#   DATA_ROOT=<dir with dataset/{train,val_id,test_id}/dataset.lmdb + oc20_data_mapping.pkl> \
#   INIT_FROM_CHECKPOINT=<430M base dng_model.ckpt> sbatch training/finetune.sh

set -euo pipefail
mkdir -p output
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CATGEDIT_ENV:-catgedit}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

: "${DATA_ROOT:?set DATA_ROOT}"
PAPER_ADS='[[8],[1,8],[1],[1,1,1,6],[6],[1,7,7],[7]]'   # O OH H CH3 C NNH N
ALLOWED_SUBSET="${ALLOWED_SUBSET:-$PAPER_ADS}"
CLASSES="${CLASSES:-0,1}"
declare -A EXPECT=()
if [[ "$ALLOWED_SUBSET" == "$PAPER_ADS" && "$CLASSES" == "0,1" ]]; then
    TAG="${TAG:-ohmn_metal}"                       # = the histogram file name the paper checkpoint stores
    EXPECT=([train]=48897 [val]=2615 [test]=2610)   # paper subset sizes (tripwire)
fi
: "${TAG:?non-paper ALLOWED_SUBSET/CLASSES need an explicit TAG}"
OUT_DIR="${OUT_DIR:-$DATA_ROOT/dataset/$TAG}"
HIST="${HIST:-primitive_atom_distribution_${TAG}.json}"   # project root
export EXP_NAME="${EXP_NAME:-${TAG}_conditioned}"
export RUN_DIR="${RUN_DIR:-ckpts/$EXP_NAME}"
echo "TAG=$TAG CLASSES=$CLASSES ALLOWED_SUBSET=$ALLOWED_SUBSET OUT_DIR=$OUT_DIR RUN_DIR=$RUN_DIR"

# 1. subset LMDBs
for pair in "train:train" "val_id:val" "test_id:test"; do
    src="${pair%%:*}"; dst="${pair##*:}"
    if [ -f "$OUT_DIR/$dst/dataset.lmdb" ]; then
        echo "=== [1/3] reusing $OUT_DIR/$dst/dataset.lmdb"
        continue
    fi
    echo "=== [1/3] subsetting $src -> $OUT_DIR/$dst"
    python -u training/subset_lmdb_by_class.py \
        --src "$DATA_ROOT/dataset/$src/dataset.lmdb" \
        --out "$OUT_DIR/$dst/dataset.lmdb" \
        --mapping "$DATA_ROOT/oc20_data_mapping.pkl" \
        --ref_lmdb "$DATA_ROOT/dataset/train/dataset.lmdb" \
        --allowed "$ALLOWED_SUBSET" \
        --classes "$CLASSES" \
        ${EXPECT[$dst]:+--expect "${EXPECT[$dst]}"}
done

# 2. histogram
if [ ! -f "$HIST" ]; then
    echo "=== [2/3] atom-count histogram -> $HIST"
    python -u training/build_atom_histogram.py "$OUT_DIR/train/dataset.lmdb" --out "$HIST"
else
    echo "=== [2/3] reusing $HIST"
fi

# 3. fine-tune
export TRAIN_LMDB_PATH="$OUT_DIR/train/dataset.lmdb"
export VAL_LMDB_PATH="$OUT_DIR/val/dataset.lmdb"
_REPORT="$OUT_DIR/train/dataset.lmdb.report.json"
if [[ -z "${ENERGY_MEAN:-}" || -z "${ENERGY_STD:-}" ]]; then
    read -r _EM _ES < <(python -c "
import json,sys; d=json.load(open(sys.argv[1])); print(d['energy_mean'], d['energy_std'])" "$_REPORT")
    export ENERGY_MEAN="${ENERGY_MEAN:-$_EM}"
    export ENERGY_STD="${ENERGY_STD:-$_ES}"
fi
export EXTRA_HYDRA="${EXTRA_HYDRA:-} model.validation_args.n_prim_slab_atoms_histogram_path=$HIST data.test_lmdb_path=$OUT_DIR/test/dataset.lmdb"
echo "=== [3/3] fine-tuning -> $RUN_DIR"
bash training/finetune_conditioned.sh

echo "Job completed at: $(date)"
