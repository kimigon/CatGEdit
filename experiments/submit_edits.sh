#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=catgedit_edits
#SBATCH --time=03-00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
# Fig 2 / Fig 3 CatGEdit edits + evaluation: one experiment id per job; its configs run in turn for every seed.
#   sbatch -J fig2 experiments/submit_edits.sh benchmark_grid     (from the repo root)
#   Fig 2: benchmark_grid (10 grid cells), benchmark_ni_ch3 (Ni-CH3), benchmark_nipt_o (NiPt-O)
#   Fig 3: transfer_{O,OH,H,C,CH3,N,NNH}
#   env: CATGEDIT_CKPT (required), SEEDS (default "777 778 779"), CFGS_ONLY="ni111_O cu111_OH" (run only these configs)
# Output: Fig 2 runs/edited/<id>[_s<seed>]/<config>/ (no suffix for seed 777), Fig 3 runs/edited/transfer/<ads>_s<seed>/
set -uo pipefail
mkdir -p output
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then   # cluster job; local runs use the caller's env
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${CATGEDIT_ENV:-catgedit}"
fi

ID=${1:?usage: submit_edits.sh <experiment id>}
B=experiments/editing_benchmark/configs
case "$ID" in
    benchmark_grid)
        CFGS=($B/ni111_O $B/ni111_OH $B/ni111_C $B/cu111_O $B/cu111_OH
              $B/nipt111_OH $B/nipt111_C $B/nipt111_CH3 $B/nicu111_O $B/nicu111_OH) ;;
    benchmark_ni_ch3) CFGS=($B/ni111_CH3) ;;
    benchmark_nipt_o) CFGS=($B/nipt111_O_top13_1p67) ;;
    transfer_*) CFGS=("experiments/adsorbate_transfer/configs/${ID#transfer_}") ;;
    *) echo "[ERROR] unknown experiment id: $ID" >&2; exit 2 ;;
esac
if [[ -n "${CFGS_ONLY:-}" ]]; then
    ALL=("${CFGS[@]}"); CFGS=()
    for c in "${ALL[@]}"; do [[ " $CFGS_ONLY " == *" ${c##*/} "* ]] && CFGS+=("$c"); done
fi
: "${CATGEDIT_CKPT:?set CATGEDIT_CKPT to the CatGEdit checkpoint}"
[[ -f "$CATGEDIT_CKPT" ]] || { echo "[ERROR] missing checkpoint $CATGEDIT_CKPT" >&2; exit 2; }
for c in "${CFGS[@]}"; do
    [[ -f "$c.yaml" ]] || { echo "[ERROR] missing config $c.yaml" >&2; exit 2; }
done

FAILED=()
for SEED in ${SEEDS:-777 778 779}; do
    for c in "${CFGS[@]}"; do
        if [[ "$ID" == transfer_* ]]; then OUT="runs/edited/transfer/${c##*/}_s$SEED"
        else OUT="runs/edited/$ID$([[ $SEED == 777 ]] || echo "_s$SEED")/${c##*/}"; fi
        echo "[$(date '+%F %T')] START $c seed $SEED -> $OUT"
        EDIT_SEED=$SEED OUTPUT_BASE=$OUT bash scripts/edit_sweep.sh "$c.yaml" \
            || { echo "[WARN] $c seed $SEED failed; continuing" >&2; FAILED+=("$c/s$SEED"); }
    done
done
(( ${#FAILED[@]} == 0 )) || { echo "[$ID] failed: ${FAILED[*]}"; exit 1; }
echo "[$ID] done: ${#CFGS[@]} config(s) x seeds ${SEEDS:-777 778 779}"
