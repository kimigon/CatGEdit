#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=orr_set
#SBATCH --time=07-00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
# Fig 4 ORR screen + edits for one host set k (screening/input/bulk_ids_orr_set<k>.txt, prepared by
# screening/run_screen.sh): 1) step3 UMA O*/OH* relax  2) step4 per-surface E_ads
# 3) hosts in both windows -> edit inputs + per-shard configs (substituents Ag Au Ir Os Pd Pt Rh + host)
# 4) edit chain per shard x O/OH (edit_chain.sh EXP=orr_set<k>). Every step resumes.
#   sbatch -J orr_set1 --export=ALL,SET=1 experiments/orr_catalysts/submit_set.sh        (SET=1..6; env CATGEDIT_CKPT, PIPE_DIR, PYTHON)
mkdir -p output
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then   # cluster job; local runs use the caller's env
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${CATGEDIT_ENV:-catgedit}"
fi
echo "Running on host: $(hostname), started at: $(date)"
SET="${SET:?SET=1..6}"
PY="${PYTHON:-python}"
export PIPE_DIR="${PIPE_DIR:-screening}" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PIPE=$PIPE_DIR
EXP=orr_set$SET
ST=runs/.orr_set_state; mkdir -p $ST
log() { echo "[orr_set$SET] $(date '+%F %T') $*"; }

# 1) step3 O, OH (uma-s-1p1 oc20, fmax 0.03 / 200 steps; step3_uma_relax.py resumes from --output_json)
for A in O OH; do
    [[ -f $ST/set${SET}_step3_$A.done ]] && continue
    log "step3 $A: $(ls $PIPE/${A}_generated_adslabs_orr_set$SET/*.json | wc -l) slabs"
    (cd $PIPE && "$PY" -u step3_uma_relax.py --base_dir ${A}_generated_adslabs_orr_set$SET --ads_symbol $A --model uma-s-1p1 \
        --task_name oc20 --device cuda --fmax 0.03 --max_steps 200 --output_json results/step3_${A}_orr_set${SET}_results.json \
        --save_relaxed results/step3_${A}_orr_set${SET}_relaxed) > output/orr_set${SET}_step3_$A.log 2>&1 \
        || { log "step3 $A failed (output/orr_set${SET}_step3_$A.log)"; exit 1; }
    touch $ST/set${SET}_step3_$A.done
done

# 2) step4 O, OH: strongest-binding configuration per surface
for A in O OH; do
    (cd $PIPE && "$PY" step4_adsorption_energy.py -a $A -i results/step3_${A}_orr_set${SET}_results.json \
        --bulk_ids input/bulk_ids_orr_set$SET.txt) > output/orr_set${SET}_step4_$A.log 2>&1 \
        || { log "step4 $A failed"; exit 1; }
    log "step4 $A: $(($(wc -l < $PIPE/results/step3_${A}_orr_set${SET}_results_per_surface_best_ads.csv) - 1)) surfaces"
done

# 3) inputs + per-shard configs, once (build_edit_inputs replaces the input dir, so never rebuild after the relax started)
if [[ ! -f $ST/set${SET}_inputs.done ]]; then
    "$PY" experiments/build_edit_inputs.py --stage orr --out orr/set$SET --bulk_ids $PIPE/input/bulk_ids_orr_set$SET.txt \
        --include_hits --pipe_tag _orr_set$SET > output/orr_set${SET}_inputs.log 2>&1 || { log "inputs failed"; exit 1; }
    "$PY" experiments/orr_catalysts/make_shard_configs.py --exp $EXP --ads O OH --subs experiments/orr_catalysts/substituents.txt \
        >> output/orr_set${SET}_inputs.log 2>&1 || { log "configs failed"; exit 1; }
    touch $ST/set${SET}_inputs.done
fi
log "inputs: $(grep '^\[orr\]' output/orr_set${SET}_inputs.log | tr '\n' ' ')"

# 4) edit chain per shard and adsorbate (relax -> edit -> swap -> E_ads)
read -ra SHARD_LIST <<< "$("$PY" -c "import json; print(' '.join(json.load(open('data/orr/set$SET/shards.json'))))")"
log "chain: ${#SHARD_LIST[@]} shards"
unset CHAIN_STAGES ELEM_RESTRICT ELEM_BIAS_SET   # the shard configs decide
rc=0
for S in "${SHARD_LIST[@]}"; do
    for A in O OH; do
        log "shard $S $A start"
        EXP=$EXP SHARD=$S ADS=$A bash scripts/edit_chain.sh || { log "shard $S $A failed"; rc=1; }
    done
done
echo "Job completed at: $(date) rc=$rc"
exit $rc
