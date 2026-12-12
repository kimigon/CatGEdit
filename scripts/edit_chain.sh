#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --job-name=editchain
#SBATCH --time=05-00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err
# Fig 4 / Fig 5 edit chain in one job: relax inputs (UMA, source E_ads) -> FlowEdit sweep + validation
# -> swap to the counterpart adsorbate (O<->OH, C<->CH3) + validation -> UMA E_ads of every tree (2 workers).
#   Fig 5: sbatch -J coke_ni111 --export=ALL,EXP=coke_ni111 scripts/edit_chain.sh              (C and CH3)
#   Fig 4: sbatch -J orr1_1_O --export=ALL,EXP=orr_set1,SHARD=1,ADS=O scripts/edit_chain.sh
#          (experiments/orr_catalysts/submit_set.sh runs this for every shard x O/OH of a set)
#   env: CATGEDIT_CKPT (required), CHAIN_STAGES (default "relax edit swap eads"), PYTHON (default python)
# Every stage resumes (relax: json exists, edit: .edit_done, swap: files exist, E_ads: per-entry e_ads); resubmit to continue.
set -uo pipefail
mkdir -p output
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then   # cluster job; local runs use the caller's env
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${CATGEDIT_ENV:-catgedit}"
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python}"
echo "Running on host: $(hostname), started at: $(date)"

CHAIN_STAGES=" ${CHAIN_STAGES:-relax edit swap eads} "
stage() { [[ "$CHAIN_STAGES" == *" $1 "* ]]; }
EXP="${EXP:?EXP=coke_ni111 | orr_set<k> (with SHARD, ADS)}"
case "$EXP" in
    coke_ni111)          # Fig 5: Ni(111) C* (E0 + 0.5) and CH3* (E0 - 0.5), 32 allowed elements
        ADS_LIST="C CH3"; NAME=coke_ni111
        IN=data/coke; OUT=runs/edited/coke_ni111; CFG=experiments/coke_resistance/configs ;;
    orr_set[1-6]) # Fig 4: one host-system shard of an ORR set, O* (1.67) or OH* (0.51)
        S="${SHARD:?SHARD=<shard of data/orr/set<k>/shards.json>}"; ADS_LIST="${ADS:?ADS=O|OH}"; NAME=${EXP}_${S}_$ADS
        IN=data/orr/${EXP#orr_}/$S; OUT=runs/edited/$EXP/$S; CFG=runs/configs/$EXP/$S ;;   # CFG: make_shard_configs.py
    *) echo "[ERROR] unknown EXP=$EXP"; exit 1 ;;
esac
DONE="$OUT/.chain_done_$NAME"
twin() { case $1 in O) echo OH;; OH) echo O;; C) echo CH3;; CH3) echo C;; esac; }   # swap counterpart
els()  { case $1 in OH) echo O,H;; CH3) echo C,H;; *) echo "$1";; esac; }           # adsorbate elements
twin_target() {   # E_ label of a swap tree = counterpart $1's config target (rel: = its input E0 + dx, '%.4f' as in edit_sweep.sh)
    "$PY" - "$CFG/$1.yaml" "$1" "$IN/$1/adsorption_energies.json" <<'PY'
import json, sys, yaml
cfg, ads, js = sys.argv[1:]
(t,) = yaml.safe_load(open(cfg))["sweep"]["target_energies_by_adsorbate"][ads]
t = str(t)
if t.startswith("rel:"):
    (r,) = json.load(open(js))["results"]          # rel: targets are used with one input per adsorbate (Fig 5)
    t = "%.4f" % (float(r["e_ads"]) + float(t[4:]))
print(t)
PY
}
TREES=""; for A in $ADS_LIST; do TREES+=" $OUT/$A $OUT/swap$(twin $A)"; done
log() { echo "[$NAME] $(date '+%F %T') $*"; }
log "EXP=$EXP IN=$IN ADS=$ADS_LIST TREES=$TREES STAGES=$CHAIN_STAGES"
: "${CATGEDIT_CKPT:?set CATGEDIT_CKPT to the CatGEdit checkpoint}"
for A in $ADS_LIST; do   # fail before holding the GPU for hours
    [[ -f $CFG/$A.yaml && -f $CATGEDIT_CKPT && -d $IN/$A ]] || { log "[ERROR] missing: $CFG/$A.yaml | $CATGEDIT_CKPT | $IN/$A"; exit 1; }
done

# 1) relax the inputs (UMA, all atoms free) -> source E_ads; n_slab/n_vac from inputs_manifest.json, n_vac refit on the relaxed slab
for A in $ADS_LIST; do
    stage relax || break
    if [[ -f $IN/$A/adsorption_energies.json ]]; then log "relax $A: json exists, skipped"; continue; fi
    EL=$(els $A)
    log "relax $A: adsorption_energy on $(ls $IN/$A/*.cif | wc -l) CIFs"
    "$PY" -u -m catgedit.adsorption_energy --cif_dir $IN/$A --ads_elements $EL --save_relaxed \
        --output_dir $IN --output_group $A --model uma-s-1p1 --device cuda > output/${NAME}_relax_$A.log 2>&1 \
        || { log "relax $A failed: output/${NAME}_relax_$A.log"; exit 1; }
    [[ -f $IN/$A/inputs_manifest.json ]] && "$PY" - $IN/$A $EL <<'PY'
import json, sys, os
from catgedit.refit_nvac import fit_n_vac
d, ads = sys.argv[1], tuple(sys.argv[2].split(","))
jp = f"{d}/adsorption_energies.json"; j = json.load(open(jp)); m = json.load(open(f"{d}/inputs_manifest.json"))
n = nf = 0
for r in j["results"]:
    k = os.path.splitext(r["cif_file"])[0]
    if k in m and "n_slab" not in r:
        r["n_slab"], r["n_vac"] = m[k]["n_slab"], m[k]["n_vac"]; n += 1
    # a relax that thickens a soft slab would push it out of the tight cell and FlowEdit would drop the input -> refit n_vac
    rel = f"{d}/relaxed_structures/adslab/{k}_adslab.cif"
    if r.get("n_slab") and os.path.exists(rel):
        new = fit_n_vac(rel, int(r["n_slab"]), int(r["n_vac"]), ads)[0]
        if new != int(r["n_vac"]):
            print(f"[refit {k}] n_vac {r['n_vac']} -> {new}"); r["n_vac"] = new; nf += 1
json.dump(j, open(jp, "w"), indent=2)
ok = sum(1 for r in j["results"] if r.get("error") is None)
print(f"[patch {d}] n_slab/n_vac added to {n}, n_vac refit {nf}; {ok}/{len(j['results'])} relaxed ok")
PY
    # FlowEdit skips inputs that fail the tight factorization; name them here (non-fatal)
    "$PY" experiments/build_edit_inputs.py --stage check --root $IN/$A > output/${NAME}_roundtrip_$A.log 2>&1 \
        && log "round-trip $A: $(tail -1 output/${NAME}_roundtrip_$A.log)" \
        || log "[WARN] round-trip $A: $(tail -1 output/${NAME}_roundtrip_$A.log) (failed inputs are not edited)"
done

# 2) edit + validation (edit_sweep.sh)
for A in $ADS_LIST; do
    stage edit || break
    log "edit $A: edit_sweep.sh $CFG/$A.yaml"
    CIF_DIR="$IN/$A/relaxed_structures/adslab" RELAX_OUTPUT_DIR="$IN" OUTPUT_BASE="$OUT/$A" \
        bash scripts/edit_sweep.sh $CFG/$A.yaml > output/${NAME}_edit_$A.log 2>&1 \
        || log "edit $A: edit_sweep.sh exited non-zero (output/${NAME}_edit_$A.log)"
    log "edit $A: done=$(find $OUT/$A -name .edit_done 2>/dev/null | wc -l), cif=$(find $OUT/$A -name '*_edited_*.cif' 2>/dev/null | wc -l)"
done

# 3) swap the adsorbate of every edited structure to its counterpart (E_ label = counterpart target) + validation
if stage swap; then
    for A in $ADS_LIST; do
        B=$(twin $A); T=swap$B
        TGT=$(twin_target $B) || { log "swap $A->$B: counterpart target lookup failed"; exit 1; }
        "$PY" -m catgedit.counterpart --src $OUT/$A --dst $OUT/$T --to $B --target "$TGT"
        "$PY" -m catgedit.validate $OUT/$T --num_workers 2 --check_ads_site > output/${NAME}_validate_$T.log 2>&1
        log "validate $T: $(grep -h 'Valid:' output/${NAME}_validate_$T.log | tail -1)"
    done
fi

# 4) UMA E_ads of all trees (all atoms free, fmax 0.05 / 500 steps), 2 workers round-robin over result dirs, then root aggregation
stage eads || { log "E_ads not in CHAIN_STAGES, skipped (no .chain_done)"; exit 0; }
mapfile -t DIRS < <(find $TREES -name structural_validity_results.json -printf '%h\n' 2>/dev/null | sort)
log "E_ads: ${#DIRS[@]} result dirs, 2 workers"
for w in 0 1; do
    (
        for i in "${!DIRS[@]}"; do
            (( i % 2 == w )) || continue
            echo "[w$w] $(date '+%T') ${DIRS[$i]}"
            "$PY" -u -m catgedit.evaluate_edits "${DIRS[$i]}" --fmax 0.05 --max_steps 500 --model uma-s-1p1 --device cuda
        done
    ) > "output/${NAME}_eads_w${w}.log" 2>&1 &
done
wait
for T in $TREES; do   # e_ads.json per tree (computed entries are skipped)
    "$PY" -u -m catgedit.evaluate_edits "$T" --fmax 0.05 --max_steps 500 --model uma-s-1p1 --device cuda \
        > "output/${NAME}_eads_root_$(basename $T).log" 2>&1
done
touch "$DONE"
log "E_ads done; finished at $(date)"
