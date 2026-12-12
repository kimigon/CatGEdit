#!/bin/bash
# Fig. 4a acidic ORR host screen up to the per-set cluster jobs (plain bash; run with the active env):
#   stability filter (1,733 -> 1,607 -> 482) -> step0 slabs -> step1 eSEN surface-energy ranking -> step2 O*/OH* placement
#   -> the 6 host sets of input/bulk_ids_orr_set<k>.txt (700 hull bulks, balanced by config count), each then run by
#   experiments/orr_catalysts/submit_set.sh (step3/step4 UMA, window selection, CatGEdit edits, counterpart-adsorbate E_ads).
# Every precious hull bulk (700) is screened and edited; the 0.9 V dissolution filter (482) is applied when the numbers are taken.
# Needs input/bulks.pkl (OC20 bulk database, fairchem-data-oc) and MP access for orr_gn (cached in input/mp_cache/).
#   PYTHON    = env with pymatgen + mp-api                (default: python)
#   PYTHON_OC = env with fairchem-data-oc + fairchem-core 1.x (eSEN OCPCalculator; ESEN_CKPT = esen_30m_oam.pt)  (default: python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}; PYOC=${PYTHON_OC:-python}
OUT=Prescreened_structure_orr
LIST=input/bulk_ids_orr_hull0p1.txt

$PY stability_filter.py hull                           # 907 + 700 = 1,607
$PY stability_filter.py orr_gn                         # 482 hosts at 0.9 V_RHE
$PY stability_filter.py orr_gn --u 0.6 --tag sens      # loose substituent list of the edits (= experiments/orr_catalysts/substituents.txt)
$PYOC step0_enumerate_slabs.py --bulk_ids $LIST --cache_dir $OUT/slab_cache --num_workers "${NUM_WORKERS:-8}"
want=$(grep -c . $LIST)
for t in $(seq 1 "${MAX_TRY:-12}"); do                   # step1 exits after 3 consecutive CUDA failures; --resume continues
    (( $(ls $OUT/precomputed_slabs 2>/dev/null | wc -l) >= want )) && break
    $PYOC -u step1_surface_energy.py --resume --bulk_ids $LIST --slab_cache $OUT/slab_cache --output_dir $OUT || true
done
for A in O OH; do
    $PYOC -u step2_place_adsorbates.py --precomputed_dir $OUT/precomputed_slabs --adsorbate_formula $A \
        --output_dir ${A}_generated_adslabs_orr --num_workers "${NUM_WORKERS:-8}"
done
for k in 1 2 3 4 5 6; do
    for A in O OH; do
        mkdir -p ${A}_generated_adslabs_orr_set$k
        while read -r b; do cp ${A}_generated_adslabs_orr/${b}_*_$A.json ${A}_generated_adslabs_orr/${b}_*_$A.traj ${A}_generated_adslabs_orr_set$k/
        done < input/bulk_ids_orr_set$k.txt
    done
done
echo "sets ready: submit experiments/orr_catalysts/submit_set.sh with SET=1..6 (PIPE_DIR = this directory)"
