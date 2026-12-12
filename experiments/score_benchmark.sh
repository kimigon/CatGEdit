#!/bin/bash
# Hit scoring of every Fig. 2 / Fig. 3 arm (catgedit/scoring.py: converged, |E_ads - target| <= 0.3 eV, adsorbate not buried,
# slab connected), then the small CSVs in results/ and the paper numbers. CPU only; needs the evaluated runs under
# runs/edited, runs/doped and runs/generated (see the README for the commands that produce them).
#   bash experiments/score_benchmark.sh [fig2] [fig3]        # default: both, then export + aggregate
# env: PYTHON (default python)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
PY=${PYTHON:-python}
STAGES=("$@"); (( ${#STAGES[@]} )) || STAGES=(fig2 fig3)
R15=benchmark_grid; R14=benchmark_nipt_o; R11=benchmark_ni_ch3
for S in "${STAGES[@]}"; do case $S in
fig2)
    # CatGEdit (code t0 0.6): 10 tasks of the grid run, NiPt O* and Ni CH3* (runs reused from earlier experiments)
    SUN_T0=0.6 SUN_CFGS="cu111_O cu111_OH ni111_C ni111_O ni111_OH nicu111_O nicu111_OH nipt111_C nipt111_CH3 nipt111_OH" \
        $PY experiments/score_runs.py intpos $R15 ${R15}_s778 ${R15}_s779
    SUN_T0=0.6 SUN_CFGS=nipt111_O_top13_1p67 $PY experiments/score_runs.py intpos $R14 ${R14}_s778 ${R14}_s779
    SUN_T0=0.6 SUN_CFGS=ni111_CH3 $PY experiments/score_runs.py intpos $R11 ${R11}_s778 ${R11}_s779
    $PY experiments/baselines/random_substitution.py score fig2
    for s in 777 778 779; do $PY experiments/baselines/from_scratch.py score runs/generated/from_scratch_benchmark_s$s runs/reports/sun_from_scratch_benchmark_s$s.json; done
    $PY experiments/baselines/random_matched.py score
    $PY experiments/baselines/ga.py score 3
    GA_SEED=2 $PY experiments/baselines/ga.py score 3
    GA_SEED=3 $PY experiments/baselines/ga.py score 3
    $PY experiments/baselines/catgedit_ga.py score --rounds 3 --cells all
    ;;
fig3)
    SUN_T0=0.6 $PY experiments/score_runs.py intpos transfer
    $PY experiments/baselines/random_substitution.py score fig3
    for s in 777 778 779; do $PY experiments/baselines/from_scratch.py score runs/generated/from_scratch_transfer_s$s runs/reports/sun_from_scratch_transfer_s$s.json; done
    $PY experiments/baselines/ga_transfer.py score
    ;;
*) echo "unknown stage $S (fig2 | fig3)"; exit 2 ;;
esac; done
$PY experiments/export_benchmark_tables.py
$PY results/check_fig2_3.py
