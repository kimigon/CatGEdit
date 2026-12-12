#!/bin/bash
# Fig 2 CatGEdit grid without SLURM: 10 grid cells x seeds 777/778/779, edit + validation + UMA E_ads
# (= submit_edits.sh benchmark_grid, in the current env).
#   CATGEDIT_CKPT=<ckpt> bash experiments/editing_benchmark/run_local.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/submit_edits.sh benchmark_grid
