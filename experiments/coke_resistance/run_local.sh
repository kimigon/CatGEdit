#!/bin/bash
# Fig 5 coke-resistance edits without SLURM: Ni(111) C* (E0 + 0.5) / CH3* (E0 - 0.5), 100 edits each, counterpart swap
# and UMA E_ads (= edit_chain.sh EXP=coke_ni111, in the current env). Output runs/edited/coke_ni111/.
#   CATGEDIT_CKPT=<ckpt> bash experiments/coke_resistance/run_local.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP=coke_ni111 exec bash scripts/edit_chain.sh
