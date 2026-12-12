#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=snu-gpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=cf_ft_energy
#SBATCH --time=07-00:00
#SBATCH -o output/%x.%N.%j.out
#SBATCH -e output/%x.%N.%j.err

# Energy-conditioned CatFlow fine-tuning (Methods: CatFlow fine-tuning). Warm-starts
# the 430M unconditional de novo base model and trains with CFG dropout 0.15, AdamW
# lr 1e-5 (500-step linear warm-up), L1 x1 loss, batch 512 x 2 accumulation, fp32.
# Normally called by finetune.sh. Requeue-safe: resumes from $RUN_DIR/last.ckpt.
#
#   TRAIN_LMDB_PATH=... VAL_LMDB_PATH=... ENERGY_MEAN=... ENERGY_STD=... \
#   INIT_FROM_CHECKPOINT=<base dng_model.ckpt> sbatch training/finetune_conditioned.sh

set -euo pipefail
mkdir -p output
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CATGEDIT_ENV:-catgedit}"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Dynamic padding varies tensor shapes per batch -> allocator fragmentation / OOM.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

: "${TRAIN_LMDB_PATH:?set TRAIN_LMDB_PATH}"
: "${VAL_LMDB_PATH:?set VAL_LMDB_PATH}"
: "${ENERGY_MEAN:?set ENERGY_MEAN (train-set ref_energy mean)}"
: "${ENERGY_STD:?set ENERGY_STD (train-set ref_energy std)}"
EXP_NAME="${EXP_NAME:-energy_conditioned}"
RUN_DIR="${RUN_DIR:-ckpts/$EXP_NAME}"
BATCH_SIZE="${BATCH_SIZE:-512}"
ACCUM="${ACCUM:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
MAX_EPOCHS="${MAX_EPOCHS:-150}"
RUN_TEST="${RUN_TEST:-true}"
SAMPLE_EVERY_N_EPOCHS="${SAMPLE_EVERY_N_EPOCHS:-10}"
SAVE_EVERY_N_EPOCHS="${SAVE_EVERY_N_EPOCHS:-10}"
# strict=false: the energy embedder (+ mean/std buffers) is absent from the unconditional base.
INIT_STRICT="${INIT_STRICT:-false}"

if [ -f "$RUN_DIR/last.ckpt" ]; then
    echo "Found $RUN_DIR/last.ckpt -> resuming fine-tune (skipping base init)."
    CKPT_ARGS=(train.init_from_checkpoint=null train.auto_resume=true)
else
    : "${INIT_FROM_CHECKPOINT:?set INIT_FROM_CHECKPOINT (430M unconditional base dng_model.ckpt)}"
    CKPT_ARGS=(train.init_from_checkpoint="$INIT_FROM_CHECKPOINT" train.init_strict="$INIT_STRICT" train.auto_resume=false)
fi

echo "EXP_NAME=$EXP_NAME RUN_DIR=$RUN_DIR batch=$BATCH_SIZE x$ACCUM lr=$LR warmup=$WARMUP_STEPS epochs=$MAX_EPOCHS"
echo "ENERGY_MEAN=$ENERGY_MEAN ENERGY_STD=$ENERGY_STD ${CKPT_ARGS[*]}"

# Optional passthrough Hydra overrides, e.g. EXTRA_HYDRA="train.pl_trainer.fast_dev_run=5"
# shellcheck disable=SC2206
EXTRA_ARGS=(${EXTRA_HYDRA:-})

python -u src/run.py \
    expname="$EXP_NAME" \
    hydra.run.dir="$RUN_DIR" \
    train.run_test="$RUN_TEST" \
    train.pl_trainer.max_epochs="$MAX_EPOCHS" \
    train.pl_trainer.accumulate_grad_batches="$ACCUM" \
    train.model_checkpoints.save_every_n_epochs="$SAVE_EVERY_N_EPOCHS" \
    model.flow_model_args.energy_mean="$ENERGY_MEAN" \
    model.flow_model_args.energy_std="$ENERGY_STD" \
    model.flow_model_args.activation_checkpointing=true \
    model.flow_model_args.atom_encoder_depth=8 \
    model.flow_model_args.token_transformer_depth=24 \
    model.flow_model_args.atom_decoder_depth=8 \
    model.training_args.loss_type=l1 \
    model.training_args.warmup_steps="$WARMUP_STEPS" \
    model.training_args.lr="$LR" \
    model.validation_args.sample_every_n_epochs="$SAMPLE_EVERY_N_EPOCHS" \
    model.validation_args.num_workers=2 \
    model.validation_args.timeout=60 \
    data.train_lmdb_path="$TRAIN_LMDB_PATH" \
    data.val_lmdb_path="$VAL_LMDB_PATH" \
    data.batch_size.train="$BATCH_SIZE" \
    data.batch_size.val="$BATCH_SIZE" \
    data.batch_size.test="$BATCH_SIZE" \
    data.num_workers.train="$NUM_WORKERS" \
    data.num_workers.val="$NUM_WORKERS" \
    data.num_workers.test="$NUM_WORKERS" \
    "${CKPT_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"

echo "Job completed at: $(date)"
