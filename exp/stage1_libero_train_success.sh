#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VLA_CHECKPOINT_PATH="${VLA_CHECKPOINT_PATH:-$ROOT_DIR/checkpoints/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT/model.safetensors}"
LIBERO_DATASET_PATH="${LIBERO_DATASET_PATH:-$ROOT_DIR/RECAP-Libero10-Task0-48succ-Data/libero10_task0_train}"

VLA_FINETUNE_ALPHA="${VLA_FINETUNE_ALPHA:-0.0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-5000}"
WINDOW_STRIDE="${WINDOW_STRIDE:-1}"
SEED="${SEED:-0}"
OVERWRITE_NORM_STATS="${OVERWRITE_NORM_STATS:-0}"

EXTRA_ARGS=()
if [ "$OVERWRITE_NORM_STATS" = "1" ]; then
    EXTRA_ARGS+=(--overwrite-norm-stats)
fi

python scripts/train_rl_token_libero.py \
    --train.vla-config-name pi0_libero \
    --train.vla-checkpoint-dir "$VLA_CHECKPOINT_PATH" \
    --train.vla-finetune-alpha "$VLA_FINETUNE_ALPHA" \
    --train.batch-size "$BATCH_SIZE" \
    --train.num-train-steps "$NUM_TRAIN_STEPS" \
    --dataset-path "$LIBERO_DATASET_PATH" \
    --success-only \
    --window-stride "$WINDOW_STRIDE" \
    --seed "$SEED" \
    "${EXTRA_ARGS[@]}"
