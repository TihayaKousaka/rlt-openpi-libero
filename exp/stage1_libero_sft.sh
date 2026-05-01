#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VLA_CHECKPOINT_PATH="/mnt/public2/xiekaizhi/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT/model.safetensors"
LIBERO_DATASET_PATH="${LIBERO_DATASET_PATH:-$ROOT_DIR/RECAP-Libero10-Task0-48succ-Data/libero10_task0_sft}"

VLA_FINETUNE_ALPHA="${VLA_FINETUNE_ALPHA:-0.0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-5000}"
WINDOW_STRIDE="${WINDOW_STRIDE:-1}"
SEED="${SEED:-0}"

python scripts/train_rl_token_libero.py \
    --train.vla-config-name pi0_libero \
    --train.vla-checkpoint-dir "$VLA_CHECKPOINT_PATH" \
    --train.vla-finetune-alpha "$VLA_FINETUNE_ALPHA" \
    --train.batch-size "$BATCH_SIZE" \
    --train.num-train-steps "$NUM_TRAIN_STEPS" \
    --dataset-path "$LIBERO_DATASET_PATH" \
    --window-stride "$WINDOW_STRIDE" \
    --seed "$SEED"
