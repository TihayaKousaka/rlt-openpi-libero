#!/usr/bin/env bash
set -euo pipefail

export CHECKPOINT_DIR="/mnt/public2/xiekaizhi/pi05_droid_pytorch/model.safetensors"
export HF_LEROBOT_HOME="/mnt/public2/xiekaizhi"

python scripts/train_rl_token.py \
    --train.vla-config-name pi05_droid_finetune \
    --train.vla-checkpoint-dir "$CHECKPOINT_DIR" \
    --train.vla-finetune-alpha 1.0 \
    --train.batch-size 32 \
    --train.num-train-steps 3000 \
    --repo-id franka_droid_pick_lerobot_v2 
