#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?Set BASE to the downloaded Qwen3.5-9B directory}"
torchrun --standalone --nproc_per_node="${GPUS:-8}" train/sft.py \
  --init-model "$BASE" --model-tag CodeAnything-Qwen3.5-9B-SFT \
  --data-jsonl "${SFT_DATA:-data/sft}/train.jsonl" --out-dir "${SFT_OUT:-checkpoints/sft}" \
  --epochs 3 --save-epochs 3 --grad-accum 8 --cutoff-len 16384 \
  --max-pixels 1572864 --ce-chunk-size 512 --lr-llm 1.2e-6 --lr-merger 3e-8 \
  --lr-vit 3e-9 --weight-decay 0.05 --warmup-frac 0.06 --min-lr-ratio 0.10 \
  --last-turn-only --seed 42
