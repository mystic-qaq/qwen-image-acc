#!/usr/bin/env bash
set -uo pipefail
cd /home/xy/image_acc
export CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python run_baselines.py generate --preset base --prompts data/paid_latency.jsonl \
  --limit 3 --seeds 42 --warmup 0 --latent-only \
  --output rental-results-4090/quality-work/parity-3090-base \
  > rental-results-4090/quality-work/parity.log 2>&1
echo "PARITY_DONE rc=$? $(date +%T)" >> rental-results-4090/quality-work/parity.log
