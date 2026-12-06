#!/bin/bash
# Batch 9: text-vs-background per-token drift split (background-cache feasibility probe).
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis8
(
  CUDA_VISIBLE_DEVICES=7 $P t_token_drift.py --prompts data/t_debug8.jsonl \
    --masks runs/taxis8/token_masks.json --output runs/taxis8/token_drift \
    >> logs/t9_token_drift.log 2>&1 \
  && echo "DONE token_drift" || echo "FAIL token_drift"
  echo T9_ALL_DONE
) > logs/t9_status.log 2>&1 &
wait
echo BATCH9_SCRIPT_EXIT