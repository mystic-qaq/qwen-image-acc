#!/bin/bash
# Batch 8: ta12 (text-aware block cache) on the 30-set, if debug8 confirms near-parity.
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis7
(
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache \
    --skip-map "$(cat runs/taxis7/skipmaps/ta12.json)" \
    --prompts data/paid_latency.jsonl --output runs/taxis7/ta12-30 >> logs/t7_gen_ta12-30.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis7/ta12-30 \
    --output runs/taxis7/ta12-30-rgb >> logs/t7_decode_ta12-30.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/paid_latency.jsonl \
    --run runs/taxis7/ta12-30-rgb >> logs/t7_ocr_ta12-30.log 2>&1 \
  && echo "DONE ta12-30" || echo "FAIL ta12-30"
  echo T8_ALL_DONE
) > logs/t8_status.log 2>&1 &
wait
echo BATCH8_SCRIPT_EXIT