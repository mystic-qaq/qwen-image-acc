#!/bin/bash
# Batch 5: 2-step collapse point on the 30-set (GPU 0)
#          + 90-text long-text validation for ref vs s3-b (GPU 1).
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis5

(
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant s2-uniform \
    --prompts data/paid_latency.jsonl --output runs/taxis5/s2-uniform >> logs/t5_gen_s2.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis5/s2-uniform \
    --output runs/taxis5/s2-uniform-rgb >> logs/t5_decode_s2.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/paid_latency.jsonl \
    --run runs/taxis5/s2-uniform-rgb >> logs/t5_ocr_s2.log 2>&1 \
  && echo "DONE s2-30" || echo "FAIL s2-30"
  echo T5_ALL_DONE
) > logs/t5_status.log 2>&1 &

(
  for v in ref s3-b; do
    CUDA_VISIBLE_DEVICES=1 $P t_axis.py gen --variant "$v" \
      --prompts data/paid_text_remaining.jsonl --output "runs/taxis5/$v-90" >> "logs/t5_gen_$v-90.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P run_baselines.py decode --run "runs/taxis5/$v-90" \
      --output "runs/taxis5/$v-90-rgb" >> "logs/t5_decode_$v-90.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P evaluate_text.py --prompts data/paid_text_remaining.jsonl \
      --run "runs/taxis5/$v-90-rgb" >> "logs/t5_ocr_$v-90.log" 2>&1 \
    && echo "DONE $v-90" || echo "FAIL $v-90"
  done
  echo T90_ALL_DONE
) > logs/t5_90_status.log 2>&1 &

wait
echo BATCH5_SCRIPT_EXIT