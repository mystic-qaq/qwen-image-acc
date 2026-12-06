#!/bin/bash
# Batch 7: 30-set confirmation for batch-6 variants + text-aware block cache (idea.md Tier 2 method).
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis7

(
  for v in dcache taylor-seer; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant "$v" \
      --prompts data/paid_latency.jsonl --output "runs/taxis7/$v" >> "logs/t7_gen_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis7/$v" \
      --output "runs/taxis7/$v-rgb" >> "logs/t7_decode_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/paid_latency.jsonl \
      --run "runs/taxis7/$v-rgb" >> "logs/t7_ocr_$v.log" 2>&1 \
    && echo "DONE $v" || echo "FAIL $v"
  done
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache \
    --skip-map "$(cat runs/taxis6/skipmaps/dd-stage.json)" \
    --prompts data/paid_latency.jsonl --output runs/taxis7/dd-stage >> logs/t7_gen_dd-stage.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis7/dd-stage \
    --output runs/taxis7/dd-stage-rgb >> logs/t7_decode_dd-stage.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/paid_latency.jsonl \
    --run runs/taxis7/dd-stage-rgb >> logs/t7_ocr_dd-stage.log 2>&1 \
  && echo "DONE dd-stage" || echo "FAIL dd-stage"
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache \
    --skip-map "$(cat runs/taxis7/skipmaps/ta12.json)" \
    --prompts data/t_debug8.jsonl --output runs/taxis7/ta12 >> logs/t7_gen_ta12.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis7/ta12 \
    --output runs/taxis7/ta12-rgb >> logs/t7_decode_ta12.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
    --run runs/taxis7/ta12-rgb >> logs/t7_ocr_ta12.log 2>&1 \
  && echo "DONE ta12" || echo "FAIL ta12"
  echo T7_ALL_DONE
) > logs/t7_status.log 2>&1 &
wait
echo BATCH7_SCRIPT_EXIT