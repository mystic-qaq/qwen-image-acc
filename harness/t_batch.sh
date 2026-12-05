#!/bin/bash
# Tier 1 batch: 8 variants x 8 debug prompts on GPU 0; drift profiling on GPU 1.
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis

(
  for v in ref s3-uniform s3-trunc s3-b vcache x0cache taylor-a50 taylor-a100; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant "$v" \
      --prompts data/t_debug8.jsonl --output "runs/taxis/$v" >> "logs/t_gen_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis/$v" \
      --output "runs/taxis/$v-rgb" >> "logs/t_decode_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis/$v-rgb" >> "logs/t_ocr_$v.log" 2>&1 \
    && echo "DONE $v" || echo "FAIL $v"
  done
  echo TIER1_ALL_DONE
) > logs/t_batch_status.log 2>&1 &

(
  CUDA_VISIBLE_DEVICES=1 $P t_axis.py profile --preset lightning \
    --prompts data/t_debug8.jsonl --output runs/taxis/profile-lightning >> logs/t_profile_lightning.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=1 $P t_axis.py profile --preset base \
    --prompts data/t_debug8.jsonl --output runs/taxis/profile-base >> logs/t_profile_base.log 2>&1 \
  && echo PROFILE_ALL_DONE || echo PROFILE_FAIL
) > logs/t_profile_status.log 2>&1 &

wait
echo BATCH_SCRIPT_EXIT