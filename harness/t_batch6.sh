#!/bin/bash
# Batch 6: literature-faithful supplements on debug8 (quality-only, shared GPU ok).
#   dcache / taylor-seer      -> AutoTarget Eq.10 candidate / TaylorSeer Eq.10 (m=1)
#   dd-stage / dd-reverse     -> Delta-DiT stage-adaptive schedule (b=2, I=8, Nc=6) + reversed ablation
#   bc12-uniform / bc12-greedy-> budget-matched (12 skips, NFE 3.625) controls for dd-*
#   equiv checks              -> AutoTarget Prop 1: vcache vs x0cache bit-identity (30-set + debug8)
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis6

(
  for v in dcache taylor-seer; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant "$v" \
      --prompts data/t_debug8.jsonl --output "runs/taxis6/$v" >> "logs/t6_gen_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis6/$v" \
      --output "runs/taxis6/$v-rgb" >> "logs/t6_decode_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis6/$v-rgb" >> "logs/t6_ocr_$v.log" 2>&1 \
    && echo "DONE $v" || echo "FAIL $v"
  done
  for name in dd-stage dd-reverse bc12-uniform bc12-greedy; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache \
      --skip-map "$(cat runs/taxis6/skipmaps/$name.json)" \
      --prompts data/t_debug8.jsonl --output "runs/taxis6/$name" >> "logs/t6_gen_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis6/$name" \
      --output "runs/taxis6/$name-rgb" >> "logs/t6_decode_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis6/$name-rgb" >> "logs/t6_ocr_$name.log" 2>&1 \
    && echo "DONE $name" || echo "FAIL $name"
  done
  $P t_equiv_check.py --a runs/taxis30/vcache --b runs/taxis30/x0cache \
    --out runs/taxis6/equiv30.json > logs/t6_equiv30.log 2>&1 && echo "DONE equiv30" || echo "FAIL equiv30"
  $P t_equiv_check.py --a runs/taxis/vcache --b runs/taxis/x0cache \
    --out runs/taxis6/equiv8.json > logs/t6_equiv8.log 2>&1 && echo "DONE equiv8" || echo "FAIL equiv8"
  echo T6_ALL_DONE
) > logs/t6_status.log 2>&1 &
wait
echo BATCH6_SCRIPT_EXIT