#!/bin/bash
# Batch 2: full 30-set confirmation of Tier 1 winners (GPU 0)
#          + Tier 2 leave-stage-cached sensitivity on debug8 (GPU 1).
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis30 runs/taxis2

(
  for spec in "ref:ref:2" "s3-uniform:s3-uniform:2" "s3-b:s3-b:2" "vcache:vcache:2" \
              "x0cache:x0cache:2" "taylor-a50:taylor-a50:2" "vcache-s1:vcache:1"; do
    name="${spec%%:*}"; rest="${spec#*:}"; variant="${rest%%:*}"; skip="${rest##*:}"
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant "$variant" --skip-step "$skip" \
      --prompts data/paid_latency.jsonl --output "runs/taxis30/$name" >> "logs/t30_gen_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis30/$name" \
      --output "runs/taxis30/$name-rgb" >> "logs/t30_decode_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/paid_latency.jsonl \
      --run "runs/taxis30/$name-rgb" >> "logs/t30_ocr_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P score_general.py hps --prompts data/paid_latency.jsonl \
      --run "runs/taxis30/$name-rgb" --output "runs/taxis30/$name-rgb/hps.json" >> "logs/t30_hps_$name.log" 2>&1 \
    && echo "DONE $name" || echo "FAIL $name"
  done
  echo T30_ALL_DONE
) > logs/t30_status.log 2>&1 &

(
  for step in 2 3; do
    for stage in 0 1 2 3 4 5 6 7; do
      blocks="$((stage*4)),$((stage*4+1)),$((stage*4+2)),$((stage*4+3))"
      name="s${step}-g${stage}"
      CUDA_VISIBLE_DEVICES=1 $P t_axis.py gen --variant blockcache \
        --skip-map "{\"$step\":[$blocks]}" \
        --prompts data/t_debug8.jsonl --output "runs/taxis2/$name" >> "logs/t2_gen_$name.log" 2>&1 \
      && CUDA_VISIBLE_DEVICES=1 $P run_baselines.py decode --run "runs/taxis2/$name" \
        --output "runs/taxis2/$name-rgb" >> "logs/t2_decode_$name.log" 2>&1 \
      && CUDA_VISIBLE_DEVICES=1 $P evaluate_text.py --prompts data/t_debug8.jsonl \
        --run "runs/taxis2/$name-rgb" >> "logs/t2_ocr_$name.log" 2>&1 \
      && echo "DONE $name" || echo "FAIL $name"
    done
  done
  echo T2_ALL_DONE
) > logs/t2_status.log 2>&1 &

wait
echo BATCH2_SCRIPT_EXIT