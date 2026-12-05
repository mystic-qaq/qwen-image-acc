#!/bin/bash
# Batch 3: budget-matched block-cache strategies + combo (GPU 0, debug8)
#          + step-1 stage sensitivity (GPU 1, debug8).
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis3

(
  for name in bc24-uniform bc24-greedy bc32-greedy bc40-greedy; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache \
      --skip-map "$(cat runs/taxis2/skipmaps/$name.json)" \
      --prompts data/t_debug8.jsonl --output "runs/taxis3/$name" >> "logs/t3_gen_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis3/$name" \
      --output "runs/taxis3/$name-rgb" >> "logs/t3_decode_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis3/$name-rgb" >> "logs/t3_ocr_$name.log" 2>&1 \
    && echo "DONE $name" || echo "FAIL $name"
  done
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant blockcache --gamma 0.5 \
    --skip-map "$(cat runs/taxis2/skipmaps/bc32-greedy.json)" \
    --prompts data/t_debug8.jsonl --output runs/taxis3/bc32-greedy-g05 >> logs/t3_gen_bc32-greedy-g05.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis3/bc32-greedy-g05 \
    --output runs/taxis3/bc32-greedy-g05-rgb >> logs/t3_decode_bc32-greedy-g05.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
    --run runs/taxis3/bc32-greedy-g05-rgb >> logs/t3_ocr_bc32-greedy-g05.log 2>&1 \
  && echo "DONE bc32-greedy-g05" || echo "FAIL bc32-greedy-g05"
  CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant vcache --skip-step 3 \
    --skip-map "$(cat runs/taxis2/skipmaps/vcache-bc16s2.json)" \
    --prompts data/t_debug8.jsonl --output runs/taxis3/vcache-bc16s2 >> logs/t3_gen_vcache-bc16s2.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run runs/taxis3/vcache-bc16s2 \
    --output runs/taxis3/vcache-bc16s2-rgb >> logs/t3_decode_vcache-bc16s2.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
    --run runs/taxis3/vcache-bc16s2-rgb >> logs/t3_ocr_vcache-bc16s2.log 2>&1 \
  && echo "DONE vcache-bc16s2" || echo "FAIL vcache-bc16s2"
  echo T3_ALL_DONE
) > logs/t3_status.log 2>&1 &

(
  for stage in 0 1 2 3 4 5 6 7; do
    blocks="$((stage*4)),$((stage*4+1)),$((stage*4+2)),$((stage*4+3))"
    name="s1-g${stage}"
    CUDA_VISIBLE_DEVICES=1 $P t_axis.py gen --variant blockcache \
      --skip-map "{\"1\":[$blocks]}" \
      --prompts data/t_debug8.jsonl --output "runs/taxis3/$name" >> "logs/t3_gen_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P run_baselines.py decode --run "runs/taxis3/$name" \
      --output "runs/taxis3/$name-rgb" >> "logs/t3_decode_$name.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis3/$name-rgb" >> "logs/t3_ocr_$name.log" 2>&1 \
    && echo "DONE $name" || echo "FAIL $name"
  done
  echo S1_ALL_DONE
) > logs/t3_s1_status.log 2>&1 &

wait
echo BATCH3_SCRIPT_EXIT