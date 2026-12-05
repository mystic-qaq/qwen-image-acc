#!/bin/bash
# Batch 4: sigma-grid refinement + 2-step collapse probe (GPU 0, debug8)
#          + GenEval-72 general-quality check for ref vs s3-b (GPU 1).
# NOTE: server GPUs are shared right now; use CER/GenEval only, re-time later.
cd /home/xy/image_acc || exit 1
P=.venv/bin/python
mkdir -p logs runs/taxis4 runs/geneval-t

(
  for v in s3-c s3-d s3-e s2-uniform; do
    CUDA_VISIBLE_DEVICES=0 $P t_axis.py gen --variant "$v" \
      --prompts data/t_debug8.jsonl --output "runs/taxis4/$v" >> "logs/t4_gen_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P run_baselines.py decode --run "runs/taxis4/$v" \
      --output "runs/taxis4/$v-rgb" >> "logs/t4_decode_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 $P evaluate_text.py --prompts data/t_debug8.jsonl \
      --run "runs/taxis4/$v-rgb" >> "logs/t4_ocr_$v.log" 2>&1 \
    && echo "DONE $v" || echo "FAIL $v"
  done
  echo T4_ALL_DONE
) > logs/t4_status.log 2>&1 &

(
  for v in ref s3-b; do
    CUDA_VISIBLE_DEVICES=1 $P t_axis.py gen --variant "$v" \
      --prompts data/paid_geneval72.jsonl --output "runs/geneval-t/$v" >> "logs/t4_ge_gen_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P run_baselines.py decode --run "runs/geneval-t/$v" \
      --output "runs/geneval-t/$v-rgb" >> "logs/t4_ge_decode_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P score_general.py geneval-input --prompts data/paid_geneval72.jsonl \
      --run "runs/geneval-t/$v-rgb" --output "runs/geneval-t/$v-rgb/official-input" >> "logs/t4_ge_input_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 .venv-geneval/bin/python run_geneval.py "runs/geneval-t/$v-rgb/official-input" \
      --out "runs/geneval-t/$v-rgb/geneval.jsonl" >> "logs/t4_ge_score_$v.log" 2>&1 \
    && CUDA_VISIBLE_DEVICES=1 $P score_general.py hps --prompts data/paid_geneval72.jsonl \
      --run "runs/geneval-t/$v-rgb" --output "runs/geneval-t/$v-rgb/hps.json" >> "logs/t4_ge_hps_$v.log" 2>&1 \
    && echo "DONE ge-$v" || echo "FAIL ge-$v"
  done
  echo GE_ALL_DONE
) > logs/t4_ge_status.log 2>&1 &

wait
echo BATCH4_SCRIPT_EXIT