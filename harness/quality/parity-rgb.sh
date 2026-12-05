#!/usr/bin/env bash
set -uo pipefail
cd /home/xy/image_acc
W=rental-results-4090/quality-work
while ! grep -q ALL_DECODE_FINISHED $W/decode-all.log; do sleep 15; done
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python run_baselines.py decode --run $W/parity-3090-base --output $W/parity-3090-rgb > $W/parity-decode.log 2>&1
echo "PARITY_RGB_DONE rc=$?" >> $W/parity-decode.log
