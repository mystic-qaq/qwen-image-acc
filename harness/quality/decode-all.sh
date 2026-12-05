#!/usr/bin/env bash
set -uo pipefail
cd /home/xy/image_acc
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=.venv/bin/python
for preset in base turbo lightning base-8 base-16 base-25 dbcache taylorseer fp8; do
  src=rental-results-4090/runs/4090-latency/$preset
  dst=rental-results-4090/rgb30/$preset
  [[ -s $src/samples.jsonl ]] || { echo "SKIP $preset (no samples)"; continue; }
  if [[ -f $dst/decode.complete ]]; then echo "DONE $preset"; continue; fi
  echo "DECODING $preset $(date +%T)"
  if $P run_baselines.py decode --run "$src" --output "$dst" > "$dst.decode.log" 2>&1; then
    touch "$dst/decode.complete"; echo "OK $preset $(date +%T)"
  else
    echo "FAIL $preset"; tail -5 "$dst.decode.log"
  fi
done
echo "ALL_DECODE_FINISHED $(date +%T)"
