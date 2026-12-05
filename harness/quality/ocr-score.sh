#!/usr/bin/env bash
set -uo pipefail
cd /home/xy/image_acc
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=.venv/bin/python
for preset in base turbo lightning base-8 base-16 base-25 dbcache taylorseer fp8; do
  rgb=rental-results-4090/rgb30/$preset
  out=rental-results-4090/text30/$preset
  [[ -f $out/ocr.complete ]] && { echo "SKIP $preset"; continue; }
  while [[ ! -f $rgb/decode.complete ]]; do sleep 20; done
  mkdir -p "$out"
  echo "OCR $preset $(date +%T)"
  if $P evaluate_text.py --prompts data/paid_latency.jsonl --run "$rgb" --output "$out" > "$out/ocr.log" 2>&1; then
    touch "$out/ocr.complete"; echo "OK $preset $(date +%T)"
  else
    echo "FAIL $preset"; tail -5 "$out/ocr.log"
  fi
done
echo "ALL_OCR_FINISHED $(date +%T)"
