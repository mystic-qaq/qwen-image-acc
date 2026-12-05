#!/usr/bin/env bash
# usage: gen-worker.sh <gpu> <suite:preset>...
set -uo pipefail
cd /home/xy/image_acc
gpu="$1"; shift
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=.venv/bin/python
for job in "$@"; do
  suite="${job%%:*}"; preset="${job##*:}"
  case "$suite" in
    text-remaining) manifest=data/paid_text_remaining.jsonl ;;
    geneval) manifest=data/paid_geneval72.jsonl ;;
    coco) manifest=data/paid_coco128.jsonl ;;
  esac
  out=rental-results-4090/quality-3090/$suite/$preset
  if [[ -f $out/gen.complete ]]; then echo "SKIP $job"; continue; fi
  mkdir -p "$out"
  echo "START $job gpu=$gpu $(date +%T)"
  if $P run_baselines.py generate --preset "$preset" --prompts "$manifest" \
      --seeds 42 --warmup 1 --latent-only --output "$out" > "$out/gen.log" 2>&1; then
    touch "$out/gen.complete"; echo "OK $job $(date +%T)"
  else
    echo "FAIL $job $(date +%T)"; tail -5 "$out/gen.log"
  fi
done
echo "QUEUE_FINISHED gpu=$gpu $(date +%T)"
