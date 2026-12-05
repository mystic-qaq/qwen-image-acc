#!/usr/bin/env bash
set -uo pipefail
cd /home/xy/image_acc
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=.venv/bin/python
Q=rental-results-4090/quality-3090
S=rental-results-4090/scored-3090
jobs="text-remaining:base text-remaining:turbo text-remaining:lightning geneval:base geneval:turbo geneval:lightning coco:base coco:turbo coco:lightning"
deadline=$(( $(date +%s) + 14400 ))
while (( $(date +%s) < deadline )); do
  pending=0
  for job in $jobs; do
    suite="${job%%:*}"; preset="${job##*:}"
    src=$Q/$suite/$preset; tgt=$S/$suite/$preset
    [[ -f $tgt/score.complete ]] && continue
    if [[ ! -f $src/gen.complete ]]; then pending=1; continue; fi
    case "$suite" in
      text-remaining) prompts=data/paid_text_remaining.jsonl ;;
      geneval) prompts=data/paid_geneval72.jsonl ;;
      coco) prompts=data/paid_coco128.jsonl ;;
    esac
    mkdir -p "$tgt"
    echo "SCORE $job $(date +%T)"
    if ! $P run_baselines.py decode --run "$src" --output "$tgt/rgb" > "$tgt/decode.log" 2>&1; then
      echo "DECODE_FAIL $job"; tail -3 "$tgt/decode.log"; pending=1; continue
    fi
    ok=1
    case "$suite" in
      text-remaining)
        $P evaluate_text.py --prompts "$prompts" --run "$tgt/rgb" --output "$tgt/text" > "$tgt/score.log" 2>&1 || ok=0 ;;
      geneval)
        $P score_general.py hps --prompts "$prompts" --run "$tgt/rgb" --output "$tgt/hps.json" > "$tgt/score.log" 2>&1 || ok=0
        $P score_general.py geneval-input --prompts "$prompts" --run "$tgt/rgb" --output "$tgt/official-input" >> "$tgt/score.log" 2>&1 || ok=0
        .venv-geneval/bin/python run_geneval.py "$tgt/official-input" --out "$tgt/geneval.jsonl" >> "$tgt/score.log" 2>&1 || ok=0 ;;
      coco)
        $P score_general.py fid --prompts "$prompts" --run "$tgt/rgb" --references models/coco/val2017 --scratch "$tgt/fid-input" --output "$tgt/fid.json" > "$tgt/score.log" 2>&1 || ok=0 ;;
    esac
    if (( ok )); then touch "$tgt/score.complete"; echo "OK $job $(date +%T)"; else echo "SCORE_FAIL $job"; tail -3 "$tgt/score.log"; fi
  done
  (( pending == 0 )) && break
  sleep 60
done
echo "SCORE_WORKER_FINISHED $(date +%T)"
