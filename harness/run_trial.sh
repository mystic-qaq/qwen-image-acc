#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
python_bin="${IMAGE_ACC_PYTHON:-.venv/bin/python}"
output="${1:-runs/4090-trial}"
resolution="${IMAGE_ACC_RESOLUTION:-1024}"
prompts="${IMAGE_ACC_PROMPTS:-data/smoke.jsonl}"
sample_count="${IMAGE_ACC_LIMIT:-3}"
warmup="${IMAGE_ACC_WARMUP:-1}"
mkdir -p "$output"

"$python_bin" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); assert torch.cuda.get_device_capability(0) >= (8, 9), "FP8 trial requires compute capability 8.9 or later"'
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv > "$output/gpu.csv"

presets=(base base-25 base-16 base-8 turbo lightning dbcache taylorseer int8 fp8)
if [[ -f models/lightning-v2/diffusion_pytorch_model.safetensors ]]; then
    presets+=(lightning-v2)
fi
if [[ -n "${IMAGE_ACC_PRESETS:-}" ]]; then
    read -r -a presets <<< "$IMAGE_ACC_PRESETS"
fi
if [[ "${presets[0]}" != base ]]; then
    printf 'Include base first for this same-instance timing comparison.\n' >&2
    exit 2
fi

runs=()
for preset in "${presets[@]}"; do
    deadline=()
    if [[ -n "${IMAGE_ACC_END_EPOCH:-}" ]]; then
        remaining=$(( IMAGE_ACC_END_EPOCH - $(date +%s) ))
        if (( remaining <= 0 )); then
            printf 'Paid-run deadline reached before %s.\n' "$preset"
            break
        fi
        deadline=(timeout --signal=TERM --kill-after=15 "${remaining}s")
    fi
    printf 'Running %s. Log at %s/%s.log\n' "$preset" "$output" "$preset"
    extra=()
    if [[ "${IMAGE_ACC_PROFILE:-1}" == 1 && ( "$preset" == fp8 || "$preset" == int8 ) ]]; then
        extra+=(--profile "$output/$preset/denoise-trace.json")
    fi
    if "${deadline[@]}" "$python_bin" run_baselines.py generate --preset "$preset" --prompts "$prompts" --limit "$sample_count" --warmup "$warmup" \
            --height "$resolution" --width "$resolution" --latent-only --output "$output/$preset" "${extra[@]}" \
            > "$output/$preset.log" 2>&1; then
        runs+=("$output/$preset")
        printf '%s\tpass\n' "$preset" >> "$output/status.tsv"
    else
        printf '%s\tfail\n' "$preset" >> "$output/status.tsv"
        tail -n 12 "$output/$preset.log"
        if [[ "$preset" == base ]]; then
            printf 'Reference configuration failed. Check peak memory and VAE residency before spending more GPU time.\n' >&2
            exit 1
        fi
    fi
done

if (( ${#runs[@]} == 0 )); then
    printf 'No complete configuration is available for comparison.\n' >&2
    exit 1
fi
"$python_bin" score_general.py summarize --base "$output/base" --output "$output/speed-summary.json" "${runs[@]}"
"$python_bin" score_general.py estimate --summary "$output/speed-summary.json" > "$output/gpu-hours.tsv"
if [[ -n "${IMAGE_ACC_END_EPOCH:-}" ]] && (( $(date +%s) >= IMAGE_ACC_END_EPOCH )); then
    exit 0
fi
decode_flags=()
if (( resolution > 1024 )); then
    decode_flags+=(--vae-tiling)
fi
"$python_bin" run_baselines.py decode --run "$output/base" --output "$output/base-rgb" --limit 1 "${decode_flags[@]}"
