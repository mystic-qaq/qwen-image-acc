#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
uv_bin="${UV_BIN:-uv}"
if ! command -v "$uv_bin" >/dev/null 2>&1; then
    printf 'Install uv or set UV_BIN to an existing uv executable.\n' >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    "$uv_bin" venv --python 3.12 .venv
fi
"$uv_bin" pip install --python .venv/bin/python \
    --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple \
    --index-strategy unsafe-best-match --constraint requirements-linux-lock.txt \
    --requirements requirements-inference.txt
.venv/bin/python -c 'from diffusers import QwenImage21Pipeline; import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
