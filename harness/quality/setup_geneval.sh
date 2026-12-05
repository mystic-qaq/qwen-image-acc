#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
uv_bin="${UV_BIN:-$HOME/.local/bin/uv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
python_bin=.venv-geneval/bin/python
if [[ ! -x "$python_bin" ]]; then
    "$uv_bin" venv --python 3.10 .venv-geneval
fi
if ! "$python_bin" -c 'import torch; assert torch.__version__ == "2.0.1+cu118"'; then
    "$uv_bin" pip install --python "$python_bin" --index https://download.pytorch.org/whl/cu118 \
        --default-index https://pypi.org/simple --index-strategy unsafe-best-match \
        torch==2.0.1+cu118 torchvision==0.15.2+cu118 'numpy<2'
fi

"$uv_bin" pip install --python "$python_bin" --no-deps \
    https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/mmcv_full-1.7.2-cp310-cp310-manylinux1_x86_64.whl \
    mmdet==2.28.2 open-clip-torch==2.20.0 clip-benchmark==1.4.0
"$uv_bin" pip install --python "$python_bin" --no-deps \
    numpy==1.26.4 scipy==1.15.3 pandas==2.2.3 opencv-python-headless==4.11.0.86 \
    addict packaging pyyaml yapf==0.33.0 pycocotools scikit-learn==1.6.1 threadpoolctl joblib cloudpickle \
    tqdm ftfy regex timm==0.9.2 huggingface_hub==0.34.4 terminaltables six text-unidecode \
    python-dateutil pytz tzdata transformers==4.36.1 tokenizers==0.15.2 sentencepiece \
    safetensors requests certifi charset-normalizer idna urllib3 filelock fsspec hf-xet wcwidth \
    setuptools==69.5.1 matplotlib==3.8.4 contourpy cycler fonttools kiwisolver pyparsing pillow
"$python_bin" -c 'import torch, mmdet, mmcv, open_clip, clip_benchmark; print(torch.__version__, mmdet.__version__, mmcv.__version__)'
