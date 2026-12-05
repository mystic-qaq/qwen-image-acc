"""Run the original GenEval evaluator with local project config and weight caches."""

import argparse
import functools
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import mmdet
    import open_clip

    config = ROOT / "third_party" / "mmdetection" / "configs" / "mask2former" / (DETECTOR + ".py")
    if not config.is_file():
        config = Path(mmdet.__file__).parent / ".mim" / "configs" / "mask2former" / (DETECTOR + ".py")
    if not config.is_file():
        raise FileNotFoundError(f"Could not locate the official GenEval Mask2Former configuration: {config}")
    model_path = ROOT / "models" / "geneval"
    clip_cache = model_path / "clip-cache"
    clip_cache.mkdir(parents=True, exist_ok=True)
    open_clip.create_model_and_transforms = functools.partial(open_clip.create_model_and_transforms, cache_dir=str(clip_cache))
    scripts = ROOT / "third_party" / "geneval" / "evaluation"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        str(scripts / "evaluate_images.py"), str(args.input), "--outfile", str(args.out),
        "--model-config", str(config), "--model-path", str(model_path),
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.argv = [str(scripts / "summary_scores.py"), str(args.out)]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
