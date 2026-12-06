"""Compare two runs of the same preset/seed/prompt made on different GPUs.

For every sample present in both runs it reports latent agreement (cosine,
relative L2, MSE) and, if both sides were decoded, RGB agreement (PSNR,
Pearson correlation, mean/max abs pixel difference).

Requires torch + safetensors (+ Pillow for the RGB part). Run it in the
inference venv, e.g.:

    python tools/parity_compare.py \
        --a runs/4090/base --b runs/3090/base --output results/quality_3090/parity/parity.json
"""

import argparse
import json
import math
import pathlib

import torch
from safetensors.torch import load_file


def latent_metrics(path_a, path_b):
    ta = load_file(str(path_a))
    tb = load_file(str(path_b))
    keys = sorted(set(ta) & set(tb))
    if not keys:
        raise ValueError(f"no common tensor in {path_a} / {path_b}")
    key = keys[0]
    x, y = ta[key].float(), tb[key].float()
    return {
        "key": key,
        "shape": list(x.shape),
        "cosine": torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item(),
        "rel_l2": ((x - y).norm() / x.norm()).item(),
        "mse": torch.nn.functional.mse_loss(x, y).item(),
    }


def rgb_metrics(path_a, path_b):
    import numpy as np
    from PIL import Image

    pa = Image.open(path_a).convert("RGB")
    pb = Image.open(path_b).convert("RGB")
    if pa.size != pb.size:
        raise ValueError(f"size mismatch: {pa.size} vs {pb.size}")
    a = torch.from_numpy(np.array(pa, dtype="float32"))
    b = torch.from_numpy(np.array(pb, dtype="float32"))
    d = a - b
    mse = (d ** 2).mean().item()
    af, bf = a.flatten() - a.mean(), b.flatten() - b.mean()
    return {
        "size": list(pa.size),
        "psnr_db": 10 * math.log10(255.0 ** 2 / mse) if mse > 0 else None,
        "pearson": (af @ bf / (af.norm() * bf.norm())).item(),
        "mean_abs_diff_255": d.abs().mean().item(),
        "max_abs_diff_255": d.abs().max().item(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=pathlib.Path, required=True, help="run dir A (contains latents/)")
    ap.add_argument("--b", type=pathlib.Path, required=True, help="run dir B")
    ap.add_argument("--rgb-a", type=pathlib.Path, help="decoded RGB dir A (contains images/)")
    ap.add_argument("--rgb-b", type=pathlib.Path, help="decoded RGB dir B")
    ap.add_argument("--output", type=pathlib.Path)
    args = ap.parse_args()

    lat_a, lat_b = args.a / "latents", args.b / "latents"
    names = sorted(p.name for p in lat_a.glob("*.safetensors") if (lat_b / p.name).is_file())
    if not names:
        raise SystemExit(f"no overlapping latents under {lat_a} and {lat_b}")

    rows = []
    for name in names:
        sid = name[: -len(".safetensors")]
        row = {"sample_id": sid, "latent": latent_metrics(lat_a / name, lat_b / name)}
        if args.rgb_a and args.rgb_b:
            img = f"{sid}.png"
            if (args.rgb_a / "images" / img).is_file() and (args.rgb_b / "images" / img).is_file():
                row["rgb"] = rgb_metrics(args.rgb_a / "images" / img, args.rgb_b / "images" / img)
        rows.append(row)
        lat = row["latent"]
        msg = (f"{sid:24s} cos={lat['cosine']:.4f} relL2={lat['rel_l2']*100:5.2f}% mse={lat['mse']:.4f}")
        if "rgb" in row:
            msg += f"  psnr={row['rgb']['psnr_db']:5.2f}dB corr={row['rgb']['pearson']:.3f}"
        print(msg)

    payload = {"a": str(args.a), "b": str(args.b), "samples": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("wrote", args.output)


if __name__ == "__main__":
    main()
