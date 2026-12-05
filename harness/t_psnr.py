"""Mean PSNR of each <name>-rgb run against a reference run's images.

Usage: python t_psnr.py --root runs/taxis2 --ref runs/taxis/ref-rgb
Writes <root>/psnr.json {name: mean_psnr_db}.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for run in sorted(args.root.glob("*-rgb")):
        name = run.name[:-4]
        psnrs = []
        for ref_image in sorted((args.ref / "images").glob("*.png")):
            candidate = run / "images" / ref_image.name
            if not candidate.is_file():
                continue
            a = np.asarray(Image.open(ref_image), dtype=np.float64)
            b = np.asarray(Image.open(candidate), dtype=np.float64)
            mse = ((a - b) ** 2).mean()
            psnrs.append(10 * np.log10(255**2 / mse) if mse > 0 else 99.0)
        if psnrs:
            result[name] = float(np.mean(psnrs))
            print(f"{name}: {result[name]:.2f} dB ({len(psnrs)} images)", flush=True)
    (args.root / "psnr.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()