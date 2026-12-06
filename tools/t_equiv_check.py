"""Bit-level latent comparison of two runs (AutoTarget Prop 1 equivalence check).

Usage: python t_equiv_check.py --a runs/taxis30/vcache --b runs/taxis30/x0cache --out equiv.json
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    for fa in sorted((args.a / "latents").glob("*.safetensors")):
        fb = args.b / "latents" / fa.name
        if not fb.exists():
            continue
        xa = load_file(str(fa))["latent"].float()
        xb = load_file(str(fb))["latent"].float()
        diff = (xa - xb).abs()
        rows.append({
            "sample": fa.stem,
            "bit_identical": bool(torch.equal(xa, xb)),
            "max_abs": float(diff.max()),
            "rel_l2": float(diff.norm() / xa.norm()),
        })
    summary = {
        "a": str(args.a), "b": str(args.b), "n": len(rows),
        "bit_identical": sum(r["bit_identical"] for r in rows),
        "max_abs_overall": max((r["max_abs"] for r in rows), default=0.0),
        "max_rel_l2": max((r["rel_l2"] for r in rows), default=0.0),
        "per_sample": rows,
    }
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()