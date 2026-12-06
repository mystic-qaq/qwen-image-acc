"""Tier 2 leave-stage-cached sensitivity: CER and PSNR cost per (step, stage).

Reads results/t_axis/stage_scan/s<step>-g<stage>-rgb/text_metrics/summary.json and an
optional psnr.json (computed server-side against the debug8 ref images).
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "t_axis" / "stage_scan")
    parser.add_argument("--ref", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "t_axis" / "step_debug8" / "ref-rgb")
    args = parser.parse_args()

    ref_summary = json.loads((args.ref / "text_metrics" / "summary.json").read_text(encoding="utf-8"))
    ref_cer = ref_summary["all"]["cer"]
    psnr = {}
    psnr_path = args.root / "psnr.json"
    if psnr_path.is_file():
        psnr = json.loads(psnr_path.read_text(encoding="utf-8"))

    print(f"ref debug8 CER = {ref_cer:.3f}")
    print("| step | stage(blocks) | CER | ΔCER | en CER | 完全匹配 | PSNR vs ref |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for step in (2, 3):
        for stage in range(8):
            name = f"s{step}-g{stage}"
            summary_path = args.root / f"{name}-rgb" / "text_metrics" / "summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            cer = summary["all"]["cer"]
            en = summary.get("languages", {}).get("en", {}).get("cer", float("nan"))
            exact = summary["all"]["exact_span_rate"]
            pixels = psnr.get(name)
            pixel_cell = f"{pixels:.2f}" if pixels is not None else "—"
            blocks = f"{stage*4}-{stage*4+3}"
            print(f"| {step} | {blocks} | {cer:.3f} | {cer-ref_cer:+.3f} | {en:.3f} | {exact:.3f} | {pixel_cell} |")


if __name__ == "__main__":
    main()