"""Summarize T-axis Tier 1 runs: paired speed vs ref + OCR quality.

Reads results/t_axis/step_debug8/<variant>/samples.jsonl and
results/t_axis/step_debug8/<variant>-rgb/text_metrics/summary.json (copied back from the
3090 server). Prints a markdown table; no hand-entered numbers.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

ORDER = ["ref", "s3-uniform", "s3-trunc", "s3-b", "vcache", "x0cache", "taylor-a50", "taylor-a100"]


def load_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def paired_bootstrap(base, cand, rounds=2000, seed=0):
    rng = random.Random(seed)
    n = len(base)
    ratios = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        b = statistics.median(base[i] for i in idx)
        c = statistics.median(cand[i] for i in idx)
        ratios.append(b / c)
    ratios.sort()
    return ratios[int(0.025 * rounds)], ratios[int(0.975 * rounds)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "t_axis" / "step_debug8")
    parser.add_argument("--variants", nargs="*", default=ORDER)
    args = parser.parse_args()

    timings = {}
    for variant in args.variants:
        path = args.root / variant / "samples.jsonl"
        if not path.is_file():
            continue
        rows = load_jsonl(path)
        timings[variant] = {row["id"]: row["denoise_ms"] for row in rows}
    if "ref" not in timings:
        raise SystemExit("ref run missing; cannot pair")
    ref = timings["ref"]

    print("| 变体 | P50 秒 | 加速比 vs ref | 95% CI | CER | zh CER | en CER | 完全匹配 | 漏字率 | HPSv2.1 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for variant in args.variants:
        if variant not in timings:
            continue
        cand = timings[variant]
        ids = sorted(set(ref) & set(cand))
        base_vals = [ref[i] for i in ids]
        cand_vals = [cand[i] for i in ids]
        p50 = statistics.median(cand_vals) / 1000
        speedup = statistics.median(base_vals) / statistics.median(cand_vals)
        lo, hi = paired_bootstrap(base_vals, cand_vals)
        summary_path = args.root / f"{variant}-rgb" / "text_metrics" / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            overall = summary["all"]
            langs = summary.get("languages", {})
            zh = langs.get("zh", {}).get("cer")
            en = langs.get("en", {}).get("cer")
            quality = (
                f"{overall['cer']:.3f} | {zh:.3f} | {en:.3f} | "
                f"{overall['exact_span_rate']:.3f} | {overall['missing_span_rate']:.3f}"
            )
        else:
            quality = "— | — | — | — | —"
        hps_path = args.root / f"{variant}-rgb" / "hps.json"
        hps = "—"
        if hps_path.is_file():
            hps = f"{json.loads(hps_path.read_text(encoding='utf-8'))['hpsv2.1']:.4f}"
        print(f"| {variant} | {p50:.2f} | {speedup:.2f}× | {lo:.2f}–{hi:.2f} | {quality} | {hps} |")

    print("\n逐题 CER（per_image.jsonl 的 spans edits/characters 汇总）：")
    per_image = {}
    for variant in args.variants:
        path = args.root / f"{variant}-rgb" / "text_metrics" / "per_image.jsonl"
        if path.is_file():
            rows = {}
            for row in load_jsonl(path):
                edits = sum(span["edits"] for span in row["spans"])
                chars = sum(span["characters"] for span in row["spans"])
                rows[row["id"]] = edits / chars if chars else None
            per_image[variant] = rows
    if per_image:
        ids = sorted(next(iter(per_image.values())))
        header = "| id | " + " | ".join(per_image) + " |"
        print(header)
        print("|---|" + "---:|" * len(per_image))
        for sample in ids:
            cells = []
            for variant in per_image:
                value = per_image[variant].get(sample)
                cells.append(f"{value:.3f}" if value is not None else "—")
            print(f"| {sample} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()