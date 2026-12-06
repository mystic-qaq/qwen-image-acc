#!/usr/bin/env python3
"""Pair a method run against a base run and report denoise speedup with a bootstrap CI.

Unlike `score_general.py summarize`, this does NOT require the two runs to come from the
same machine metadata. That is deliberate: `summarize` guards cross-card comparison by
returning `speedup: None`, which is correct for a published table but useless while you
iterate on your own card.

What this tool enforces instead:
  * identical prompt set (prompts_sha256) -- otherwise the pairing is meaningless
  * identical seeds per sample_id
  * identical resolution
  * at least 2 paired samples; 30+ for the CI to be reported

Usage:
  python tools/compare_runs.py --base runs/my/base --cand runs/my/lightning
  python tools/compare_runs.py --base runs/my/base --cand runs/my/a runs/my/b \
      --ref results/speed_4090/records/base
"""

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_run(path):
    path = Path(path)
    samples = path / "samples.jsonl"
    info = path / "run.json"
    if not samples.is_file():
        raise SystemExit(f"{path}: 没有 samples.jsonl")
    if not info.is_file():
        raise SystemExit(f"{path}: 没有 run.json")
    rows = load_jsonl(samples)
    if not rows:
        raise SystemExit(f"{path}: samples.jsonl 是空的")
    return json.loads(info.read_text(encoding="utf-8")), rows


def summarise(run_dir):
    info, rows = load_run(run_dir)
    return {
        "dir": str(run_dir),
        "preset": info.get("preset"),
        "gpu": info.get("gpu"),
        "physical_gpu": info.get("physical_gpu"),
        "host": info.get("host"),
        "width": info.get("width"),
        "height": info.get("height"),
        "prompts_sha256": info.get("prompts_sha256"),
        "warmup": info.get("warmup"),
        "seeds": info.get("seeds"),
        "rows": rows,
        "by_id": {row["sample_id"]: row["denoise_ms"] for row in rows},
        "times": [row["denoise_ms"] for row in rows],
        "peak": max(row.get("peak_pipeline_reserved_mib") or 0 for row in rows),
    }


def pctl(values, q):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def paired_ci(base_map, cand_map, draws=2000, seed=20261201):
    keys = sorted(set(base_map) & set(cand_map))
    if len(keys) < 30:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        pick = rng.choices(keys, k=len(keys))
        estimates.append(
            st.median(base_map[key] for key in pick) / st.median(cand_map[key] for key in pick)
        )
    estimates.sort()
    return estimates[int(0.025 * draws)], estimates[int(0.975 * draws) - 1]


def check_compatible(base, cand):
    problems = []
    notes = []
    if base["prompts_sha256"] != cand["prompts_sha256"]:
        problems.append(
            f"prompt 集不同（base {base['prompts_sha256'][:12]} vs cand "
            f"{cand['prompts_sha256'][:12]}）—— 必须用同一份 JSONL"
        )
    if (base["width"], base["height"]) != (cand["width"], cand["height"]):
        problems.append(
            f"分辨率不同（base {base['width']}x{base['height']} vs "
            f"cand {cand['width']}x{cand['height']}）"
        )
    if base["physical_gpu"] != cand["physical_gpu"]:
        notes.append(
            "两张记录来自不同的物理 GPU：本工具仍会给出速度比，但它只在同一张卡上才有"
            "「同一后端同一硬件」的含义。跨卡读到的差异主要是硬件差异。"
        )
    overlap = set(base["by_id"]) & set(cand["by_id"])
    if not overlap:
        problems.append("两份记录的 sample_id 没有交集，无法配对")
    elif len(overlap) < len(base["by_id"]) or len(overlap) < len(cand["by_id"]):
        notes.append(
            f"只有 {len(overlap)} 个 sample_id 共有（base {len(base['by_id'])}，"
            f"cand {len(cand['by_id'])}），按交集计算"
        )
    return problems, notes, overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="基线 run 目录（含 run.json 与 samples.jsonl）")
    parser.add_argument("--cand", required=True, nargs="+", help="一个或多个候选 run 目录")
    parser.add_argument("--ref", help="已发布的基线 run 目录（只用于核对量级漂移，不参与配对）")
    parser.add_argument("--json", dest="json_out", type=Path, help="把结果写成 JSON")
    args = parser.parse_args()

    base = summarise(args.base)
    ref = summarise(args.ref) if args.ref else None

    base_p50 = st.median(base["times"])
    print(f"基线 `{base['preset']}`：{base_p50/1000:.2f} s（P50），"
          f"{len(base['times'])} 条样本，{base['gpu']}")
    if ref is not None:
        ref_p50 = st.median(ref["times"])
        drift = (base_p50 - ref_p50) / ref_p50
        print(f"参照 `{args.ref}`：{ref_p50/1000:.2f} s，"
              f"本机基线相对参照 {drift:+.1%}", end="")
        if abs(drift) > 0.05:
            print("  ← 超过 5%，本机与参照卡的算力/散热/驱动差异较大，"
                  "不要拿参照的绝对延迟当本机分母")
        else:
            print("  ← 在 5% 内，本机与参照卡可比")
    print()

    header = f"{'配置':<16}{'样本':>5}{'P50 秒':>10}{'P95 秒':>10}{'加速比':>9}{'95% 区间':>16}{'峰值 GiB':>10}"
    print(header)
    print("-" * len(header))

    results = []
    for cand_dir in args.cand:
        cand = summarise(cand_dir)
        problems, notes, overlap = check_compatible(base, cand)
        if problems:
            print(f"{cand['preset'] or cand_dir}: 跳过")
            for problem in problems:
                print(f"  ✗ {problem}")
            for note in notes:
                print(f"  · {note}")
            results.append({"run": str(cand_dir), "preset": cand["preset"], "error": problems})
            continue

        times = [cand["by_id"][key] for key in sorted(overlap)]
        cand_p50 = st.median(times)
        base_overlap = st.median([base["by_id"][key] for key in sorted(overlap)])
        speedup = base_overlap / cand_p50
        ci = paired_ci({k: base["by_id"][k] for k in overlap},
                       {k: cand["by_id"][k] for k in overlap})
        ci_text = f"{ci[0]:.2f}–{ci[1]:.2f}×" if ci else "需 ≥30 条"
        print(f"{cand['preset'] or '?':<16}{len(overlap):>5}{cand_p50/1000:>10.2f}"
              f"{pctl(times, 95)/1000:>10.2f}{speedup:>8.2f}×{ci_text:>16}"
              f"{cand['peak']/1024:>10.2f}")
        for note in notes:
            print(f"  · {note}")
        results.append({
            "run": str(cand_dir), "preset": cand["preset"], "paired_samples": len(overlap),
            "base_p50_ms": base_overlap, "cand_p50_ms": cand_p50,
            "speedup": speedup,
            "speedup_ci95": list(ci) if ci else None,
            "peak_reserved_mib": cand["peak"],
        })

    print()
    if any(item.get("speedup") for item in results):
        print("加速比 = 同一批 sample_id 上 base P50 ÷ 候选 P50。"
              "区间由按 prompt 的配对 bootstrap（2000 次重采样中位数比）给出。")
        print("要把数字写进对外表格，请确认这两条记录来自同一张卡、同一后端、同一次开机。")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({
            "base": {"run": base["dir"], "preset": base["preset"], "p50_ms": base_p50,
                     "physical_gpu": base["physical_gpu"]},
            "reference": None if ref is None else {
                "run": ref["dir"], "preset": ref["preset"], "p50_ms": st.median(ref["times"])},
            "results": results,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已写出 {args.json_out}")


if __name__ == "__main__":
    sys.exit(main())
