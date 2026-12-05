"""Pareto frontier: speedup vs text CER on the 30-prompt paired set (3090).

Reads results/taxis30 (clean timings) and results/taxis5/s2-uniform (2-step
collapse point; speedup taken as the step ratio because its run timing was
contended by a shared-GPU job). Writes results/taxis30/pareto.png.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent / "results"


def load(root, name):
    timing = [json.loads(l) for l in (root / name / "samples.jsonl").open(encoding="utf-8")]
    summary = json.loads((root / f"{name}-rgb" / "text_metrics" / "summary.json").read_text(encoding="utf-8"))
    return statistics.median(r["denoise_ms"] for r in timing), summary["all"]["cer"]


def main():
    root = ROOT / "taxis30"
    ref_ms, ref_cer = load(root, "ref")
    points = [("ref (4-step)", 1.0, ref_cer)]
    for name in ("s3-uniform", "s3-b", "vcache", "x0cache", "taylor-a50", "vcache-s1"):
        ms, cer = load(root, name)
        points.append((name, ref_ms / ms, cer))

    per = {
        v: {r["id"]: r for r in map(json.loads, (root / f"{v}-rgb" / "text_metrics" / "per_image.jsonl").open(encoding="utf-8"))}
        for v in ("ref", "s3-b")
    }
    tim = {
        v: {r["id"]: r["denoise_ms"] for r in map(json.loads, (root / v / "samples.jsonl").open(encoding="utf-8"))}
        for v in ("ref", "s3-b")
    }
    prompts = {r["id"]: r for r in map(json.loads, (ROOT.parent / "data" / "paid_latency.jsonl").open(encoding="utf-8"))}
    chars = {i: sum(len(s["text"]) for s in p["target_spans"]) for i, p in prompts.items()}
    edits = chars_sum = 0
    ms_list = []
    for i in per["ref"]:
        v = "s3-b" if chars[i] <= 200 else "ref"
        edits += sum(s["edits"] for s in per[v][i]["spans"])
        chars_sum += sum(s["characters"] for s in per[v][i]["spans"])
        ms_list.append(tim[v][i])
    points.append(("route T=200", ref_ms / statistics.mean(ms_list), edits / chars_sum))

    s2 = ROOT / "taxis5" / "s2-uniform"
    if (s2 / "samples.jsonl").is_file():
        _, cer = load(ROOT / "taxis5", "s2-uniform")
        points.append(("s2-uniform (2-step)*", 2.0, cer))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    label_pos = {
        "ref (4-step)": (1.02, 0.3065, "left"),
        "route T=200": (1.215, 0.3075, "left"),
        "s3-b": (1.40, 0.3125, "left"),
        "s3-uniform": (1.40, 0.3180, "left"),
        "x0cache": (1.40, 0.3235, "left"),
        "vcache": (1.40, 0.3290, "left"),
        "taylor-a50": (1.40, 0.3360, "left"),
        "vcache-s1": (1.36, 0.3620, "left"),
        "s2-uniform (2-step)*": (1.97, 0.3930, "right"),
    }
    for name, speedup, cer in points:
        ax.scatter(speedup, cer, s=60, zorder=3)
        lx, ly, ha = label_pos[name]
        ax.annotate(
            name, xy=(speedup, cer), xytext=(lx, ly), ha=ha, va="center", fontsize=9,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="gray", shrinkA=2, shrinkB=3),
        )
    ax.axhline(ref_cer, color="gray", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("speedup vs 4-step lightning (paired P50, RTX 3090)")
    ax.set_ylabel("text CER (30-prompt set, 105 spans)")
    ax.set_title("T-axis Pareto frontier: speed vs text quality")
    ax.grid(alpha=0.3)
    ax.margins(x=0.18)
    fig.tight_layout()
    fig.savefig(root / "pareto.png", dpi=150)
    for name, speedup, cer in points:
        print(f"{name:24s} {speedup:.2f}x  CER {cer:.3f}")
    print("wrote pareto.png")


if __name__ == "__main__":
    main()