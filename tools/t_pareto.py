"""Pareto frontier: speedup vs v2 span error rate on the 30-prompt paired set (3090).

v2 scoring (order-free span coverage, punct-normalized; see TEXT_METRICS_V2.md).
Reads results/t_axis/step_confirm30 timings + results/text_scoring/v2 summaries; s2-uniform speedup is
the step ratio (its run timing was contended by a shared-GPU job).
Writes results/t_axis/step_confirm30/pareto.png.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent / "results"
V2 = ROOT / "text_scoring" / "v2"


def load(name):
    timing = [json.loads(l) for l in (ROOT / "t_axis" / "step_confirm30" / name / "samples.jsonl").open(encoding="utf-8")]
    summary = json.loads((V2 / f"{name}-rgb" / "text_metrics" / "summary.json").read_text(encoding="utf-8"))
    return statistics.median(r["denoise_ms"] for r in timing), 1.0 - summary["span_accuracy"]


def main():
    ref_ms, ref_err = load("ref")
    points = [("ref (4-step)", 1.0, ref_err)]
    for name in ("s3-uniform", "s3-b", "vcache", "x0cache", "taylor-a50", "vcache-s1"):
        ms, err = load(name)
        points.append((name, ref_ms / ms, err))

    per = {
        v: {r["id"]: r for r in map(json.loads, (V2 / f"{v}-rgb" / "text_metrics" / "per_image.jsonl").open(encoding="utf-8"))}
        for v in ("ref", "s3-b")
    }
    tim = {
        v: {r["id"]: r["denoise_ms"] for r in map(json.loads, (ROOT / "t_axis" / "step_confirm30" / v / "samples.jsonl").open(encoding="utf-8"))}
        for v in ("ref", "s3-b")
    }
    prompts = {r["id"]: r for r in map(json.loads, (ROOT.parent / "data" / "paid_latency.jsonl").open(encoding="utf-8"))}
    chars = {i: sum(len(s["text"]) for s in p["target_spans"]) for i, p in prompts.items()}
    correct = total = 0
    ms_list = []
    for i in per["ref"]:
        v = "s3-b" if chars[i] <= 200 else "ref"
        correct += sum(s["span_correct"] for s in per[v][i]["spans_v2"])
        total += len(per[v][i]["spans_v2"])
        ms_list.append(tim[v][i])
    points.append(("route T=200", ref_ms / statistics.mean(ms_list), 1.0 - correct / total))

    s2 = ROOT / "t_axis" / "step2_90set" / "s2-uniform"
    if (s2 / "samples.jsonl").is_file():
        summary = json.loads((V2 / "s2-uniform-rgb" / "text_metrics" / "summary.json").read_text(encoding="utf-8"))
        points.append(("s2-uniform (2-step)*", 2.0, 1.0 - summary["span_accuracy"]))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    label_pos = {
        "ref (4-step)": (1.02, 0.040, "left"),
        "route T=200": (1.02, 0.105, "left"),
        "x0cache": (1.42, 0.060, "left"),
        "vcache": (1.42, 0.068, "left"),
        "s3-b": (1.42, 0.080, "left"),
        "s3-uniform": (1.42, 0.088, "left"),
        "taylor-a50": (1.42, 0.096, "left"),
        "vcache-s1": (1.42, 0.143, "left"),
        "s2-uniform (2-step)*": (1.97, 0.216, "right"),
    }
    for name, speedup, err in points:
        ax.scatter(speedup, err, s=60, zorder=3)
        lx, ly, ha = label_pos[name]
        ax.annotate(
            name, xy=(speedup, err), xytext=(lx, ly), ha=ha, va="center", fontsize=9,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="gray", shrinkA=2, shrinkB=3),
        )
    ax.axhline(ref_err, color="gray", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("speedup vs 4-step lightning (paired P50, RTX 3090)")
    ax.set_ylabel("span error rate (1 - span_accuracy, v2, 30-prompt set, 105 spans)")
    ax.set_title("T-axis Pareto frontier (v2 scoring): speed vs text quality")
    ax.grid(alpha=0.3)
    ax.margins(x=0.18)
    fig.tight_layout()
    fig.savefig(ROOT / "t_axis" / "step_confirm30" / "pareto.png", dpi=150)
    for name, speedup, err in points:
        print(f"{name:24s} {speedup:.2f}x  span_err {err:.3f}")
    print("wrote pareto.png")


if __name__ == "__main__":
    main()