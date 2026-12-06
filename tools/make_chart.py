# -*- coding: utf-8 -*-
"""Latency chart for the 4090 baseline report."""

import json
import statistics as st
from pathlib import Path

try:
    import matplotlib
except ImportError:
    raise SystemExit(
        "make_chart.py 需要 matplotlib（推理环境里没有，所以没进依赖锁）：\n"
        "    pip install matplotlib"
    )
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
LAT = "speed_4090/records"
ORDER = ["base", "base-25", "base-16", "base-8", "turbo", "lightning", "dbcache", "taylorseer", "fp8"]
STEPS = {"base": 40, "base-25": 25, "base-16": 16, "base-8": 8, "turbo": 8,
         "lightning": 4, "dbcache": 40, "taylorseer": 40, "fp8": 40}
LABEL = {"base": "Base 40步", "base-25": "Base 25步", "base-16": "Base 16步", "base-8": "Base 8步",
         "turbo": "Turbo 8步", "lightning": "Lightning 4步", "dbcache": "DBCache",
         "taylorseer": "DBCache+Taylor", "fp8": "FP8 W8A8"}

for cand in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(cand == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False


def load(preset):
    f = OUT / LAT / preset / "samples.jsonl"
    if not f.is_file():
        return None
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r["denoise_ms"] for r in rows] or None


data = {p: load(p) for p in ORDER}
data = {p: v for p, v in data.items() if v}
if "base" not in data:
    raise SystemExit("no base data")
base_p50 = st.median(data["base"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

items = sorted(data.items(), key=lambda kv: st.median(kv[1]))
labels = [LABEL[p] for p, _ in items]
vals = [st.median(v) / 1000 for _, v in items]
bars = ax1.barh(range(len(items)), vals, color="#2f7ed8")
bars[-1].set_color("#c0392b")
for i, (v, (p, _)) in enumerate(zip(vals, items)):
    sp = base_p50 / (v * 1000)
    ax1.text(v + 0.25, i, f"{v:.2f}s  ({sp:.2f}×)", va="center", fontsize=10)
ax1.set_yticks(range(len(items)))
ax1.set_yticklabels(labels, fontsize=10)
ax1.invert_yaxis()
ax1.set_xlabel("去噪 P50 延迟（秒，1024²，30 条配对集）", fontsize=10)
ax1.set_title("单张 RTX 4090 各配置去噪延迟", fontsize=12)
ax1.set_xlim(0, max(vals) * 1.32)
ax1.grid(axis="x", alpha=0.3)

scaling = [("base-8", 8), ("base-16", 16), ("base-25", 25), ("base", 40)]
xs, ys = [], []
for p, s in scaling:
    if p in data:
        xs.append(s)
        ys.append(st.median(data[p]) / 1000)
ax2.plot(xs, ys, "o-", color="#2f7ed8", label="Base 减步（实测）")
if xs:
    k = ys[0] / xs[0]
    ax2.plot([min(xs), 40], [k * min(xs), k * 40], "--", color="#7f8c8d", lw=1,
             label=f"线性拟合 {k:.2f} s/步")
for p, s, c in (("turbo", 8, "#e67e22"), ("lightning", 4, "#27ae60")):
    if p in data:
        ax2.plot([s], [st.median(data[p]) / 1000], "s", ms=9, color=c, label=LABEL[p])
ax2.set_xlabel("调度步数", fontsize=10)
ax2.set_ylabel("去噪 P50 延迟（秒）", fontsize=10)
ax2.set_title("延迟与步数严格线性（每步成本恒定）", fontsize=12)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=9)

fig.tight_layout()
target = OUT / "speed_4090" / "latency_4090.png"
fig.savefig(target, dpi=170)
print("wrote", target)
