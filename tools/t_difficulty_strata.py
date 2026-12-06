"""Difficulty-axis stratification of the 90-prompt set (zero GPU, from records).

Three tables: (1) glyph-size tertiles (size proxy = sqrt(box area / chars),
line-count invariant); (2) language x size (does language survive size control?);
(3) scenario category (tags from data/text_test.jsonl).
Reads v1 boxes (t_axis/step2_90set/*-rgb) + v2 judgments (text_scoring/v2).
"""

import collections
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"


def load(p):
    return {r["id"]: r for r in map(json.loads, p.open(encoding="utf-8"))}


def glyph_px(match):
    if not match or not match.get("box"):
        return None
    x1, y1, x2, y2 = match["box"]
    n = max(1, len(match["text"].replace(" ", "")))
    return math.sqrt((x2 - x1) * (y2 - y1) / n)


def main():
    v1 = load(ROOT / "t_axis/step2_90set/ref-90-rgb/text_metrics/per_image.jsonl")
    vr = load(ROOT / "text_scoring/v2/ref-90-rgb/text_metrics/per_image.jsonl")
    vs = load(ROOT / "text_scoring/v2/s3-b-90-rgb/text_metrics/per_image.jsonl")
    tags = {r["id"]: r.get("tags", []) for r in map(json.loads, (ROOT.parent / "data/text_test.jsonl").open(encoding="utf-8"))}
    cats = ("sign", "label", "print", "webpage", "slide", "poster", "caption", "dialogue")

    rows = []
    for i in v1:
        for sp, s2 in zip(v1[i]["spans"], vr[i]["spans_v2"]):
            ok_s = next(x for x in vs[i]["spans_v2"] if x["id"] == sp["id"])["span_correct"]
            rows.append((i, glyph_px(sp.get("match")), s2["span_correct"], ok_s))

    lt = sorted(r[1] for r in rows if r[1] and not r[0].startswith("layout"))
    t1, t2 = lt[len(lt) // 3], lt[2 * len(lt) // 3]
    print(f"glyph-size tertile cuts (px): {t1:.1f} / {t2:.1f}")

    def stratum(g):
        return "small" if g <= t1 else ("mid" if g <= t2 else "large")

    print("\n== size tertiles (longtext only) ==")
    st = collections.defaultdict(lambda: [0, 0, 0])
    for i, g, a, b in rows:
        if not g or i.startswith("layout"):
            continue
        x = st[stratum(g)]
        x[0] += 1
        x[1] += a
        x[2] += b
    for s in ("small", "mid", "large"):
        n, a, b = st[s]
        print(f"{s:6s} n={n:3d} ref={a/n:.3f} s3b={b/n:.3f} delta={(b-a)/n:+.3f}")

    print("\n== language x size ==")
    st = collections.defaultdict(lambda: [0, 0, 0])
    for i, g, a, b in rows:
        if not g or i.startswith("layout"):
            continue
        x = st[("en" if "_en_" in i else "zh", stratum(g))]
        x[0] += 1
        x[1] += a
        x[2] += b
    for lang in ("en", "zh"):
        for s in ("small", "mid", "large"):
            n, a, b = st[(lang, s)]
            if n:
                print(f"{lang} {s:6s} n={n:3d} ref={a/n:.3f} s3b={b/n:.3f} delta={(b-a)/n:+.3f}")

    print("\n== scenario category ==")
    st = collections.defaultdict(lambda: [0, 0, 0])
    for i, g, a, b in rows:
        cat = next((t for t in tags[i] if t in cats), "layout")
        x = st[cat]
        x[0] += 1
        x[1] += a
        x[2] += b
    for cat, (n, a, b) in sorted(st.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        print(f"{cat:9s} n={n:3d} ref={a/n:.3f} s3b={b/n:.3f} delta={(b-a)/n:+.3f}")

    med = collections.defaultdict(list)
    for i, g, _, _ in rows:
        if g:
            med["layout" if i.startswith("layout") else ("en" if "_en_" in i else "zh")].append(g)
    print("\nmedian glyph px:", {k: round(statistics.median(v), 1) for k, v in sorted(med.items())})


if __name__ == "__main__":
    main()