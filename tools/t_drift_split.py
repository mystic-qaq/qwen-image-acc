"""Analyze the text-vs-background drift split (background-cache feasibility).

Reads results/t_axis/drift/token_drift/drift_split.jsonl (server batch 9) and
cross-checks rel_l1_all against the earlier whole-grid profile-lightning run.
Prints per-step / per-block / per-prompt tables and writes drift_split_summary.md.

Usage:
    python tools/t_drift_split.py
"""

import collections
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "results" / "t_axis" / "drift"


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def main():
    rows = load(D / "token_drift" / "drift_split.jsonl")
    old = {(r["id"], r["step"], r["block"]): r["rel_l1"]
           for r in load(D / "profile-lightning" / "drift.jsonl") if "rel_l1" in r}

    diffs = [abs(r["rel_l1_all"] - old[(r["id"], r["step"], r["block"])]) /
             max(old[(r["id"], r["step"], r["block"])], 1e-9)
             for r in rows if (r["id"], r["step"], r["block"]) in old]
    sanity = f"rel_l1_all vs old whole-grid profile: n={len(diffs)}, max rel diff={max(diffs):.2e}"

    L = [sanity, ""]
    by_step = collections.defaultdict(list)
    by_block = collections.defaultdict(list)
    by_id = collections.defaultdict(list)
    for r in rows:
        by_step[r["step"]].append(r)
        by_block[r["block"]].append(r)
        by_id[r["id"]].append(r)

    L.append("## 按步（32 块 × 8 prompt 平均）")
    L.append("| step | rel-L1 text | rel-L1 bg | bg/text | cos text | cos bg |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s in sorted(by_step):
        g = by_step[s]
        t = st.mean(r["rel_l1_text"] for r in g)
        b = st.mean(r["rel_l1_bg"] for r in g)
        L.append(f"| {s} | {t:.3f} | {b:.3f} | {b/t:.2f} | "
                 f"{st.mean(r['cosine_text'] for r in g):.3f} | {st.mean(r['cosine_bg'] for r in g):.3f} |")
    L.append("")

    L.append("## 按块（step 1–3 平均；bg/text < 0.5 的块加 *）")
    L.append("| block | rel-L1 text | rel-L1 bg | bg/text |")
    L.append("|---|---:|---:|---:|")
    for b in sorted(by_block):
        g = by_block[b]
        t = st.mean(r["rel_l1_text"] for r in g)
        bg = st.mean(r["rel_l1_bg"] for r in g)
        mark = " *" if bg / t < 0.5 else ""
        L.append(f"| {b} | {t:.3f} | {bg:.3f} | {bg/t:.2f}{mark} |")
    L.append("")

    L.append("## 按 prompt")
    L.append("| id | text_frac | rel-L1 text | rel-L1 bg | bg/text |")
    L.append("|---|---:|---:|---:|---:|")
    for i in by_id:
        g = by_id[i]
        t = st.mean(r["rel_l1_text"] for r in g)
        bg = st.mean(r["rel_l1_bg"] for r in g)
        L.append(f"| {i} | {g[0]['text_frac']:.3f} | {t:.3f} | {bg:.3f} | {bg/t:.2f} |")

    text = "\n".join(L) + "\n"
    print(text)
    (D / "drift_split_summary.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()