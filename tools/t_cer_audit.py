"""Audit the text-CER scoring chain: how much of the error is real?

Re-scores existing per_image.jsonl records (which carry the raw OCR boxes)
under three regimes, without touching the frozen evaluate_text.py:

  orig    : the published matcher (exact consecutive join, then single-box
            Hungarian fallback) and NFC+whitespace normalization
  rematch : beam-search subset joining (reading order within the chosen
            subset), so interleaved / spatially split lines can be assembled
  punct   : rematch + punctuation-insensitive comparison (Unicode P* stripped)

Usage: python tools/t_cer_audit.py --run results/quality_3090/text30/base [...]
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def depunct(text):
    return "".join(ch for ch in normalize(text) if not unicodedata.category(ch).startswith("P"))


def edit_distance(left, right):
    costs = list(range(len(right) + 1))
    for index, character in enumerate(left, 1):
        updated = [index]
        for column, other in enumerate(right, 1):
            updated.append(min(updated[-1] + 1, costs[column] + 1, costs[column - 1] + (character != other)))
        costs = updated
    return costs[-1]


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def joined(boxes):
    ordered = sorted(boxes, key=lambda b: (center(b["box"])[1], center(b["box"])[0]))
    return "".join(normalize(b["text"]) for b in ordered)


def compact(subset):
    if not subset:
        return False
    boxes = [b["box"] for b in subset]
    merged = [min(b[0] for b in boxes), min(b[1] for b in boxes),
              max(b[2] for b in boxes), max(b[3] for b in boxes)]
    area = (merged[2] - merged[0]) * (merged[3] - merged[1])
    filled = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    return area > 0 and filled / area >= 0.45


def beam_match(target_text, boxes, width=8, depth=6, require_compact=False):
    """Subset beam search: assemble the target from any free boxes."""
    target = normalize(target_text)
    pool = [b for b in boxes if overlap(b["text"], target_text) >= 2]
    if not pool:
        pool = list(boxes)
    states = [(edit_distance(target, normalize(b["text"])), (b,)) for b in pool]
    states.sort(key=lambda s: s[0])
    best = states[0] if states else (len(target), ())
    frontier = states[:width]
    for _ in range(depth - 1):
        nxt = []
        for cost, subset in frontier:
            if cost == 0:
                continue
            used = {id(b) for b in subset}
            for b in pool:
                if id(b) in used:
                    continue
                cand = subset + (b,)
                c = edit_distance(target, joined(cand))
                nxt.append((c, cand))
        if not nxt:
            break
        nxt.sort(key=lambda s: s[0])
        frontier = nxt[:width]
        for cost, subset in frontier:
            if cost < best[0] and (not require_compact or compact(subset)):
                best = (cost, subset)
        if best[0] == 0:
            break
    if require_compact and best[1] and not compact(best[1]):
        best = (len(target), ())
    return best


def overlap(a, b):
    a, b = normalize(a), normalize(b)
    return sum(1 for i in range(len(a) - 1) if a[i:i + 2] in b)


def rescore(record, regime):
    boxes = record["ocr"]
    spans = []
    free = list(boxes)
    for target in record.get("spans", []):
        text = target["target"]
        if regime == "orig":
            match = target["match"]
            predicted = normalize(match["text"]) if match else ""
            norm = normalize
            subset = ()
        else:
            require_compact = regime.startswith("compact")
            cost, subset = beam_match(text, free, require_compact=require_compact)
            raw = "".join(b["text"] for b in sorted(subset, key=lambda b: (center(b["box"])[1], center(b["box"])[0])))
            norm = depunct if regime.endswith("punct") else normalize
            predicted = norm(raw)
            for b in subset:
                free = [x for x in free if id(x) != id(b)]
        t = norm(text)
        p = predicted
        spans.append({"edits": edit_distance(t, p), "characters": len(t), "exact": t == p,
                      "id": target["id"], "target": text, "predicted": p,
                      "subset_boxes": [b["box"] for b in subset]})
    return spans


REGIMES = ("orig", "rematch", "punct", "compact", "compact+punct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--dump", type=Path, help="Write per-span detail jsonl for the compact regime")
    args = parser.parse_args()
    print("| run | orig | rematch | punct | compact | compact+punct |")
    print("|---|---:|---:|---:|---:|---:|")
    dump_rows = []
    for run in args.runs:
        records = [json.loads(l) for l in (run / "per_image.jsonl").open(encoding="utf-8")]
        cells = []
        for regime in REGIMES:
            spans = [s for r in records for s in rescore(r, regime)]
            cer = sum(s["edits"] for s in spans) / sum(s["characters"] for s in spans)
            cells.append(cer)
            if regime == "compact" and args.dump:
                orig = {(r["id"], s["id"]): s for r in records for s in rescore(r, "orig")}
                for r in records:
                    for s in rescore(r, "compact"):
                        o = orig[(r["id"], s["id"])]
                        dump_rows.append({
                            "run": str(run), "id": r["id"], "span": s["id"], "target": s["target"],
                            "orig_edits": o["edits"], "compact_edits": s["edits"],
                            "characters": s["characters"], "predicted": s["predicted"],
                            "boxes": s["subset_boxes"],
                        })
        print(f"| {run.parent.name}/{run.name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    if args.dump:
        args.dump.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dump_rows), encoding="utf-8")
        print(f"dumped {len(dump_rows)} spans -> {args.dump}")


if __name__ == "__main__":
    main()