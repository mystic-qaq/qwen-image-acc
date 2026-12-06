"""Text scoring v2: order-free span coverage + punctuation-normalized CER.

Fixes the two dominant artifacts identified in results/reports/TEXT_CER_AUDIT.md:
  * v1 required OCR boxes to join consecutively in global reading order, so
    interleaved bubbles / split label+number panels were scored as full errors;
  * v1 kept punctuation, so quote-glyph style differences counted as errors.

v2 metrics per target span:
  span_correct : the punctuation-normalized target can be assembled exactly
                 from a compact subset of OCR boxes (order-free within subset)
  cer_punct    : edit distance on punctuation-normalized strings, diagnostic

Reads v1 per_image.jsonl (which stores the raw OCR boxes); never re-runs OCR.
The frozen evaluate_text.py is untouched. Gold regression labels from the
human audit (results/text_scoring/audit/audit_gold.jsonl) are checked with --gold.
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


def overlap(a, b):
    a, b = normalize(a), normalize(b)
    return sum(1 for i in range(len(a) - 1) if a[i:i + 2] in b)


def compact(subset):
    if not subset:
        return False
    boxes = [b["box"] for b in subset]
    merged = [min(b[0] for b in boxes), min(b[1] for b in boxes),
              max(b[2] for b in boxes), max(b[3] for b in boxes)]
    area = (merged[2] - merged[0]) * (merged[3] - merged[1])
    filled = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    return area > 0 and filled / area >= 0.45


def pieces(box):
    """Contiguous whitespace-token runs of a box: OCR sometimes merges adjacent
    panels into one box ("750 757"); a target may legitimately cover one run."""
    tokens = box["text"].split()
    runs = []
    for i in range(len(tokens)):
        for j in range(i + 1, min(len(tokens), i + 3) + 1):
            runs.append({"text": " ".join(tokens[i:j]), "box": box["box"],
                         "src": id(box), "range": (i, j)})
    if len(tokens) > 3:
        runs.append({"text": box["text"], "box": box["box"], "src": id(box), "range": (0, len(tokens))})
    return runs or [{"text": box["text"], "box": box["box"], "src": id(box), "range": (0, 1)}]


def disjoint(subset):
    seen = {}
    for p in subset:
        lo, hi = p["range"]
        for a, b in seen.get(p["src"], ()):
            if lo < b and a < hi:
                return False
        seen.setdefault(p["src"], []).append((lo, hi))
    return True


def assemble(target_text, boxes, width=6, depth=5, used=None):
    used = used or {}
    target = depunct(target_text)
    pool = [p for b in boxes for p in pieces(b)
            if overlap(p["text"], target_text) >= 2
            or depunct(p["text"]) in target or target in depunct(p["text"])]
    if not pool:
        pool = [p for b in boxes for p in pieces(b)]

    def free(p):
        lo, hi = p["range"]
        return all(not (lo < b and a < hi) for a, b in used.get(p["src"], ()))

    pool = [p for p in pool if free(p)]
    states = sorted(
        ((edit_distance(target, depunct(p["text"])), (p,)) for p in pool),
        key=lambda s: s[0],
    )
    best = states[0] if states else (len(target), ())
    frontier = states[:width]
    for _ in range(depth - 1):
        nxt = []
        for cost, subset in frontier:
            if cost == 0:
                continue
            for p in pool:
                cand = subset + (p,)
                if not disjoint(cand):
                    continue
                joined = "".join(depunct(x["text"]) for x in sorted(cand, key=lambda x: (center(x["box"])[1], center(x["box"])[0])))
                nxt.append((edit_distance(target, joined), cand))
        if not nxt:
            break
        nxt.sort(key=lambda s: s[0])
        frontier = nxt[:width]
        for cost, subset in frontier:
            if cost < best[0] and compact(subset):
                best = (cost, subset)
        if best[0] == 0:
            break
    if best[1] and not compact(best[1]):
        best = (len(target), ())
    return best


def score_record(record):
    boxes = list(record["ocr"])
    used = {}
    spans = []
    for target in record.get("spans", []):
        text = target["target"]
        cost, subset = assemble(text, boxes, used=used)
        for p in subset:
            used.setdefault(p["src"], []).append(p["range"])
        spans.append({
            "id": target["id"], "target": text,
            "span_correct": cost == 0,
            "edits": cost, "characters": len(depunct(text)),
        })
    return spans


def aggregate(records):
    spans = [s for r in records for s in r["spans_v2"]]
    chars = sum(s["characters"] for s in spans)
    return {
        "images": len(records), "target_spans": len(spans), "characters": chars,
        "span_accuracy": sum(s["span_correct"] for s in spans) / len(spans) if spans else None,
        "cer_punct": sum(s["edits"] for s in spans) / chars if chars else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    gold = {}
    if args.gold:
        for line in args.gold.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            gold[(row["run"], row["id"], row["span"])] = row["recoverable_from_ocr"]
    agree = disagree = 0
    mismatches = []
    print("| run | spans | span_accuracy | cer_punct |")
    print("|---|---:|---:|---:|")
    for run in args.runs:
        records = [json.loads(l) for l in (run / "per_image.jsonl").open(encoding="utf-8")]
        for record in records:
            record["spans_v2"] = score_record(record)
            if gold:
                key_run = str(run).replace(chr(92), "/")
                for span in record["spans_v2"]:
                    label = gold.get((key_run, record["id"], span["id"]))
                    if label is None:
                        continue
                    if label == span["span_correct"]:
                        agree += 1
                    else:
                        disagree += 1
                        mismatches.append((key_run, record["id"], span["id"], label, span["span_correct"]))
        summary = aggregate(records)
        out_dir = args.out / run.parent.name / run.name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "per_image.jsonl").write_text(
            "".join(json.dumps({k: r[k] for k in ("sample_id", "id", "spans_v2")}, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        print(f"| {run.parent.name}/{run.name} | {summary['target_spans']} | {summary['span_accuracy']:.3f} | {summary['cer_punct']:.3f} |")
    if gold:
        print(f"\ngold regression: agree={agree} disagree={disagree}")
        for m in mismatches:
            print("  MISMATCH", m)


if __name__ == "__main__":
    main()