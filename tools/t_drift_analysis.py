"""Aggregate block-delta drift profiles into (step x block) tables.

Reads results/t_axis/drift/profile-<preset>/drift.jsonl (copied from the server),
writes drift_<preset>.csv and prints the most cache-stable (step, block) pairs.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def aggregate(root, preset):
    rows = load_jsonl(root / f"profile-{preset}" / "drift.jsonl")
    groups = defaultdict(list)
    for row in rows:
        if "rel_l1" in row:
            groups[(row["step"], row["block"])].append((row["rel_l1"], row["cosine"]))
    table = {
        key: (sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals))
        for key, vals in groups.items()
    }
    out = root / f"drift_{preset}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "block", "mean_rel_l1", "mean_cosine"])
        for (step, block), (rel, cos) in sorted(table.items()):
            writer.writerow([step, block, f"{rel:.6f}", f"{cos:.6f}"])
    return table, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "t_axis" / "drift")
    args = parser.parse_args()

    for preset in ("lightning", "base"):
        if not (args.root / f"profile-{preset}" / "drift.jsonl").is_file():
            continue
        table, out = aggregate(args.root, preset)
        steps = sorted({key[0] for key in table})
        blocks = sorted({key[1] for key in table})
        print(f"\n== {preset}: mean relative L1 drift, rows=step, cols=block ==")
        print("step | " + " ".join(f"{b:>5d}" for b in blocks))
        for step in steps:
            cells = " ".join(f"{table[(step, b)][0]:5.3f}" if (step, b) in table else "    -" for b in blocks)
            print(f"{step:>4d} | {cells}")
        ranked = sorted(table.items(), key=lambda item: item[1][0])
        print(f"most stable 16 (step, block) pairs -> {out.name}:")
        for (step, block), (rel, cos) in ranked[:16]:
            print(f"  step {step} block {block:2d}: rel_l1={rel:.4f} cos={cos:.4f}")


if __name__ == "__main__":
    main()