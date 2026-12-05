"""Freeze paired timing and budgeted quality subsets before examining rental outputs."""

import argparse
import json
import random
from pathlib import Path

from prepare_data import write_rows
from run_baselines import ROOT, load_jsonl, write_json


def round_robin(rows, key, rng):
    strata = {}
    for row in rows:
        strata.setdefault(key(row), []).append(row)
    for values in strata.values():
        rng.shuffle(values)
    result = []
    while any(strata.values()):
        for label in sorted(strata):
            if strata[label]:
                result.append(strata[label].pop())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = random.Random(20261201)
    output = args.output or args.data
    text = load_jsonl(args.data / "text_test.jsonl")
    # Keep glyph minimal pairs together in the timing split.
    groups = {}
    for row in text:
        groups.setdefault(row["group"], []).append(row)
    paired = round_robin(
        list(groups.values()),
        lambda group: (group[0]["language"], "layout" in group[0]["tags"]),
        rng,
    )
    timed = []
    for group in paired:
        if len(timed) + len(group) <= 30:
            timed.extend(group)
        if len(timed) == 30:
            break
    if len(timed) != 30:
        raise ValueError("The timing split needs 30 prompts")
    timed_ids = {row["id"] for row in timed}
    remaining = [row for row in text if row["id"] not in timed_ids]
    geneval = load_jsonl(args.data / "geneval.jsonl")
    geneval_72 = round_robin(geneval, lambda row: row["tags"][0], rng)[:72]
    coco = load_jsonl(args.data / "coco_fid.jsonl")
    rng.shuffle(coco)
    write_rows(output / "paid_latency.jsonl", timed)
    write_rows(output / "paid_text_remaining.jsonl", remaining)
    write_rows(output / "paid_geneval72.jsonl", geneval_72)
    write_rows(output / "paid_coco128.jsonl", coco[:128])
    write_json(output / "paid_sets.json", {
        "selection_rng_seed": 20261201,
        "latent_seed": 42,
        "latency_prompts": len(timed),
        "remaining_text_prompts": len(remaining),
        "geneval_prompts": len(geneval_72),
        "coco_prompts": 128,
        "notes": [
            "The latency outputs can be reused for text evaluation.",
            "GenEval-72 and Clean-FID-128 are budgeted subsets. Report limited coverage explicitly.",
            "The full protocol may use additional seeds when paid time and budget permit.",
        ],
    })
    print(json.dumps({"latency": len(timed), "text_remaining": len(remaining), "geneval": len(geneval_72), "coco": 128}))


if __name__ == "__main__":
    main()
