"""Prepare frozen prompt manifests from LongText-Bench, GenEval and COCO captions."""

import argparse
import json
import random
from pathlib import Path

from run_baselines import ROOT, load_jsonl, write_json


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate sample IDs")
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def longtext_row(row, language, split):
    return {
        "id": f"longtext_{language}_{row['prompt_id']}", "group": f"longtext_{row['prompt_id']}",
        "prompt": row["prompt"], "language": language, "split": split, "relations": [],
        "tags": [row["category"], row["length"], "longtext"],
        "target_spans": [{"id": f"text{index}", "text": text} for index, text in enumerate(row["text"])],
    }


def layout_rows(split, count):
    rows = []
    for index in range(count):
        is_dev = split == "dev"
        language = ("en", "zh", "mix")[index % 3]
        serial = (180 if is_dev else 740) + index // 2
        group = f"layout_{split}_{index // 2}"
        if index % 8 in (0, 1):
            language = "en" if (index // 8) % 2 == 0 else "zh"
            if language == "en":
                title = "MEMBER CARD" if is_dev else "GALLERY PASS"
                text = f"{'O' if index % 2 == 0 else '0'}{serial}"
                prompt = f"Square product photograph of a membership card. At the top print \"{title}\". Below, print code \"{text}\" in black. Two sharp, legible lines."
            else:
                title = "读书会" if is_dev else "春季画展"
                text = f"{'末' if index % 2 == 0 else '未'}{serial}"
                prompt = f"正方形特写。一张纸卡顶端有“{title}”，下方单独印编号“{text}”。两行用清晰黑字。"
            targets = [{"id": "title", "text": title}, {"id": "code", "text": text}]
            relation = {"a": "title", "op": "above", "b": "code"}
            tags = ["layout", "glyph", "pair"]
        else:
            title = {
                "en": "BAKERY HOURS" if is_dev else "FERRY SERVICE",
                "zh": "社区早餐" if is_dev else "周末渡船",
                "mix": "本周菜单" if is_dev else "展览指南",
            }[language]
            left = {
                "en": f"DOOR {serial}", "zh": f"左区 {serial}", "mix": f"入口 {serial}",
            }[language]
            right = {"en": f"PIER {serial + 7}", "zh": f"右区 {serial + 7}", "mix": f"HALL {serial + 7}"}[language]
            if language == "en":
                prompt = f"Square editorial sign with text \"{title}\" centered at the top. Below it are two columns. Print \"{left}\" in the left column and \"{right}\" in the right column, both sharp."
            else:
                prompt = f"正方形信息牌，顶部居中显示“{title}”，下方分为两栏，左栏只有“{left}”，右栏只有“{right}”。使用清楚可读的水平文字。"
            targets = [{"id": "title", "text": title}, {"id": "left", "text": left}, {"id": "right", "text": right}]
            relation = {"a": "title", "op": "above", "b": "left"}
            tags = ["layout", "columns"]
        relations = [relation]
        if len(targets) == 3:
            relations.extend([{"a": "title", "op": "above", "b": "right"}, {"a": "left", "op": "left_of", "b": "right"}])
        rows.append({
            "id": f"layout_{split}_{index:03}", "group": group, "prompt": prompt, "language": language,
            "split": split, "target_spans": targets, "relations": relations, "tags": tags,
        })
    return rows


def prepare_text(source, target):
    en = {int(row["prompt_id"]): row for row in load_jsonl(source / "text_prompts.jsonl")}
    zh = {int(row["prompt_id"]): row for row in load_jsonl(source / "text_prompts_zh.jsonl")}
    shared = sorted(en.keys() & zh.keys())
    by_stratum = {}
    for identifier in shared:
        row = en[identifier]
        by_stratum.setdefault((row["category"], row["length"]), []).append(identifier)
    rng = random.Random(20261201)
    for identifiers in by_stratum.values():
        rng.shuffle(identifiers)
    sampled = []
    while any(by_stratum.values()):
        for stratum in sorted(by_stratum):
            if by_stratum[stratum]:
                sampled.append(by_stratum[stratum].pop())
    if len(sampled) < 56:
        raise ValueError("LongText-Bench has fewer matched English/Chinese entries than expected")
    for split, ids, custom_size in (("dev", sampled[:16], 16), ("test", sampled[16:56], 40)):
        rows = [longtext_row(lookup[key], language, split) for key in ids for language, lookup in (("en", en), ("zh", zh))]
        rows.extend(layout_rows(split, custom_size))
        rng.shuffle(rows)
        write_rows(target / f"text_{split}.jsonl", rows)


def prepare_geneval(metadata, target):
    rows = [{
        "id": f"geneval_{index:05}", "prompt": item["prompt"], "language": "en",
        "geneval": item, "target_spans": [], "relations": [], "tags": [item.get("tag", "general")],
    } for index, item in enumerate(load_jsonl(metadata))]
    write_rows(target / "geneval.jsonl", rows)
    smoke = []
    for tag in dict.fromkeys(row["tags"][0] for row in rows):
        smoke.append(next(row for row in rows if row["tags"][0] == tag))
    write_rows(target / "geneval_smoke.jsonl", smoke)


def prepare_coco(path, target):
    document = json.loads(path.read_text(encoding="utf-8"))
    names = {item["id"]: item["file_name"] for item in document["images"]}
    chosen = {}
    for row in sorted(document["annotations"], key=lambda item: item["id"]):
        chosen.setdefault(row["image_id"], row["caption"].strip())
    rows = [{
        "id": f"coco_{identifier:012}", "prompt": chosen[identifier], "language": "en",
        "reference_file": names[identifier], "target_spans": [], "relations": [], "tags": ["coco"],
    } for identifier in sorted(chosen.keys() & names.keys())[:5000]]
    write_rows(target / "coco_fid.jsonl", rows)
    write_rows(target / "coco_fid_smoke.jsonl", rows[:12])
    write_json(target / "coco_roles.json", {
        "source": "COCO 2017 validation captions", "selection": "first annotation ID per image; sorted image IDs",
        "samples": len(rows),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / "data")
    parser.add_argument("--longtext", type=Path)
    parser.add_argument("--geneval", type=Path)
    parser.add_argument("--coco", type=Path)
    args = parser.parse_args()
    if args.longtext:
        prepare_text(args.longtext, args.target)
    if args.geneval:
        prepare_geneval(args.geneval, args.target)
    if args.coco:
        prepare_coco(args.coco, args.target)


if __name__ == "__main__":
    main()
