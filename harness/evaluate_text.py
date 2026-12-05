"""Score generated text and layout from versioned prompts and OCR box predictions."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

from run_baselines import load_jsonl, write_json


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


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


def merged_box(rows):
    boxes = [row["box"] for row in rows]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def match_targets(targets, boxes):
    from scipy.optimize import linear_sum_assignment

    boxes = sorted(boxes, key=lambda row: (center(row["box"])[1], center(row["box"])[0]))
    matches = {}
    available = set(range(len(boxes)))

    # Give exact single boxes precedence. Join consecutive boxes for wrapped or fragmented text.
    for count in (1, 2, 3, 4):
        for target in targets:
            if target["id"] in matches:
                continue
            expected = normalize(target["text"])
            for start in range(len(boxes) - count + 1):
                indices = set(range(start, start + count))
                if not indices.issubset(available):
                    continue
                span = boxes[start:start + count]
                if "".join(normalize(item["text"]) for item in span) == expected:
                    matches[target["id"]] = {
                        "text": " ".join(item["text"] for item in span),
                        "box": merged_box(span), "confidence": min(item["confidence"] for item in span),
                    }
                    available.difference_update(indices)
                    break

    remaining = [target for target in targets if target["id"] not in matches]
    if not remaining:
        return matches
    free = [boxes[index] for index in sorted(available)]
    costs = []
    for target in remaining:
        text = normalize(target["text"])
        costs.append([
            edit_distance(text, normalize(row["text"])) / max(len(text), 1) for row in free
        ] + [1.01] * len(remaining))
    left, right = linear_sum_assignment(costs)
    for index, match in zip(left, right):
        if match < len(free) and costs[index][match] <= 1.0:
            matches[remaining[index]["id"]] = free[match]
    return matches


def relation_passes(relation, matches, width, height):
    if relation["a"] not in matches or relation["b"] not in matches:
        return False
    left = center(matches[relation["a"]]["box"])
    right = center(matches[relation["b"]]["box"])
    if relation["op"] == "above":
        return right[1] - left[1] > height * 0.02
    if relation["op"] == "left_of":
        return right[0] - left[0] > width * 0.02
    raise ValueError(f"Unknown layout relation: {relation['op']}")


def score_item(row, boxes, width, height):
    targets = row.get("target_spans", [])
    matches = match_targets(targets, boxes)
    spans = []
    for target in targets:
        text = normalize(target["text"])
        result = matches.get(target["id"])
        predicted = normalize(result["text"]) if result else ""
        spans.append({
            "id": target["id"], "target": target["text"], "match": result,
            "edits": edit_distance(text, predicted), "characters": len(text), "exact": text == predicted,
        })
    relations = [
        {**relation, "pass": relation_passes(relation, matches, width, height)}
        for relation in row.get("relations", [])
    ]
    return {
        "language": row.get("language"), "tags": row.get("tags", []), "spans": spans, "relations": relations,
        "joint_pass": all(span["exact"] for span in spans) and all(relation["pass"] for relation in relations)
        if spans and relations else None,
    }


def aggregate(records):
    spans = [span for record in records for span in record["spans"]]
    relations = [item for record in records for item in record["relations"]]
    joints = [record["joint_pass"] for record in records if record["joint_pass"] is not None]
    total_characters = sum(span["characters"] for span in spans)
    return {
        "images": len(records), "target_spans": len(spans), "layout_relations": len(relations),
        "characters": total_characters,
        "cer": sum(span["edits"] for span in spans) / total_characters if total_characters else None,
        "exact_span_rate": sum(span["exact"] for span in spans) / len(spans) if spans else None,
        "missing_span_rate": sum(span["match"] is None for span in spans) / len(spans) if spans else None,
        "layout_relation_pass_rate": sum(relation["pass"] for relation in relations) / len(relations) if relations else None,
        "text_layout_joint_pass_rate": sum(joints) / len(joints) if joints else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ocr-config", type=Path, help="Override the pinned RapidOCR detection and recognition model paths")
    parser.add_argument("--ocr-jsonl", type=Path, help="Use recorded OCR boxes instead of running the recognizer")
    args = parser.parse_args()

    from PIL import Image

    prompts = {row["id"]: row for row in load_jsonl(args.prompts)}
    manifest = {row["sample_id"]: row for row in load_jsonl(args.run / "samples.jsonl")}
    if not manifest:
        raise ValueError("No generation records found")
    recorded = {}
    ocr = None
    if args.ocr_jsonl:
        recorded = {row["sample_id"]: row["ocr"] for row in load_jsonl(args.ocr_jsonl)}
    else:
        from rapidocr import RapidOCR

        params = json.loads(args.ocr_config.read_text(encoding="utf-8")) if args.ocr_config else {}
        ocr = RapidOCR(params={"Global.text_score": 0.35, "EngineConfig.onnxruntime.intra_op_num_threads": 4, **params})
    result = []
    for sample_id, sample in manifest.items():
        file_path = args.run / sample["file"]
        row = prompts[sample["id"]]
        with Image.open(file_path) as image:
            width, height = image.size
        if ocr is None:
            boxes = recorded[sample_id]
        elif row.get("target_spans"):
            prediction = ocr(str(file_path))
            boxes = [
                {"text": word, "confidence": float(score), "box": [
                    float(min(point[0] for point in box)), float(min(point[1] for point in box)),
                    float(max(point[0] for point in box)), float(max(point[1] for point in box)),
                ]}
                for box, word, score in zip(
                    prediction.boxes if prediction.boxes is not None else [], prediction.txts or (), prediction.scores or (),
                )
            ]
        else:
            boxes = []
        result.append({"sample_id": sample_id, "id": row["id"], "ocr": boxes, **score_item(row, boxes, width, height)})
    output = args.output or args.run / "text_metrics"
    output.mkdir(parents=True, exist_ok=True)
    (output / "per_image.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result), encoding="utf-8",
    )
    languages = sorted({row["language"] for row in result if row["language"]})
    summary = {"all": aggregate(result), "languages": {
        language: aggregate([row for row in result if row["language"] == language]) for language in languages
    }}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
