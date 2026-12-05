"""Prepare official GenEval input and report HPSv2.1, Clean-FID and benchmark latency."""

import argparse
import json
import random
import statistics
from pathlib import Path

from run_baselines import ROOT, load_jsonl, write_json


def samples(run):
    rows = {row["sample_id"]: row for row in load_jsonl(run / "samples.jsonl")}
    if not rows:
        raise ValueError(f"No recorded samples: {run}")
    return list(rows.values())


def link_image(source, target):
    source = source.resolve(strict=True)
    if target.is_symlink() and target.resolve() == source:
        return
    target.symlink_to(source)


def geneval(args):
    inputs = {row["id"]: row for row in load_jsonl(args.prompts)}
    for row in samples(args.run):
        source = inputs[row["id"]]
        folder = args.output / row["id"].removeprefix("geneval_")
        generated = folder / "samples"
        generated.mkdir(parents=True, exist_ok=True)
        write_json(folder / "metadata.jsonl", source["geneval"])
        link_image(args.run / row["file"], generated / f"{row['seed']:08}.png")
    print(f"GenEval inputs: {args.output}")


def hps(args):
    import open_clip
    import torch
    from PIL import Image

    inputs = {row["id"]: row for row in load_jsonl(args.prompts)}
    model, _, transform = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None, output_dict=True)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["state_dict"], strict=True)
    del weights
    model = model.to(args.device).eval()
    tokenize = open_clip.get_tokenizer("ViT-H-14")
    predictions = []
    with torch.inference_mode():
        for sample in samples(args.run):
            with Image.open(args.run / sample["file"]) as image:
                pixels = transform(image.convert("RGB")).unsqueeze(0).to(args.device)
            tokens = tokenize([inputs[sample["id"]]["prompt"]]).to(args.device)
            with torch.autocast(device_type="cuda", enabled=args.device.startswith("cuda")):
                features = model(pixels, tokens)
                score = (features["image_features"] @ features["text_features"].T).item()
            predictions.append({"id": sample["id"], "sample_id": sample["sample_id"], "hpsv2.1": score})
    write_json(args.output, {
        "checkpoint": args.checkpoint.name, "hpsv2.1": statistics.mean(row["hpsv2.1"] for row in predictions),
        "images": len(predictions), "per_image": predictions,
    })
    print(f"HPSv2.1: {statistics.mean(row['hpsv2.1'] for row in predictions):.4f}")


def fid_score(args):
    from cleanfid import fid

    prompts = {row["id"]: row for row in load_jsonl(args.prompts)}
    rows = samples(args.run)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Clean-FID requires one generated seed per COCO reference in this protocol")
    references = args.scratch / "reference"
    generated = args.scratch / "generated"
    references.mkdir(parents=True, exist_ok=True)
    generated.mkdir(parents=True, exist_ok=True)
    for row in rows:
        source = prompts[row["id"]]["reference_file"]
        link_image(args.references / source, references / source)
        link_image(args.run / row["file"], generated / f"{row['id']}.png")
    if len(list(references.iterdir())) != len(rows) or len(list(generated.iterdir())) != len(rows):
        raise ValueError("The Clean-FID scratch directory contains files from an earlier run")
    score = fid.compute_fid(
        str(generated), str(references), mode="clean", device=args.device,
        batch_size=args.batch_size, num_workers=2, verbose=False,
    )
    write_json(args.output, {"clean_fid": float(score), "images_per_set": len(rows), "mode": "clean"})
    print(f"Clean-FID: {score:.4f} ({len(rows)} images per set)")


def summarize(args):
    def paired_interval(base, candidate, draws=2000):
        rng = random.Random(20261201)
        paired = [(base[key], candidate[key]) for key in sorted(base)]
        estimates = []
        for _ in range(draws):
            resampled = rng.choices(paired, k=len(paired))
            estimates.append(
                statistics.median(a for a, _ in resampled) / statistics.median(b for _, b in resampled)
            )
        quantiles = statistics.quantiles(estimates, n=40, method="inclusive")
        return [quantiles[0], quantiles[-1]]

    def summary(run):
        rows = samples(run)
        run_info = json.loads((run / "run.json").read_text(encoding="utf-8"))
        medians = {}
        for field in ("denoise_ms", "embedding_to_latent_ms", "embedding_to_rgb_ms"):
            values = [row[field] for row in rows if row.get(field) is not None]
            if values:
                medians[field] = {
                    "p50": statistics.median(values),
                    "p95": statistics.quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else None,
                }
        return {
            "run": str(run), "preset": run_info["preset"], "images": len(rows),
            "configuration": {key: run_info.get(key) for key in (
                "gpu", "physical_gpu", "host", "platform", "width", "height", "libraries", "vae_device", "vae_tiling",
                "prompts_sha256", "warmup",
            )},
            "sample_ids": sorted(row["sample_id"] for row in rows), "timings_ms": medians,
            "denoise_sample_ms": {row["sample_id"]: row["denoise_ms"] for row in rows},
            "peak_reserved_mib": max(row["peak_reserved_mib"] for row in rows),
            "peak_pipeline_reserved_mib": max(row["peak_pipeline_reserved_mib"] for row in rows),
        }

    baseline = summary(args.base)
    reports = []
    for run in args.runs:
        report = summary(run)
        gpu = report["configuration"]["physical_gpu"]
        if (gpu not in (None, "", "None") and report["configuration"] == baseline["configuration"]
                and report["sample_ids"] == baseline["sample_ids"]):
            report["denoise_speedup"] = baseline["timings_ms"]["denoise_ms"]["p50"] / report["timings_ms"]["denoise_ms"]["p50"]
            if len(report["sample_ids"]) >= 30:
                report["denoise_speedup_ci95"] = paired_interval(
                    baseline["denoise_sample_ms"], report["denoise_sample_ms"],
                )
        else:
            report["denoise_speedup"] = None
        reports.append(report)
    result = {"reference": baseline, "runs": reports}
    write_json(args.output, result)
    for report in reports:
        print(f"{report['preset']}: {report['timings_ms']['denoise_ms']['p50']:.1f} ms; speedup {report['denoise_speedup']}")


def estimate(args):
    observed = json.loads(args.summary.read_text(encoding="utf-8"))
    sample_counts = {"latency": 30, "text_dev": 48 * 2, "text_test": 120 * 2, "geneval": 553 * 4, "coco_fid": 5000}
    print("Preset\t" + "\t".join(sample_counts))
    for row in observed["runs"]:
        per_image = row["timings_ms"]["denoise_ms"]["p50"]
        hours = [per_image * count / 3_600_000 for count in sample_counts.values()]
        print(row["preset"] + "\t" + "\t".join(f"{time:.2f} h" for time in hours))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen_parser = commands.add_parser("geneval-input")
    hps_parser = commands.add_parser("hps")
    fid_parser = commands.add_parser("fid")
    timing_parser = commands.add_parser("summarize")
    budget_parser = commands.add_parser("estimate")
    for command in (gen_parser, hps_parser, fid_parser):
        command.add_argument("--prompts", type=Path, required=True)
        command.add_argument("--run", type=Path, required=True)
    for command in (gen_parser, hps_parser, fid_parser, timing_parser):
        command.add_argument("--output", type=Path, required=True)
    for command in (hps_parser, fid_parser):
        command.add_argument("--device", default="cuda:0")
    hps_parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "hps" / "HPS_v2.1_compressed.pt")
    fid_parser.add_argument("--references", type=Path, required=True)
    fid_parser.add_argument("--scratch", type=Path, required=True)
    fid_parser.add_argument("--batch-size", type=int, default=16)
    timing_parser.add_argument("--base", type=Path, required=True)
    timing_parser.add_argument("runs", type=Path, nargs="+")
    budget_parser.add_argument("--summary", type=Path, required=True)
    functions = {"geneval-input": geneval, "hps": hps, "fid": fid_score, "summarize": summarize, "estimate": estimate}
    args = parser.parse_args()
    functions[args.command](args)


if __name__ == "__main__":
    main()
