"""Export prompt embeddings, generate images, and time denoising with Qwen-Image-2.1."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSETS = json.loads((ROOT / "asset-lock.json").read_text(encoding="utf-8"))
PRESETS = {
    "base": ("base", 40),
    "base-25": ("base", 25),
    "base-16": ("base", 16),
    "base-8": ("base", 8),
    "turbo": ("turbo", 8),
    "lightning": ("base", 4),
    "lightning-v2": ("base", 4),
    "dbcache": ("base", 40),
    "taylorseer": ("base", 40),
    "int8": ("base", 40),
    "fp8": ("base", 40),
}


def load_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def versions():
    result = {}
    for package in ("torch", "diffusers", "transformers", "accelerate", "peft", "torchao", "cache-dit"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def rows_from(path, limit):
    rows = load_jsonl(path)
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{path}: duplicate prompt IDs")
    for row in rows:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", row["id"]) or not row["prompt"].strip():
            raise ValueError(f"{path}: invalid prompt row {row['id']!r}")
    return rows[:limit]


def encode_prompt(pipe, prompt, device):
    values = pipe.encode_prompt(prompt=prompt, image=None, device=device, num_images_per_prompt=1)
    embeds, mask = values[:2]
    return embeds, mask


def embedding_file(root, model, row):
    return root / model / (sha256(row["prompt"]) + ".safetensors")


def read_embedding(root, model, row, device):
    from safetensors import safe_open

    path = embedding_file(root, model, row)
    with safe_open(path, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("revision") != ASSETS[model]["revision"] or meta.get("prompt_sha256") != sha256(row["prompt"]):
            raise ValueError(f"Embedding provenance mismatch: {path}")
        embeds = source.get_tensor("prompt_embeds").to(device)
        mask = source.get_tensor("prompt_embeds_mask").to(device) if "prompt_embeds_mask" in source.keys() else None
    return embeds, mask


def encode(args):
    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import save_file

    device = torch.device(args.device)
    rows = rows_from(args.prompts, args.limit)
    path = args.models / args.model
    pipe = QwenImage21Pipeline.from_pretrained(
        path, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True,
    )
    pipe.text_encoder.to(device)
    timings = []
    with torch.inference_mode():
        for row in rows:
            target = embedding_file(args.embeddings, args.model, row)
            if target.is_file() and not args.replace:
                embeds, _ = read_embedding(args.embeddings, args.model, row, "cpu")
                timings.append({"id": row["id"], "tokens": embeds.shape[1], "reused": True})
                continue
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            embeds, mask = encode_prompt(pipe, row["prompt"], device)
            torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            tensors = {"prompt_embeds": embeds.cpu().contiguous()}
            if mask is not None:
                tensors["prompt_embeds_mask"] = mask.cpu().contiguous()
            meta = {
                "revision": ASSETS[args.model]["revision"],
                "prompt_sha256": sha256(row["prompt"]),
                "libraries": json.dumps(versions(), sort_keys=True),
                "encoder_gpu": torch.cuda.get_device_name(device),
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".tmp")
            save_file(tensors, partial, metadata=meta)
            partial.replace(target)
            timings.append({"id": row["id"], "tokens": embeds.shape[1], "encoding_ms": elapsed})
            print(f"{args.model} {row['id']}: {embeds.shape[1]} tokens, {elapsed:.1f} ms", flush=True)
    write_json(args.embeddings / args.model / f"timings-{args.prompts.stem}.json", timings)


def build_pipeline(args, device):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline, QwenImage21Transformer2DModel

    model, steps = PRESETS[args.preset]
    path = args.models / model
    kwargs = {"text_encoder": None, "vae": None, "torch_dtype": torch.bfloat16, "local_files_only": True}
    light_settings = None
    if args.preset == "lightning-v2":
        lightning = args.models / "lightning-v2"
        kwargs["transformer"] = QwenImage21Transformer2DModel.from_pretrained(
            lightning, torch_dtype=torch.bfloat16, local_files_only=True,
        )
        light_settings = json.loads((lightning / "inference_config.json").read_text(encoding="utf-8"))
    pipe = QwenImage21Pipeline.from_pretrained(path, **kwargs)
    pipe.set_progress_bar_config(disable=True)
    run_kwargs = {"num_inference_steps": steps, "true_cfg_scale": 1.0, "use_kv_cache": True}
    quantized_linears = None
    if light_settings:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, **light_settings["scheduler"])
        run_kwargs["sigmas"] = light_settings["sample_sigmas"]
        run_kwargs["use_kv_cache"] = light_settings["use_kv_cache"]
    if args.preset == "lightning":
        weights = next((args.models / "lightning").glob("*.safetensors")).name
        pipe.load_lora_weights(args.models / "lightning", weight_name=weights, local_files_only=True)
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, num_train_timesteps=1000, use_dynamic_shifting=True,
            time_shift_type="exponential", base_image_seq_len=256, max_image_seq_len=8192,
            base_shift=0.5, max_shift=0.9, shift_terminal=None,
        )
        run_kwargs["sigmas"] = [1.0, 0.75, 0.5, 0.25]
        run_kwargs["use_kv_cache"] = False
    pipe.to(device)
    if args.preset in ("int8", "fp8"):
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Int8DynamicActivationInt8WeightConfig,
            quantize_,
        )

        if args.preset == "fp8" and torch.cuda.get_device_capability(device) < (8, 9):
            raise RuntimeError("The native FP8 benchmark requires CUDA compute capability 8.9 or later")
        # Leave text input projection, norms and modulation at the reference precision.
        config = (
            Float8DynamicActivationFloat8WeightConfig()
            if args.preset == "fp8"
            else Int8DynamicActivationInt8WeightConfig()
        )
        def quantizable(layer, name):
            return (isinstance(layer, torch.nn.Linear) and name.startswith("transformer_blocks.")
                    and (".attn." in name or ".img_mlp." in name))

        quantize_(pipe.transformer, config, filter_fn=quantizable)
        quantized_linears = {}
        for name, layer in pipe.transformer.named_modules():
            if quantizable(layer, name) and type(layer.weight).__module__.startswith("torchao."):
                kind = type(layer.weight).__name__
                quantized_linears[kind] = quantized_linears.get(kind, 0) + 1
        if not quantized_linears:
            raise RuntimeError(f"No {args.preset} linears were quantized by TorchAO")
    if args.preset in ("dbcache", "taylorseer"):
        from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig, enable_cache

        cache = DBCacheConfig(
            Fn_compute_blocks=1, Bn_compute_blocks=0, max_warmup_steps=4,
            residual_diff_threshold=args.cache_threshold, max_continuous_cached_steps=3,
        )
        cache_kwargs = {"cache_config": cache}
        if args.preset == "taylorseer":
            cache_kwargs["calibrator_config"] = TaylorSeerCalibratorConfig(taylorseer_order=1)
        enable_cache(pipe, **cache_kwargs)
    return pipe, path, model, run_kwargs, quantized_linears


def load_vae(path, device, tiling):
    import torch
    from diffusers import AutoencoderKLQwenImage21

    vae = AutoencoderKLQwenImage21.from_pretrained(
        path, subfolder="vae", torch_dtype=torch.float32, local_files_only=True,
    ).to(device)
    if tiling:
        vae.enable_tiling()
    return vae


def decode(pipe, vae, latent, args):
    import torch

    latent = pipe._unpack_latents(latent, args.height, args.width, pipe.vae_scale_factor)
    latent = latent.to(device=vae.device, dtype=vae.dtype)
    mean = torch.as_tensor(vae.config.latents_mean, device=vae.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=vae.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)
    pixels = vae.decode(latent * std + mean, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0].convert("RGB")


def decode_run(args):
    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import load_file

    manifest = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    model, _ = PRESETS[manifest["preset"]]
    device = torch.device(args.device)
    args.height, args.width = manifest["height"], manifest["width"]
    path = args.models / model
    vae = load_vae(path, device, args.vae_tiling)
    pipe = QwenImage21Pipeline.from_pretrained(
        path, text_encoder=None, transformer=None, vae=vae, local_files_only=True,
    )
    rows = list({row["sample_id"]: row for row in load_jsonl(args.run / "samples.jsonl")}.values())[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    images = args.output / "images"
    images.mkdir(exist_ok=True)
    stats_path = args.output / "samples.jsonl"
    options = {
        "source": str(args.run.resolve()), "preset": manifest["preset"], "gpu": torch.cuda.get_device_name(device),
        "width": args.width, "height": args.height, "vae_tiling": args.vae_tiling,
        "vae_dtype": str(vae.dtype), "same_process_as_denoiser": False,
    }
    settings_path = args.output / "decode.json"
    if settings_path.is_file() and json.loads(settings_path.read_text(encoding="utf-8")) != options:
        raise ValueError(f"Decode settings changed. Choose a new output directory: {args.output}")
    write_json(settings_path, options)
    previous = load_jsonl(stats_path) if stats_path.is_file() else []
    done = {row["sample_id"] for row in previous if (args.output / row["file"]).is_file()}
    with torch.inference_mode(), stats_path.open("a", encoding="utf-8") as log:
        for row in rows:
            sample = row["sample_id"]
            if sample in done:
                continue
            raw = load_file(args.run / row["file"])["latent"]
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            image = decode(pipe, vae, raw, args)
            torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            final = images / f"{sample}.png"
            partial = final.with_suffix(".tmp")
            image.save(partial, format="PNG")
            partial.replace(final)
            output = {
                **row, "file": str(final.relative_to(args.output)), "source_latent": row["file"],
                "isolated_vae_ms": elapsed, "vae_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            }
            log.write(json.dumps(output, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{sample}: {elapsed:.1f} ms VAE, {output['vae_peak_allocated_mib']:.0f} MiB", flush=True)


def case_id(row, seed):
    return f"{row['id']}_{seed}"


def run_case(pipe, vae, fields, run_kwargs, args, device, seed):
    import torch

    timing = {"steps": 0}

    def mark_start(*_):
        if "start" not in timing:
            torch.cuda.synchronize(device)
            timing["start"] = time.perf_counter()

    def mark_end(pipeline, _, __, callback_kwargs):
        timing["steps"] += 1
        if timing["steps"] == pipeline.num_timesteps:
            torch.cuda.synchronize(device)
            timing["end"] = time.perf_counter()
        return callback_kwargs

    handle = pipe.transformer.register_forward_pre_hook(mark_start)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        latent = pipe(
            **fields, **run_kwargs, height=args.height, width=args.width, output_type="latent",
            generator=torch.Generator(device="cpu").manual_seed(seed),
            callback_on_step_end=mark_end, callback_on_step_end_tensor_inputs=[],
        ).images
        torch.cuda.synchronize(device)
        done = time.perf_counter()
        memory = {
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        }
        image = decode(pipe, vae, latent, args) if vae is not None else None
        torch.cuda.synchronize(device)
        finished = time.perf_counter()
    finally:
        handle.remove()
    if "end" not in timing or "start" not in timing:
        raise RuntimeError("Could not measure a complete denoising loop")
    return latent, image, {
        "denoise_ms": (timing["end"] - timing["start"]) * 1000,
        "embedding_to_latent_ms": (done - start) * 1000,
        "embedding_to_rgb_ms": (finished - start) * 1000 if image is not None else None,
        "scheduler_steps": timing["steps"],
        "peak_pipeline_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_pipeline_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        **memory,
    }


def generate(args):
    import torch
    from safetensors.torch import save_file

    if args.width % 32 or args.height % 32:
        raise ValueError("Both dimensions must be multiples of 32")
    rows = rows_from(args.prompts, args.limit)
    if not rows:
        raise ValueError("No generation prompts")
    device = torch.device(args.device)
    pipe, path, model, run_kwargs, quantized_linears = build_pipeline(args, device)
    vae = None if args.latent_only else load_vae(path, args.vae_device or device, args.vae_tiling)
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / ("latents" if args.latent_only else "images")
    image_dir.mkdir(exist_ok=True)
    log_path = args.output / "samples.jsonl"
    info_path = args.output / "run.json"
    generation_ids = [case_id(row, seed) for row in rows for seed in args.seeds]
    info = {
        "preset": args.preset, "width": args.width, "height": args.height, "seeds": args.seeds,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "prompt_ids": [row["id"] for row in rows], "gpu": torch.cuda.get_device_name(device),
        "physical_gpu": str(getattr(torch.cuda.get_device_properties(device), "uuid", None)),
        "host": platform.node(),
        "capability": list(torch.cuda.get_device_capability(device)), "revision": ASSETS[model]["revision"],
        "device": str(device), "libraries": versions(), "platform": platform.platform(),
        "cache_threshold": args.cache_threshold, "vae_device": str(vae.device) if vae is not None else None,
        "vae_tiling": args.vae_tiling, "warmup": args.warmup, **run_kwargs,
    }
    if args.preset in ("lightning", "lightning-v2"):
        info["distillation_revision"] = ASSETS[args.preset]["revision"]
    if quantized_linears:
        info["quantized_linears"] = quantized_linears
    if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) != info:
        raise ValueError(f"Run settings changed. Choose a new output directory: {args.output}")
    write_json(info_path, info)
    previous = load_jsonl(log_path) if log_path.is_file() else []
    expected_suffix = ".safetensors" if args.latent_only else ".png"
    completed = {
        row["sample_id"] for row in previous
        if row["sample_id"] in generation_ids and (image_dir / (row["sample_id"] + expected_suffix)).exists()
    }
    if len(completed) == len(generation_ids):
        print(f"All {len(completed)} requested samples already exist.", flush=True)
        return
    with torch.inference_mode(), log_path.open("a", encoding="utf-8") as log:
        first_embeds, first_mask = read_embedding(args.embeddings, model, rows[0], device)
        first_fields = {"prompt_embeds": first_embeds, "prompt_embeds_mask": first_mask}
        for _ in range(args.warmup):
            run_case(pipe, vae, first_fields, run_kwargs, args, device, args.seeds[0])
        if args.profile:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
                run_case(pipe, None, first_fields, run_kwargs, args, device, args.seeds[0])
            profiler.export_chrome_trace(str(args.profile))
            args.profile.with_suffix(".txt").write_text(
                profiler.key_averages().table(sort_by="self_device_time_total", row_limit=25),
                encoding="utf-8",
            )

        for row in rows:
            if all(case_id(row, seed) in completed for seed in args.seeds):
                continue
            transfer_start = time.perf_counter()
            embeds, mask = read_embedding(args.embeddings, model, row, device)
            torch.cuda.synchronize(device)
            embedding_load_ms = (time.perf_counter() - transfer_start) * 1000
            fields = {"prompt_embeds": embeds, "prompt_embeds_mask": mask}
            for seed in args.seeds:
                sample = case_id(row, seed)
                if sample in completed:
                    continue
                latent, image, stats = run_case(pipe, vae, fields, run_kwargs, args, device, seed)
                final = image_dir / (sample + expected_suffix)
                partial = final.with_suffix(".tmp")
                if image is None:
                    save_file({"latent": latent.cpu().contiguous()}, partial)
                else:
                    image.save(partial, format="PNG")
                partial.replace(final)
                record = {
                    "id": row["id"], "sample_id": sample, "seed": seed, "file": str(final.relative_to(args.output)),
                    "embedding_id": sha256(row["prompt"]), "tokens": embeds.shape[1],
                    "embedding_load_ms": embedding_load_ms, **stats,
                }
                if args.preset in ("dbcache", "taylorseer"):
                    from cache_dit import summary

                    record["cache_blocks"] = [{
                        "cached_steps": [int(step) for step in info.cached_steps],
                        "accumulated_executed_steps": int(info.accumulated_executed_steps),
                    } for info in summary(pipe, logging=False) if info.cache_options]
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                print(f"{sample}: {stats['denoise_ms']:.1f} ms, {stats['peak_reserved_mib']:.0f} MiB", flush=True)


def parity(args):
    import gc

    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import load_file, save_file

    device = torch.device(args.device)
    rows = rows_from(args.prompts, args.limit)
    path = args.models / args.model
    args.output.mkdir(parents=True, exist_ok=True)
    common = {
        "height": args.height, "width": args.width, "num_inference_steps": args.steps,
        "true_cfg_scale": 1.0, "use_kv_cache": True, "output_type": "latent",
    }
    kwargs = {"vae": None, "torch_dtype": torch.bfloat16, "local_files_only": True}
    if not args.replay_only:
        native = QwenImage21Pipeline.from_pretrained(path, **kwargs)
        native.enable_model_cpu_offload(device=device)
        native.set_progress_bar_config(disable=True)
        for row in rows:
            with torch.inference_mode():
                latent = native(prompt=row["prompt"], **common, generator=torch.Generator().manual_seed(args.seed)).images
            save_file({"latent": latent.cpu().contiguous()}, args.output / f"{row['id']}.safetensors")
            print(f"native {row['id']}", flush=True)
        del native
        gc.collect()
        torch.cuda.empty_cache()
    replay = QwenImage21Pipeline.from_pretrained(path, text_encoder=None, **kwargs).to(device)
    replay.set_progress_bar_config(disable=True)
    results = []
    for row in rows:
        embeds, mask = read_embedding(args.embeddings, args.model, row, device)
        with torch.inference_mode():
            latent = replay(
                **common, prompt_embeds=embeds, prompt_embeds_mask=mask,
                generator=torch.Generator().manual_seed(args.seed),
            ).images.cpu()
        native_latent = load_file(args.output / f"{row['id']}.safetensors")["latent"]
        delta = latent.float() - native_latent.float()
        relative = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(native_latent.float()))
        result = {
            "id": row["id"], "same_bits": torch.equal(latent, native_latent),
            "max_abs": float(delta.abs().max()), "relative_l2": relative,
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    write_json(args.output / "parity.json", results)
    if any(entry["relative_l2"] > args.max_relative_l2 for entry in results):
        raise SystemExit("Embedding replay exceeded the configured relative L2 tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    encoder = sub.add_parser("encode")
    gen = sub.add_parser("generate")
    check = sub.add_parser("parity")
    decoder = sub.add_parser("decode")
    for group in (encoder, gen, check):
        group.add_argument("--prompts", type=Path, default=ROOT / "data" / "smoke.jsonl")
        group.add_argument("--models", type=Path, default=ROOT / "models")
        group.add_argument("--embeddings", type=Path, default=ROOT / "embeddings")
        group.add_argument("--device", default="cuda:0")
        group.add_argument("--limit", type=int)
    for group in (encoder, check):
        group.add_argument("--model", default="base", choices=("base", "turbo"))
    for group in (gen, check):
        group.add_argument("--height", type=int, default=1024)
        group.add_argument("--width", type=int, default=1024)
        group.add_argument("--output", type=Path, required=True)
    encoder.add_argument("--replace", action="store_true")
    gen.add_argument("--preset", choices=PRESETS, required=True)
    gen.add_argument("--seeds", nargs="+", type=int, default=[42])
    gen.add_argument("--warmup", type=int, default=2)
    gen.add_argument("--cache-threshold", type=float, default=0.10)
    gen.add_argument("--vae-device")
    gen.add_argument("--vae-tiling", action="store_true")
    gen.add_argument("--latent-only", action="store_true")
    gen.add_argument("--profile", type=Path, help="Record a separate warm denoising trace")
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--steps", type=int, default=40)
    check.add_argument("--max-relative-l2", type=float, default=0.01)
    check.add_argument("--replay-only", action="store_true")
    decoder.add_argument("--run", type=Path, required=True)
    decoder.add_argument("--output", type=Path, required=True)
    decoder.add_argument("--models", type=Path, default=ROOT / "models")
    decoder.add_argument("--device", default="cuda:0")
    decoder.add_argument("--limit", type=int)
    decoder.add_argument("--vae-tiling", action="store_true")
    actions = {"encode": encode, "generate": generate, "parity": parity, "decode": decode_run}
    args = parser.parse_args()
    actions[args.command](args)


if __name__ == "__main__":
    main()
