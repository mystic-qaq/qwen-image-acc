"""T-axis experiments on the 4-step lightning preset (Qwen-Image-2.1).

Reuses run_baselines for pipeline construction, embedding replay, denoise_ms
timing and record format. Nothing in the frozen baseline harness is modified.

Commands:
  gen      Run a variant, save latents + samples.jsonl + run.json (decode with
           run_baselines.py decode, score with evaluate_text.py as usual).
  profile  Record per-(step, block) residual-delta drift statistics.

Variants (gen):
  ref          plain lightning, the paired denominator on this GPU
  s3-uniform   3 steps, nominal sigmas [1, 2/3, 1/3]
  s3-trunc     3 steps, nominal sigmas [1, .75, .5] (lightning's first 3 nodes)
  s3-b         3 steps, nominal sigmas [1, .65, .30]
  vcache       4 steps, skip DiT at step idx 2, reuse v from idx 1
  x0cache      4 steps, skip idx 2, velocity toward cached x0_hat from idx 1
  dcache       4 steps, skip idx 2, reuse the stored Euler displacement u=h*v
               without rescaling (AutoTarget arXiv:2610.03577 Eq.10 candidate)
  taylor-aNN   4 steps, idx 2 output = v1 + NN/100 * (v1 - v0)
  taylor-seer  4 steps, idx 2 output = v1 + (v1-v0)*(s2-s1)/(s1-s0), i.e.
               interval-scaled first-order forecast (TaylorSeer Eq.10, m=1)
  blockcache   4 steps, skip (step, block) pairs given by --skip-map JSON
               {"2": [0,1,...], "3": [...]}; optional --gamma first-order
               extrapolation on the cached delta.

Note: the pipeline passes timestep=sigma (t/1000) to the transformer, and the
scheduler applies dynamic shifting even to custom sigma grids.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import run_baselines as rb

ROOT = Path(__file__).resolve().parent

SIGMA_GRIDS = {
    "s3-uniform": [1.0, 2 / 3, 1 / 3],
    "s3-trunc": [1.0, 0.75, 0.5],
    "s3-b": [1.0, 0.65, 0.30],
    "s3-c": [1.0, 0.60, 0.25],
    "s3-d": [1.0, 0.70, 0.35],
    "s3-e": [1.0, 0.55, 0.20],
    "s2-uniform": [1.0, 0.5],
}
STEP_VARIANTS = ("vcache", "x0cache", "dcache")


def wrap_step_variant(pipe, variant, alpha, skip_step=2):
    """Short-circuit the DiT forward at one step index (default: 3rd of 4)."""
    transformer = pipe.transformer
    original = transformer.forward
    state = {}

    def forward(**kwargs):
        hidden_states = kwargs["hidden_states"]
        sigma = float(kwargs["timestep"].flatten()[0])
        if sigma >= 0.999:
            state.clear()
            state["idx"] = 0
        idx = state.get("idx", 0)
        state["idx"] = idx + 1
        if idx == skip_step:
            if variant == "vcache":
                return (state["v_last"],)
            if variant == "x0cache":
                return ((hidden_states - state["x0"]) / sigma,)
            s = [float(x) for x in pipe.scheduler.sigmas]
            if variant == "dcache":
                return (state["u_last"] / (s[idx + 1] - s[idx]),)
            if variant == "taylor-seer":
                ratio = (s[idx] - s[idx - 1]) / (s[idx - 1] - s[idx - 2])
                return (state["v1"] + ratio * (state["v1"] - state["v0"]),)
            return (state["v1"] + alpha * (state["v1"] - state["v0"]),)
        output = original(**kwargs)
        velocity = output[0][:, -hidden_states.shape[1]:]
        state["v_last"] = velocity
        if idx == 0:
            state["v0"] = velocity
        elif idx == 1:
            state["v1"] = velocity
        state["x0"] = hidden_states - sigma * velocity
        if variant == "dcache":
            s = [float(x) for x in pipe.scheduler.sigmas]
            state["u_last"] = (s[idx + 1] - s[idx]) * velocity
        return output

    transformer.forward = forward


def wrap_blocks(pipe, mode, skip_map=None, gamma=0.0, image_tokens=4096, stats=None):
    """Block-level delta cache / drift profiling via thin forward wrappers."""
    transformer = pipe.transformer
    state = {"step": -1, "cache": {}, "prev": {}}

    def pre_hook(module, args, kwargs):
        sigma = float(kwargs["timestep"].flatten()[0])
        if sigma >= 0.999:
            state["step"] = 0
            state["cache"].clear()
            state["prev"].clear()
        else:
            state["step"] += 1

    transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)

    def make_wrapper(index, original):
        def forward(hidden_states, **kwargs):
            step = state["step"]
            if mode == "blockcache" and index in skip_map.get(step, ()):
                delta = state["cache"][index]
                if gamma and index in state["prev"]:
                    delta = delta + gamma * (delta - state["prev"][index])
                return hidden_states + delta
            output = original(hidden_states, **kwargs)
            delta = output - hidden_states
            if mode == "profile":
                current = delta[:, -image_tokens:].float()
                entry = {
                    "step": step, "block": index,
                    "delta_l1": float(current.abs().sum()),
                }
                if index in state["cache"]:
                    previous = state["cache"][index][:, -image_tokens:].float()
                    diff = current - previous
                    entry["rel_l1"] = float(diff.abs().sum() / current.abs().sum())
                    entry["cosine"] = float(
                        (current.flatten() @ previous.flatten())
                        / (current.norm() * previous.norm())
                    )
                stats.append(entry)
            if gamma:
                if index in state["cache"]:
                    state["prev"][index] = state["cache"][index]
            state["cache"][index] = delta
            return output

        return forward

    for index, block in enumerate(transformer.transformer_blocks):
        block.forward = make_wrapper(index, block.forward)


def build_variant(args, device):
    namespace = argparse.Namespace(
        preset=args.preset, models=args.models, cache_threshold=0.10, device=args.device,
    )
    pipe, path, model, run_kwargs, _ = rb.build_pipeline(namespace, device)
    variant = args.variant
    extra = {"t_variant": variant}
    if variant in SIGMA_GRIDS:
        run_kwargs["num_inference_steps"] = 3
        run_kwargs["sigmas"] = SIGMA_GRIDS[variant]
        extra["nominal_sigmas"] = SIGMA_GRIDS[variant]
    elif variant in STEP_VARIANTS or variant.startswith("taylor-"):
        if variant == "taylor-seer":
            alpha, kind = 0.0, "taylor-seer"
        elif variant.startswith("taylor-"):
            alpha, kind = float(variant.split("-a")[1]) / 100, "taylor"
        else:
            alpha, kind = 0.0, variant
        if kind in ("taylor", "taylor-seer") and args.skip_step != 2:
            raise ValueError("taylor variants require --skip-step 2")
        wrap_step_variant(pipe, kind, alpha, skip_step=args.skip_step)
        extra["taylor_alpha"] = alpha
        extra["skip_step"] = args.skip_step
        if args.skip_map != "{}":
            skip_map = {int(k): set(v) for k, v in json.loads(args.skip_map).items()}
            wrap_blocks(pipe, "blockcache", skip_map=skip_map, gamma=args.gamma,
                        image_tokens=(args.height // 16) * (args.width // 16))
            extra["skip_map"] = {str(k): sorted(v) for k, v in skip_map.items()}
            extra["gamma"] = args.gamma
    elif variant == "blockcache":
        skip_map = {int(k): set(v) for k, v in json.loads(args.skip_map).items()}
        wrap_blocks(pipe, "blockcache", skip_map=skip_map, gamma=args.gamma,
                    image_tokens=(args.height // 16) * (args.width // 16))
        extra["skip_map"] = {str(k): sorted(v) for k, v in skip_map.items()}
        extra["gamma"] = args.gamma
    elif variant != "ref":
        raise ValueError(f"Unknown variant {variant!r}")
    return pipe, model, run_kwargs, extra


def gen(args):
    import torch
    from safetensors.torch import save_file

    device = torch.device(args.device)
    rows = rb.rows_from(args.prompts, args.limit)
    pipe, model, run_kwargs, extra = build_variant(args, device)
    args.output.mkdir(parents=True, exist_ok=True)
    latents_dir = args.output / "latents"
    latents_dir.mkdir(exist_ok=True)
    info = {
        "preset": args.preset, "width": args.width, "height": args.height, "seeds": args.seeds,
        "prompts_sha256": rb.hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "prompt_ids": [row["id"] for row in rows],
        "gpu": torch.cuda.get_device_name(device),
        "physical_gpu": str(getattr(torch.cuda.get_device_properties(device), "uuid", None)),
        "host": platform.node(), "device": str(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "libraries": rb.versions(), "platform": platform.platform(),
        "warmup": args.warmup, **run_kwargs, **extra,
    }
    info_path = args.output / "run.json"
    if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) != info:
        raise ValueError(f"Run settings changed. Choose a new output directory: {args.output}")
    rb.write_json(info_path, info)
    log_path = args.output / "samples.jsonl"
    previous = rb.load_jsonl(log_path) if log_path.is_file() else []
    generation_ids = [rb.case_id(row, seed) for row in rows for seed in args.seeds]
    completed = {
        row["sample_id"] for row in previous
        if row["sample_id"] in generation_ids and (latents_dir / (row["sample_id"] + ".safetensors")).exists()
    }
    if len(completed) == len(generation_ids):
        print(f"All {len(completed)} requested samples already exist.", flush=True)
        return
    with torch.inference_mode(), log_path.open("a", encoding="utf-8") as log:
        first_embeds, first_mask = rb.read_embedding(args.embeddings, model, rows[0], device)
        first_fields = {"prompt_embeds": first_embeds, "prompt_embeds_mask": first_mask}
        for _ in range(args.warmup):
            rb.run_case(pipe, None, first_fields, run_kwargs, args, device, args.seeds[0])
        for row in rows:
            if all(rb.case_id(row, seed) in completed for seed in args.seeds):
                continue
            embeds, mask = rb.read_embedding(args.embeddings, model, row, device)
            fields = {"prompt_embeds": embeds, "prompt_embeds_mask": mask}
            for seed in args.seeds:
                sample = rb.case_id(row, seed)
                if sample in completed:
                    continue
                latent, _, stats = rb.run_case(pipe, None, fields, run_kwargs, args, device, seed)
                final = latents_dir / (sample + ".safetensors")
                partial = final.with_suffix(".tmp")
                save_file({"latent": latent.cpu().contiguous()}, partial)
                partial.replace(final)
                record = {
                    "id": row["id"], "sample_id": sample, "seed": seed,
                    "file": str(final.relative_to(args.output)),
                    "embedding_id": rb.sha256(row["prompt"]), "tokens": embeds.shape[1], **stats,
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                print(f"{args.variant} {sample}: {stats['denoise_ms']:.1f} ms", flush=True)


def profile(args):
    import torch

    device = torch.device(args.device)
    rows = rb.rows_from(args.prompts, args.limit)
    args.variant = "ref"
    pipe, model, run_kwargs, _ = build_variant(args, device)
    stats = []
    wrap_blocks(pipe, "profile", gamma=0.0,
                image_tokens=(args.height // 16) * (args.width // 16), stats=stats)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {
        "preset": args.preset, "gpu": torch.cuda.get_device_name(device),
        "prompt_ids": [row["id"] for row in rows], "height": args.height, "width": args.width,
        "num_inference_steps": run_kwargs["num_inference_steps"],
        "use_kv_cache": run_kwargs.get("use_kv_cache"),
    }
    rb.write_json(args.output / "profile.json", meta)
    log_path = args.output / "drift.jsonl"
    with torch.inference_mode(), log_path.open("w", encoding="utf-8") as log:
        for row in rows:
            embeds, mask = rb.read_embedding(args.embeddings, model, row, device)
            fields = {"prompt_embeds": embeds, "prompt_embeds_mask": mask}
            start = len(stats)
            rb.run_case(pipe, None, fields, run_kwargs, args, device, args.seeds[0])
            for entry in stats[start:]:
                entry["id"] = row["id"]
                log.write(json.dumps(entry) + "\n")
            log.flush()
            print(f"profile {row['id']}: {len(stats) - start} entries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("gen", "profile"):
        group = sub.add_parser(name)
        group.add_argument("--prompts", type=Path, required=True)
        group.add_argument("--output", type=Path, required=True)
        group.add_argument("--models", type=Path, default=ROOT / "models")
        group.add_argument("--embeddings", type=Path, default=ROOT / "embeddings")
        group.add_argument("--device", default="cuda:0")
        group.add_argument("--preset", default="lightning", choices=("lightning", "base"))
        group.add_argument("--height", type=int, default=1024)
        group.add_argument("--width", type=int, default=1024)
        group.add_argument("--seeds", nargs="+", type=int, default=[42])
        group.add_argument("--warmup", type=int, default=1)
        group.add_argument("--limit", type=int)
    gen_parser = sub.choices["gen"]
    gen_parser.add_argument("--variant", required=True)
    gen_parser.add_argument("--skip-step", type=int, default=2)
    gen_parser.add_argument("--skip-map", default="{}")
    gen_parser.add_argument("--gamma", type=float, default=0.0)
    args = parser.parse_args()
    {"gen": gen, "profile": profile}[args.command](args)


if __name__ == "__main__":
    main()