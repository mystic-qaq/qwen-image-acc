"""Split adjacent-step block drift into text-region vs background tokens.

Feasibility probe for background-only DiT cache reuse (spatial x temporal):
if background tokens drift far less than text tokens between adjacent steps,
selective reuse has headroom; otherwise it inherits the whole-grid failure.

Masks are reference-image OCR boxes mapped to the 64x64 patch grid
(pixel/16, dilated by one patch). Token order is row-major, verified against
QwenImage21Pipeline._pack_latents. rel_l1_all must reproduce the earlier
whole-grid drift profile (same prompts/seed/preset) as a wrapper sanity check.

Usage (server):
    CUDA_VISIBLE_DEVICES=7 python t_token_drift.py \
        --prompts data/t_debug8.jsonl --masks runs/taxis8/token_masks.json \
        --output runs/taxis8/token_drift
"""

import argparse
import json
import pathlib

import run_baselines as rb
import t_axis

ROOT = pathlib.Path(__file__).resolve().parent


def wrap_split(pipe, n_img, stats):
    transformer = pipe.transformer
    state = {"step": -1, "prev": {}, "mask": None}

    def pre_hook(module, args, kwargs):
        sigma = float(kwargs["timestep"].flatten()[0])
        if sigma >= 0.999:
            state["step"] = 0
            state["prev"].clear()
        else:
            state["step"] += 1

    transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)

    def make_wrapper(index, original):
        def forward(hidden_states, **kwargs):
            output = original(hidden_states, **kwargs)
            delta = (output - hidden_states)[:, -n_img:].float()
            if index in state["prev"]:
                prev = state["prev"][index]
                diff = delta - prev
                m = state["mask"]
                entry = {"step": state["step"], "block": index,
                         "rel_l1_all": float(diff.abs().sum() / delta.abs().sum().clamp_min(1e-9))}
                for name, sel in (("text", m), ("bg", ~m)):
                    cur, pv, df = delta[:, sel], prev[:, sel], diff[:, sel]
                    entry[f"rel_l1_{name}"] = float(df.abs().sum() / cur.abs().sum().clamp_min(1e-9))
                    entry[f"cosine_{name}"] = float(
                        (cur.flatten() @ pv.flatten()) / (cur.norm() * pv.norm()).clamp_min(1e-9))
                stats.append(entry)
            state["prev"][index] = delta
            return output

        return forward

    for index, block in enumerate(transformer.transformer_blocks):
        block.forward = make_wrapper(index, block.forward)
    return state


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", type=pathlib.Path, required=True)
    ap.add_argument("--masks", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--models", type=pathlib.Path, default=ROOT / "models")
    ap.add_argument("--embeddings", type=pathlib.Path, default=ROOT / "embeddings")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preset", default="lightning", choices=("lightning", "base"))
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    args.variant = "ref"
    args.warmup = 0
    args.skip_step = 2
    args.skip_map = "{}"
    args.gamma = 0.0

    device = torch.device(args.device)
    rows = rb.rows_from(args.prompts, args.limit)
    masks = json.loads(args.masks.read_text(encoding="utf-8"))
    gh, gw = args.height // 16, args.width // 16
    n_img = gh * gw

    pipe, model, run_kwargs, _ = t_axis.build_variant(args, device)
    stats = []
    state = wrap_split(pipe, n_img, stats)
    args.output.mkdir(parents=True, exist_ok=True)
    rb.write_json(args.output / "profile.json", {
        "preset": args.preset, "gpu": torch.cuda.get_device_name(device),
        "prompt_ids": [r["id"] for r in rows], "height": args.height, "width": args.width,
        "num_inference_steps": run_kwargs["num_inference_steps"],
        "use_kv_cache": run_kwargs.get("use_kv_cache"),
        "mask_source": str(args.masks), "grid": [gh, gw],
    })
    log_path = args.output / "drift_split.jsonl"
    with torch.inference_mode(), log_path.open("w", encoding="utf-8") as log:
        for row in rows:
            g = torch.zeros(gh, gw, dtype=torch.bool)
            for x1, y1, x2, y2 in masks[row["id"]]:
                g[max(0, int(y1) - 1):min(gh, int(y2) + 2),
                  max(0, int(x1) - 1):min(gw, int(x2) + 2)] = True
            state["mask"] = g.flatten().to(device)
            embeds, mask = rb.read_embedding(args.embeddings, model, row, device)
            fields = {"prompt_embeds": embeds, "prompt_embeds_mask": mask}
            start = len(stats)
            rb.run_case(pipe, None, fields, run_kwargs, args, device, args.seeds[0])
            frac = float(state["mask"].float().mean())
            for entry in stats[start:]:
                entry["id"] = row["id"]
                entry["text_frac"] = frac
                log.write(json.dumps(entry) + "\n")
            log.flush()
            print(f"split {row['id']}: {len(stats) - start} entries, text_frac={frac:.3f}", flush=True)
    print("TOKEN_DRIFT_DONE", flush=True)


if __name__ == "__main__":
    main()