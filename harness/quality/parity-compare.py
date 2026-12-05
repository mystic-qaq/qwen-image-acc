import json
from safetensors.torch import load_file
import torch
a_dir = "/home/xy/image_acc/rental-results-4090/runs/4090-latency/base/latents"
b_dir = "/home/xy/image_acc/rental-results-4090/quality-work/parity-3090-base/latents"
rows = [json.loads(l) for l in open(b_dir + "/../samples.jsonl")]
for r in rows:
    fa = a_dir + "/" + r["file"].split("/")[-1]
    fb = b_dir + "/" + r["file"].split("/")[-1]
    ta = load_file(fa); tb = load_file(fb)
    for k in ta:
        x, y = ta[k].float(), tb[k].float()
        mse = torch.nn.functional.mse_loss(x, y).item()
        cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
        rel = (x - y).norm().item() / x.norm().item()
        sid = r["sample_id"]
        print(f"{sid} {k}: mse={mse:.6f} cos={cos:.6f} rel_l2={rel:.4f} std_a={x.std().item():.3f}")
