"""How much of a LoRA update survives a bf16 merge? CPU only, one tensor at a time.

For every LoRA target W (bf16 in the official checkpoint): delta = (alpha/r) * B @ A in fp32. The bf16 merge stores
bf16(W + bf16(delta)) as PEFT's merge_and_unload does on bf16 weights; the fp32 merge stores W + delta exactly.
Reports, pooled over all targets: retained = <eff, delta> / ||delta||^2 (share of the update kept along its own
direction), rel_err = ||eff - delta|| / ||delta||, and the share of entries whose update is rounded away entirely.

    python scripts/merge_rounding.py --base_dir <snapshot> --adapter checkpoints/hf/f_grpo_comet_s0 [...]
"""
import argparse
import json
import os

import torch
from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--adapter", nargs="+", required=True)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.base_dir, "model.safetensors.index.json")))["weight_map"]
    for ad in a.adapter:
        cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
        scale = cfg["lora_alpha"] / cfg["r"]
        f = safe_open(os.path.join(ad, "adapter_model.safetensors"), "pt")
        keys = [k for k in f.keys() if "lora_A" in k]
        dot = dd = ee = zero = nz = 0.0
        for k in keys:
            A = f.get_tensor(k).float()
            B = f.get_tensor(k.replace("lora_A", "lora_B")).float()
            wk = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            with safe_open(os.path.join(a.base_dir, idx[wk]), "pt") as g:
                W = g.get_tensor(wk)
            assert W.dtype == torch.bfloat16, W.dtype
            delta = scale * (B @ A)
            merged = W + delta.to(torch.bfloat16)          # bf16 arithmetic, rounded to bf16
            eff = merged.float() - W.float()
            err = eff - delta
            dot += float((eff * delta).sum()); dd += float((delta * delta).sum()); ee += float((err * err).sum())
            m = delta != 0
            nz += float(m.sum()); zero += float(((eff == 0) & m).sum())
        print(f"{os.path.basename(ad.rstrip('/'))}: targets {len(keys)}  retained {dot / dd:.3f}  "
              f"rel_err {(ee / dd) ** 0.5:.3f}  entries rounded away {zero / nz:.3f}", flush=True)


if __name__ == "__main__":
    main()
