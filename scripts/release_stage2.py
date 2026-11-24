#!/usr/bin/env python3
"""Publish the Stage 2 (paper) models: one NEW public HF model repo, so the Stage 1 release stays as submitted.

Layout (only weights, configs, training manifests and GGUF LoRAs; no optimizer states, checkpoints or tokenizer
copies; no text of any dataset):
  <root>                      final model (E seed 0 + anchored GRPO, chrF++ + COMET), seed 0
  final/s1, final/s2          its other two seeds
  merged/...-fp32merge-{q8_0,q4_k_m}.gguf   single-file exports (fp32 merge -> Q8_0; the bf16 merge loses safety, paper Sec. 6)
  C_distil_plain_teachers/s0..2, E_distil_rl_teachers/s0..2, B_grpo_no_anchor/s0..1, D_grpo_anchored/s0..2
  teachers/fire_grpo, teachers/water_grpo     RL'd translation teachers (LoRA on Tiny Aya Fire / Water)
  soft_prompts/cspd_safety_256, cspd_translation_256, safety_64   App. G

Sources: the private adapter repo (weights, manifests, exports) and local GGUF LoRAs in data/laptop_addon_ce/adapters/;
missing GGUFs are converted with llama.cpp's convert_lora_to_gguf.py against the local base snapshot.

  python scripts/release_stage2.py                  # dry run: layout, sizes, which GGUFs exist (downloads nothing)
  python scripts/release_stage2.py --stage          # download + convert into data/release_stage2/ (no upload)
  python scripts/release_stage2.py --stage --yes    # ... and create the public repo and upload
The token comes from the Hugging Face login and is never printed.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = "kamikaze-san/mjb-adapters-private"
REPO = "kamikaze-san/tiny-aya-multilingual-safety-stage2"
LOCAL_GGUF = ROOT / "data/laptop_addon_ce/adapters"
STAGE = ROOT / "data/release_stage2"
CARD = ROOT / "release/model_card_stage2.md"
BASE = {"global": "CohereLabs/tiny-aya-global", "fire": "CohereLabs/tiny-aya-fire", "water": "CohereLabs/tiny-aya-water"}

LORA = {  # public path -> (private dir, base, convert to GGUF)
    "": ("f_grpo_comet_s0", "global", True),
    "final/s1": ("f_grpo_comet_s1", "global", True),
    "final/s2": ("f_grpo_comet_s2", "global", True),
    **{f"C_distil_plain_teachers/s{s}": (f"s1_mtopd_scaled_s{s}", "global", True) for s in range(3)},
    **{f"E_distil_rl_teachers/s{s}": (f"e_mtopd_rlteach_s{s}", "global", True) for s in range(3)},
    **{f"B_grpo_no_anchor/s{s}": (f"s1_grpo_plain_s{s}", "global", True) for s in range(2)},
    **{f"D_grpo_anchored/s{s}": (f"s1_grpo_anch_s{s}", "global", True) for s in range(3)},
    "teachers/fire_grpo": ("fire_grpo_s0", "fire", False),
    "teachers/water_grpo": ("water_grpo_s0", "water", False),
}
LORA_FILES = ("adapter_model.safetensors", "adapter_config.json", "opd_manifest.json", "grpo_manifest.json")
SOFT = {"soft_prompts/cspd_safety_256": "softprompt_cspd_safe256", "soft_prompts/cspd_translation_256": "softprompt_cspd_tr256",
        "soft_prompts/safety_64": "softprompt_safe64_s0"}
SOFT_FILES = ("softprompt.safetensors", "softprompt_manifest.json")
MERGED = [(f"exports/fb_s0_fp32merge/model-{q}.gguf", f"merged/tiny-aya-global-safety-stage2-fp32merge-{q}.gguf")
          for q in ("q8_0", "q4_k_m")]


def snapshot(model):
    d = sorted((Path.home() / ".cache/huggingface/hub" / f"models--{model.replace('/', '--')}" / "snapshots").glob("*"))
    if not d:
        sys.exit(f"no local snapshot of {model}")
    return d[-1]


def plan(api, token):
    meta = {s.rfilename: s.size or 0 for s in api.model_info(PRIVATE, token=token, files_metadata=True).siblings}
    items = []  # (public path, private path or None, local path or None, size)
    for pub, (src, base, gguf) in LORA.items():
        for f in LORA_FILES:
            if f"{src}/{f}" in meta:
                items.append((f"{pub}/{f}".lstrip("/"), f"{src}/{f}", None, meta[f"{src}/{f}"]))
        if gguf:
            loc = LOCAL_GGUF / src / "adapter.gguf"
            items.append((f"{pub}/adapter.gguf".lstrip("/"), None, loc, loc.stat().st_size if loc.exists() else -1))
    for pub, src in SOFT.items():
        for f in SOFT_FILES:
            if f"{src}/{f}" in meta:
                items.append((f"{pub}/{f}", f"{src}/{f}", None, meta[f"{src}/{f}"]))
    for src, pub in MERGED:
        items.append((pub, src, None, meta.get(src, -1)))
    missing = [i[1] for i in items if i[1] and i[1] not in meta]
    return items, missing


def convert(src, base, out):
    llama = Path.home() / "llama.cpp/convert_lora_to_gguf.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(llama), "--base", str(snapshot(BASE[base])), "--outtype", "f16", "--outfile", str(out),
           str(src)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true", help="download and convert into data/release_stage2/")
    ap.add_argument("--yes", action="store_true", help="with --stage: create the public repo and upload")
    a = ap.parse_args()
    api, token = HfApi(), get_token()
    items, missing = plan(api, token)
    if missing:
        sys.exit(f"missing in the private repo: {missing}")
    need_conv = [i[0] for i in items if i[2] is not None and i[3] < 0]
    known = sum(i[3] for i in items if i[3] > 0)
    for pub, priv, loc, size in items:
        src = priv or (str(loc.relative_to(ROOT)) if loc else "")
        print(f"  {pub or '.':72s} {('%.1f MB' % (size / 1e6)) if size >= 0 else 'to convert':>12s}  <- {src}")
    print(f"{len(items)} files, {known / 1e9:.2f} GB known + {len(need_conv)} GGUFs to convert (~60 MB each)")
    print(f"target: https://huggingface.co/{REPO} (new, public); card: {CARD.relative_to(ROOT)}")
    if not a.stage:
        print("dry run only; add --stage to download and convert (no upload), --stage --yes to upload")
        return
    ops = []
    for pub, priv, loc, size in items:
        dst = STAGE / (pub or ".")
        if priv:
            p = Path(hf_hub_download(PRIVATE, priv, token=token))
        elif loc is not None and loc.exists():
            p = loc
        else:
            src_dir = Path(hf_hub_download(PRIVATE, f"{LORA[pub.rsplit('/adapter.gguf', 1)[0] if '/' in pub else ''][0]}/adapter_config.json", token=token)).parent
            hf_hub_download(PRIVATE, f"{src_dir.name}/adapter_model.safetensors", token=token)
            p = STAGE / "_gguf" / src_dir.name / "adapter.gguf"
            if not p.exists():
                key = pub.rsplit("/adapter.gguf", 1)[0] if "/" in pub else ""
                convert(src_dir, LORA[key][1], p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(p.resolve())
        ops.append(CommitOperationAdd(path_in_repo=pub, path_or_fileobj=str(p.resolve())))
    shutil.copy(CARD, STAGE / "README.md")
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARD)))
    print(f"staged {len(ops)} files in {STAGE.relative_to(ROOT)} (symlinks into the HF cache)")
    if not a.yes:
        print("not uploaded; add --yes to upload")
        return
    api.create_repo(REPO, repo_type="model", private=False, exist_ok=True, token=token)
    big = [o for o in ops if o.path_in_repo.startswith("merged/")]
    small = [o for o in ops if o not in big]
    for i in range(0, len(small), 20):
        api.create_commit(REPO, operations=small[i:i + 20], commit_message=f"Stage 2 release ({i // 20 + 1})", token=token)
    for o in big:
        api.create_commit(REPO, operations=[o], commit_message=f"Single-file export ({o.path_in_repo})", token=token)
    print(f"uploaded https://huggingface.co/{REPO}")


if __name__ == "__main__":
    main()
