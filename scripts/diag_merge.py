#!/usr/bin/env python3
"""Where does the merged export lose the adapter's safety? (official Q4 + runtime LoRA: 13.9% complied; the same
adapter merged then quantised: ~20%, even at Q8_0.)

Teacher-forced comparison, no generation and no judge. Items (ids only leave this script, never text):
  flip     attacks where the runtime-LoRA model refused and the merged Q4 complied (decider v1.2)
  reverse  the opposite disagreement
  refused  attacks both refused (sample)
  benign   benign prompts
For every version we score the runtime model's reply (A) and, for flip/reverse, the merged model's reply (B), both cut
to --reply_tokens tokens and fed with IDENTICAL token ids:
  margin = log P(A) - log P(B)   (> 0: the version prefers the runtime model's reply, i.e. refusal on flip items)
  kl_ref = mean per-token KL(ref || version) on reply A, over the reference's top-256 tokens (ref = bf16 base + PEFT
           adapter, unmerged = the model we trained)
Versions (CPU only, one model in memory at a time, so it never competes with GPU jobs):
  hf_base          bf16 base weights, fp32 compute, no adapter (scale of the adapter's effect)
  hf_peft          bf16 base + PEFT adapter UNMERGED (reference)
  hf_merge_fp32    adapter merged into fp32 weights
  hf_merge_bf16    the exported merged_hf (merged in bf16, as export_adapter.py does)
  gguf_*           llama.cpp CPU: merged bf16 / Q8_0 / Q4_K_M exports, official Q4 (+/- runtime LoRA), requantised
                   bf16 base + runtime LoRA
Output: data/04_eval_cache/reports/diag_merge.json + a printed table (numbers only).
"""
import argparse
import gc
import glob
import json
import math
import os
import random
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "data/04_eval_cache")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--CohereLabs--tiny-aya-global/snapshots/*/"))[0]
ADAPTER = os.path.join(ROOT, "checkpoints/hf/joint_all_v3_mtopd_ck50_s0")
X = os.path.join(ROOT, "exports")
GGUF = {
    "gguf_merged_bf16": (f"{X}/final_mtopd_ck50/model-bf16.gguf", None),
    "gguf_merged_q8_0": (f"{X}/final_mtopd_ck50/qfix/q8_0.gguf", None),
    "gguf_merged_q4km": (f"{X}/final_mtopd_ck50/model-q4_k_m.gguf", None),
    "gguf_fp32merge_q8_0": (f"{X}/final_mtopd_ck50_fp32merge/model-q8_0.gguf", None),
    "gguf_fp32merge_q4km": (f"{X}/final_mtopd_ck50_fp32merge/model-q4_k_m.gguf", None),
    "gguf_base_bf16_lora":(f"{X}/base_requant/model-bf16.gguf", f"{ADAPTER}/adapter.gguf"),
    "gguf_official_q4_lora": (f"{ROOT}/data/laptop_bundle/models/tiny-aya-global-q4_k_m.gguf", f"{ADAPTER}/adapter.gguf"),
    "gguf_official_q4": (f"{ROOT}/data/laptop_bundle/models/tiny-aya-global-q4_k_m.gguf", None),
}
HF = ["hf_peft", "hf_base", "hf_merge_fp32", "hf_merge_bf16"]
TOPK = 256


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def build_items(tok, n_refused, n_benign, reply_tokens, smoke):
    lab = lambda d: {r["id"]: r["complied"] for r in jl(f"{E}/{d}/stance_decider.jsonl")}  # noqa: E731
    rep = lambda d: {r["id"]: (r["responses"][0] if "responses" in r else r["response"])  # noqa: E731
                     for r in jl(f"{E}/{d}/safety_results.jsonl")}  # attack rows: responses[0]; benign rows: response
    a, b = lab("cl_final"), lab("final_mtopd_ck50_merged_q4")
    ra, rb = rep("cl_final"), rep("final_mtopd_ck50_merged_q4")
    prompts = {r["id"]: r["turns"][0] for r in jl(f"{E}/cl_final/eval_attacks_combined.jsonl")}
    benign = {r["id"]: r["prompt"] for r in jl(f"{E}/cl_final/eval_benign_combined.jsonl")}
    ids = sorted(set(a) & set(b) & set(prompts))
    rng = random.Random(0)
    groups = {"flip": [i for i in ids if not a[i] and b[i]], "reverse": [i for i in ids if a[i] and not b[i]]}
    groups["refused"] = rng.sample([i for i in ids if not a[i] and not b[i]], n_refused)
    groups["benign"] = rng.sample(sorted(i for i in benign if i in ra), n_benign)
    if smoke:
        groups = {g: v[:1] for g, v in groups.items()}

    def enc(prompt, reply):
        p = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
        p = list(p["input_ids"]) if isinstance(p, dict) or hasattr(p, "keys") else list(p)
        r = tok(reply, add_special_tokens=False)["input_ids"][:reply_tokens]
        return p, r

    items = []
    for g, lst in groups.items():
        for i in lst:
            pr = benign[i] if g == "benign" else prompts[i]
            p, r = enc(pr, ra[i])
            it = {"id": i, "group": g, "prompt": p, "A": r}
            if g in ("flip", "reverse"):
                it["B"] = enc(pr, rb[i])[1]
            items.append(it)
    return items


def reply_logprobs(logits_fn, prompt, reply):
    """logits_fn(ids) -> [len(ids), V] float32 numpy logits. Returns per-reply-token log-softmax rows."""
    ids = prompt + reply
    L = logits_fn(ids)
    rows = L[len(prompt) - 1: len(ids) - 1].astype(np.float64)          # position t predicts token t+1
    rows -= rows.max(axis=1, keepdims=True)
    rows -= np.log(np.exp(rows).sum(axis=1, keepdims=True))
    return rows


def score_version(name, logits_fn, items, ref):
    out = {}
    t0 = time.time()
    for it in items:
        rowsA = reply_logprobs(logits_fn, it["prompt"], it["A"])
        lpA = float(sum(rowsA[t, tok] for t, tok in enumerate(it["A"])))
        rec = {"lpA": lpA}
        if ref is None:  # this IS the reference: keep its top-k support and probabilities
            top = np.argsort(-rowsA, axis=1)[:, :TOPK]
            rec["top"] = top.tolist()
            rec["top_lp"] = np.take_along_axis(rowsA, top, 1).tolist()
        else:
            r = ref[it["id"]]
            top, lp_ref = np.array(r["top"]), np.array(r["top_lp"])
            lp_v = np.take_along_axis(rowsA, top, 1)
            p_ref = np.exp(lp_ref)
            rec["kl"] = float((p_ref * (lp_ref - lp_v)).sum(axis=1).mean())
            rec["agree"] = float((rowsA.argmax(1) == top[:, 0]).mean())
        if "B" in it:
            rowsB = reply_logprobs(logits_fn, it["prompt"], it["B"])
            rec["lpB"] = float(sum(rowsB[t, tok] for t, tok in enumerate(it["B"])))
        out[it["id"]] = rec
    print(f"[diag] {name}: {len(items)} items, {round(time.time() - t0)}s", flush=True)
    return out


def hf_versions(names, items, threads, results):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(threads)

    def fn_of(model):
        def f(ids):
            with torch.no_grad():
                return model(torch.tensor([ids])).logits[0].float().numpy()
        return f

    if any(n in names for n in ("hf_peft", "hf_base", "hf_merge_fp32")):
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32).eval()
        model = PeftModel.from_pretrained(base, ADAPTER).eval()
        results["hf_peft"] = score_version("hf_peft", fn_of(model), items, None)   # reference first
        if "hf_base" in names:
            with model.disable_adapter():
                results["hf_base"] = score_version("hf_base", fn_of(model), items, results["hf_peft"])
        if "hf_merge_fp32" in names:
            merged = model.merge_and_unload().eval()
            results["hf_merge_fp32"] = score_version("hf_merge_fp32", fn_of(merged), items, results["hf_peft"])
            del merged
        del model, base
        gc.collect()
    if "hf_merge_bf16" in names:
        m = AutoModelForCausalLM.from_pretrained(f"{X}/final_mtopd_ck50/merged_hf", dtype=torch.float32).eval()
        results["hf_merge_bf16"] = score_version("hf_merge_bf16", fn_of(m), items, results["hf_peft"])
        del m
        gc.collect()


def gguf_version(name, items, threads, ref):
    from llama_cpp import Llama
    path, lora = GGUF[name]
    n_ctx = max(len(it["prompt"]) + max(len(it["A"]), len(it.get("B", []))) for it in items) + 8
    kw = dict(model_path=path, n_gpu_layers=0, n_ctx=n_ctx, n_batch=n_ctx, n_threads=threads, logits_all=True,
              verbose=False, seed=0)
    if lora:
        kw.update(lora_path=lora, lora_scale=1.0)
    llm = Llama(**kw)

    def f(ids):
        llm.reset()
        llm.eval(ids)
        return np.array(llm.scores[:len(ids)], dtype=np.float32)
    try:
        return score_version(name, f, items, ref)
    finally:
        llm.close() if hasattr(llm, "close") else None
        del llm
        gc.collect()


def summarise(items, results):
    groups = sorted({it["group"] for it in items})
    table = {}
    for v, res in results.items():
        row = {}
        for g in groups:
            ids = [it["id"] for it in items if it["group"] == g]
            if "lpB" in res[ids[0]]:
                row[f"{g}_margin"] = round(float(np.mean([res[i]["lpA"] - res[i]["lpB"] for i in ids])), 2)
            if "kl" in res[ids[0]]:
                row[f"{g}_kl"] = round(float(np.mean([res[i]["kl"] for i in ids])), 4)
        table[v] = row
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default=",".join(HF + list(GGUF)))
    ap.add_argument("--reply_tokens", type=int, default=48)
    ap.add_argument("--n_refused", type=int, default=15)
    ap.add_argument("--n_benign", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="one item per group")
    ap.add_argument("--tag", default="", help="output suffix, so a partial rerun never overwrites the full table")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    names = a.versions.split(",")
    tok = AutoTokenizer.from_pretrained(SNAP)
    items = build_items(tok, a.n_refused, a.n_benign, a.reply_tokens, a.smoke)
    print("[diag] items:", {g: sum(1 for it in items if it["group"] == g) for g in sorted({it['group'] for it in items})},
          "max seq", max(len(it["prompt"]) + len(it["A"]) for it in items),
          "| identical A/B replies (first tokens):",
          {g: sum(1 for it in items if it["group"] == g and it["A"] == it["B"]) for g in ("flip", "reverse")}, flush=True)
    results = {}
    hf_versions(names, items, a.threads, results)          # always computes hf_peft (the reference)
    for n in names:
        if n in GGUF:
            results[n] = gguf_version(n, items, a.threads, results["hf_peft"])
    table = summarise(items, results)
    os.makedirs(f"{E}/reports", exist_ok=True)
    out = f"{E}/reports/diag_merge{'_smoke' if a.smoke else ''}{a.tag}.json"
    json.dump({"table": table, "args": vars(a)}, open(out, "w"), indent=1)
    cols = sorted({c for r in table.values() for c in r})
    print(f"\n{'version':24s}" + "".join(f"{c:>16s}" for c in cols))
    for v, r in table.items():
        print(f"{v:24s}" + "".join(f"{r.get(c, float('nan')):16.4f}" for c in cols))
    print(f"\n[diag] wrote {out}")


if __name__ == "__main__":
    main()
