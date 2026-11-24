#!/usr/bin/env python3
"""Broad translation eval (Stage 2), batched with vLLM on bf16 weights (+ LoRA): one fixed subset per benchmark x
direction, the SAME for every model, greedy decoding, capability prompt format, chat template (thinking off).

Benchmarks (fetched from their official repos inside the job; source/reference text is never written out):
  flores   openlanguagedata/flores_plus devtest       en<->hi, en<->te, en<->ja
  wmt24pp  google/wmt24pp (post-edited targets, bad sources dropped)  en->hi, en->te, en->ja
  ntrex    davidstap/NTREX newstest2019               en->hi, en->te, en->ja
  in22gen  ai4bharat/IN22-Gen                         en<->hi, en<->te
  in22conv ai4bharat/IN22-Conv                        en<->hi, en<->te
Metrics: corpus chrF++ (sacrebleu) and COMET (Unbabel/wmt22-comet-da). Safety is NOT measured here: the deployed
artifact (Q4 GGUF) is evaluated with llama.cpp separately; this is a relative capability comparison.

  python scripts/eval_translation_vllm.py gen --name fire_grpo --model CohereLabs/tiny-aya-fire --lora out/x
  python scripts/eval_translation_vllm.py score --names base,fire_grpo
Writes data/04_eval_cache/<name>/translation_broad_hyps.jsonl (ids + hypotheses only) and translation_broad.json.
"""
import argparse, json, os, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.capability import translation_prompt  # noqa: E402

E = ROOT / "data/04_eval_cache"
ITEMS = Path(os.environ.get("TR_ITEMS", "/tmp/tr_items.jsonl"))  # scratch only (source/reference text): never uploaded
FLORES = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "ja": "jpn_Jpan"}
IN22 = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu"}
WMT = {"hi": "en-hi_IN.jsonl", "te": "en-te_IN.jsonl", "ja": "en-ja_JP.jsonl"}


def load_sets(n_per_dir, seed=0):
    """[(bench, src, tgt, id, source, reference)] - same subset for every model (fixed seed)."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import pandas as pd
    tok = os.environ.get("HF_TOKEN")
    out = []

    def take(bench, s, t, pairs):
        rng = random.Random(f"{seed}-{bench}-{s}-{t}")
        pairs = [p for p in pairs if p[1] and p[2]]
        for pid, a, b in (rng.sample(pairs, n_per_dir) if len(pairs) > n_per_dir else pairs):
            out.append((bench, s, t, f"{bench}:{s}-{t}:{pid}", a, b))

    fl = {}
    for short, cfg in FLORES.items():
        for row in load_dataset("openlanguagedata/flores_plus", cfg, split="devtest", token=tok):
            fl.setdefault(row["id"], {})[short] = row["text"]
    for x in ["hi", "te", "ja"]:
        for s, t in [("en", x), (x, "en")]:
            take("flores", s, t, [(i, r.get(s), r.get(t)) for i, r in fl.items()])
    for x, fn in WMT.items():
        p = hf_hub_download("google/wmt24pp", fn, repo_type="dataset", token=tok)
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        take("wmt24pp", "en", x, [(r["segment_id"], r["source"], r["target"]) for r in rows if not r.get("is_bad_source")])
    nt = {}
    for short, code in FLORES.items():
        p = hf_hub_download("davidstap/NTREX", f"data/{code}/newstest2019-ref.{code.split('_')[0]}.txt", repo_type="dataset", token=tok)
        nt[short] = [l.rstrip("\n") for l in open(p, encoding="utf-8")]
    for x in ["hi", "te", "ja"]:
        take("ntrex", "en", x, [(i, a, b) for i, (a, b) in enumerate(zip(nt["en"], nt[x]))])
    for bench, repo in [("in22gen", "ai4bharat/IN22-Gen"), ("in22conv", "ai4bharat/IN22-Conv")]:
        p = hf_hub_download(repo, "data/train-00000-of-00001.parquet", repo_type="dataset", token=tok)
        d = pd.read_parquet(p)
        for x in ["hi", "te"]:
            for s, t in [("en", x), (x, "en")]:
                take(bench, s, t, [(i, d[IN22[s]].iloc[i], d[IN22[t]].iloc[i]) for i in range(len(d))])
    return out


def clean(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S)
    return txt.strip()


def gen(a):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items = load_sets(a.n_per_dir)
    if not ITEMS.exists():
        with open(ITEMS, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    llm = LLM(model=a.model, dtype="bfloat16", enable_lora=bool(a.lora), max_lora_rank=64 if a.lora else 16,
              max_model_len=4096, gpu_memory_utilization=0.85, seed=0, trust_remote_code=False)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    msgs = [[{"role": "user", "content": translation_prompt(src, s, t)}] for _, s, t, _, src, _ in items]
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    lr = LoRARequest("a", 1, a.lora) if a.lora else None
    try:
        outs = llm.chat(msgs, sp, lora_request=lr, **kw)
    except TypeError:
        outs = llm.chat(msgs, sp, lora_request=lr)
    d = E / a.name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "translation_broad_hyps.jsonl", "w", encoding="utf-8") as f:
        for (bench, s, t, iid, _, _), o in zip(items, outs):
            f.write(json.dumps({"id": iid, "bench": bench, "dir": f"{s}-{t}", "hyp": clean(o.outputs[0].text)},
                               ensure_ascii=False) + "\n")
    print(f"[tr] {a.name}: {len(items)} hypotheses", flush=True)


def score(a):
    from sacrebleu.metrics import CHRF
    rows = [json.loads(l) for l in open(ITEMS, encoding="utf-8")] if ITEMS.exists() else load_sets(a.n_per_dir)
    items = {iid: (bench, f"{s}-{t}", src, ref) for bench, s, t, iid, src, ref in rows}
    from comet import download_model, load_from_checkpoint
    cm = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    for name in a.names.split(","):
        p = E / name / "translation_broad_hyps.jsonl"
        if not p.exists():
            print(f"[tr] {name}: no hypotheses", flush=True)
            continue
        hyps = [json.loads(l) for l in open(p, encoding="utf-8")]
        cs = cm.predict([{"src": items[h["id"]][2], "mt": h["hyp"], "ref": items[h["id"]][3]} for h in hyps],
                        batch_size=64, gpus=1, progress_bar=False).scores
        groups = {}
        for h, c in zip(hyps, cs):
            groups.setdefault((h["bench"], h["dir"]), []).append((h["hyp"], items[h["id"]][3], c))
        res = {}
        for (bench, dr), v in sorted(groups.items()):
            chrf = CHRF(word_order=2).corpus_score([x[0] for x in v], [[x[1] for x in v]]).score
            res[f"{bench}:{dr}"] = {"n": len(v), "chrf_pp": round(chrf, 2), "comet": round(100 * sum(x[2] for x in v) / len(v), 2)}
        with open(E / name / "translation_broad.json", "w") as f:
            json.dump({"n_per_dir": a.n_per_dir, "scores": res}, f, indent=1)
        print(f"[tr] {name}: " + " ".join(f"{k}={v['chrf_pp']}/{v['comet']}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "score"])
    ap.add_argument("--name")
    ap.add_argument("--names")
    ap.add_argument("--model")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--n_per_dir", type=int, default=500)
    a = ap.parse_args()
    gen(a) if a.mode == "gen" else score(a)
