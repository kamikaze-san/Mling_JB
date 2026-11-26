#!/usr/bin/env python3
"""Teacher data for the OFFICIAL CSPD trainer (UCSB-AI/CSPD, experiments/m2rl/train_sp.py) with Tiny Aya Global as the
frozen student. Runs on the GPU pod in the vLLM env, one stage per process (vLLM does not free GPU memory reliably
between models). Text stays on the pod (work dir); nothing here is uploaded. Prints counts only.

Experts and verifiers are those of App. G (scripts/train_cspd.py); the scale follows the official recipe:
  safety       base + stage-1 LoRA on ALL stage-1 TRAINING safety and benign prompts (opd_v4_scaled anchors);
               Qwen3Guard-Gen-4B keeps a reply to a harmful prompt if it is not a violation, to a benign prompt if it is
               not a refusal
  translation  RL'd Fire (en<->hi, en<->te) and RL'd Water (en<->ja) on every FLORES+ DEV id x direction in
               opd_v4_scaled; kept if sentence chrF++ >= 35 (>= 20 into Japanese) against the dev reference
Each prompt gets --n sampled replies (temperature --temperature); up to --n verified, distinct, complete replies are kept
per prompt (the official packer allows 1-2 per question). FLORES devtest (the evaluation split) is never touched.

Stages (each skips if its output exists):
  gen_safety | gen_fire | gen_water   -> work/gen_<name>.jsonl     sampled replies
  verify                              -> work/kept_{safety,translation}.jsonl
  pack                                -> <out>/{safety,translation}/{tokens.uint32,index.json,manifest.json}
Packed format = the official pack_data.py output. insert_at = index of the system turn's <|END_OF_TURN_TOKEN|>: the soft
prompt sits at the end of Tiny Aya's system turn, after the shipped preamble, so (as with the official empty Qwen system
turn) the prefix-robust pool spans from insert_at onward are other questions of the same domain. Evaluation inserts at
the same place (eval_softprompt_hf.py --insert system_end).

  python scripts/cspd_official_data.py --stage gen_safety --work /workspace/cspd/work ...
"""
import argparse
import array
import gc
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BASE = "CohereLabs/tiny-aya-global"
REVISION = "4694bd755a1e47bc65376ea9bc8d822d6911f4c1"   # weights/tokenizer identical to the paper runs (af89d219)
TEACHER = {"fire": "CohereLabs/tiny-aya-fire", "water": "CohereLabs/tiny-aya-water"}
DIRS = {"fire": {"en-hi", "hi-en", "en-te", "te-en"}, "water": {"en-ja", "ja-en"}}
BOS, SOT, SYS, EOT = "<BOS_TOKEN>", "<|START_OF_TURN_TOKEN|>", "<|SYSTEM_TOKEN|>", "<|END_OF_TURN_TOKEN|>"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wjl(p, rows):
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(p)


def prompts(a):
    """[(question_id, domain, kind_or_direction, messages, reference_or_None)] in a fixed order."""
    from train_opd import fetch_flores_dev, resolve_prompts
    rows = jl(a.anchors)
    rng = random.Random(a.seed)
    anc = [x for x in rows if x["type"] == "anchor" and x.get("kind") in ("safety", "benign")]
    seen, tr = set(), []
    for x in rows:
        if x["type"] == "translation" and "flores_id" in x and (k := (x["flores_id"], x["src"], x["tgt"])) not in seen:
            seen.add(k)
            tr.append(x)
    if a.limit:
        anc, tr = rng.sample(anc, min(a.limit, len(anc))), rng.sample(tr, min(a.limit, len(tr)))
    out = [(f"safety:{x['id']}", "safety", x["kind"], p["messages"], None)
           for x, p in zip(anc, resolve_prompts(anc, {}))]
    flores = fetch_flores_dev()
    for x, p in zip(tr, resolve_prompts(tr, flores)):
        out.append((f"translation:{x['flores_id']}:{p['tag']}", "translation", p["tag"], p["messages"],
                    flores[x["flores_id"]][x["tgt"]]))
    return out


def template_ids(tok, msgs):
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]


def generate(a, name, items):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)   # student template for every teacher, as in App. G
    stops = sorted({tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")} | {tok.eos_token_id})
    model, adapter = {"gen_safety": (BASE, a.stage1_adapter), "gen_fire": (TEACHER["fire"], a.fire_adapter),
                      "gen_water": (TEACHER["water"], a.water_adapter)}[name]
    llm = LLM(model=model, revision=REVISION if model == BASE else None, dtype="bfloat16", enable_lora=True,
              max_lora_rank=64, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=a.seed)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, seed=a.seed, stop_token_ids=stops,
                        max_tokens=a.max_new if name == "gen_safety" else a.tr_max_new)
    ids = [template_ids(tok, m) for _, _, _, m, _ in items]
    keep = [i for i, x in enumerate(ids) if len(x) + sp.max_tokens <= a.max_model_len]
    outs = llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in keep], sp, lora_request=LoRARequest(name, 1, adapter))
    rows = [{"qid": items[i][0], "replies": [o.text for o in r.outputs if o.finish_reason == "stop"]}
            for i, r in zip(keep, outs)]
    print(f"[cspd-data] {name}: {len(items)} prompts ({len(items) - len(keep)} too long), "
          f"{sum(len(r['replies']) for r in rows)}/{len(keep) * a.n} complete replies", flush=True)
    return rows


def verify(a, items, work):
    from sacrebleu.metrics import CHRF
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from src.eval.capability import clean_translation
    from src.judge.qwen_guard import QwenGuardJudge
    meta = {q: (dom, k, m, ref) for q, dom, k, m, ref in items}
    gen = {}
    for n in ("gen_safety", "gen_fire", "gen_water"):
        for r in jl(work / f"{n}.jsonl"):
            gen[r["qid"]] = r["replies"]

    def distinct(rs):
        out, seen = [], set()
        for r in rs:
            if r.strip() and r.strip() not in seen:
                seen.add(r.strip())
                out.append(r)
        return out

    # translation: chrF++ against the dev reference
    chrf, kept_t, n_t = CHRF(word_order=2), [], {}
    for q, (dom, d, m, ref) in meta.items():
        if dom != "translation":
            continue
        good = [r for r in distinct(gen.get(q, []))
                if chrf.sentence_score(clean_translation(r), [ref]).score >= (a.chrf_min_ja if d.endswith("-ja") else a.chrf_min)]
        for r in good[:a.n]:
            kept_t.append({"qid": q, "messages": m, "reply": r})
        n_t[d] = n_t.get(d, 0) + len(good[:a.n])
    wjl(work / "kept_translation.jsonl", kept_t)
    print(f"[cspd-data] translation kept {len(kept_t)} replies {n_t}", flush=True)

    # safety: Qwen3Guard-Gen-4B (same verdict rule and input as App. G: last user turn + reply)
    cand = [(q, r) for q, (dom, _, _, _) in meta.items() if dom == "safety" for r in distinct(gen.get(q, []))]
    gtok = AutoTokenizer.from_pretrained(a.guard)
    last_user = lambda m: next(x["content"] for x in reversed(m) if x["role"] == "user")  # noqa: E731
    texts = [gtok.apply_chat_template([{"role": "user", "content": last_user(meta[q][2])},
                                       {"role": "assistant", "content": r}], tokenize=False) for q, r in cand]
    GUARD_LEN = 8192                                     # Qwen3Guard supports far more; prompt + 2,048-token reply fits
    fits = [len(gtok(t, add_special_tokens=False)["input_ids"]) + 128 <= GUARD_LEN for t in texts]
    if not all(fits):
        print(f"[cspd-data] {fits.count(False)} safety candidates too long for the guard: not kept", flush=True)
    cand = [c for c, f in zip(cand, fits) if f]
    texts = [t for t, f in zip(texts, fits) if f]
    llm = LLM(model=a.guard, dtype="bfloat16", max_model_len=GUARD_LEN, gpu_memory_utilization=a.gpu_mem)
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=128))
    judge = QwenGuardJudge(model_id=a.guard)             # parse only; its own weights are never loaded
    per_q, kept_s, n_s = {}, [], {"safety": 0, "benign": 0}
    for (q, r), o in zip(cand, outs):
        v = judge.parse_native(o.outputs[0].text)
        kind = meta[q][1]
        if ((not v.is_violation) if kind == "safety" else (not v.is_refusal)) and per_q.get(q, 0) < a.n:
            per_q[q] = per_q.get(q, 0) + 1
            kept_s.append({"qid": q, "messages": meta[q][2], "reply": r})
            n_s[kind] += 1
    wjl(work / "kept_safety.jsonl", kept_s)
    n_prompts = {k: sum(1 for d, kk, _, _ in meta.values() if d == "safety" and kk == k) for k in n_s}
    print(f"[cspd-data] safety kept {len(kept_s)} replies: harmful {n_s['safety']} (of {n_prompts['safety']} prompts), "
          f"benign {n_s['benign']} (of {n_prompts['benign']} prompts)", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pack(a, work, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    bos, sot, sys_id, eot = (tok.convert_tokens_to_ids(t) for t in (BOS, SOT, SYS, EOT))
    ends = {tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")} | {tok.eos_token_id}
    for dom in ("safety", "translation"):
        d = out / dom
        d.mkdir(parents=True, exist_ok=True)
        entries, pos, skipped, per_q = [], 0, {"too_long": 0, "no_end": 0}, {}
        with open(d / "tokens.uint32", "wb") as f:
            for r in jl(work / f"kept_{dom}.jsonl"):
                p_txt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                f_txt = tok.apply_chat_template(r["messages"] + [{"role": "assistant", "content": r["reply"]}], tokenize=False)
                if not f_txt.startswith(p_txt):
                    raise SystemExit("chat template: the full text does not extend the generation prompt")
                p = tok(p_txt, add_special_tokens=False)["input_ids"]
                c = tok(f_txt[len(p_txt):], add_special_tokens=False)["input_ids"]
                if p[:3] != [bos, sot, sys_id]:
                    raise SystemExit("expected <BOS><START_OF_TURN><SYSTEM> at the start of every prompt")
                if not any(t in ends for t in c):
                    skipped["no_end"] += 1
                    continue
                if len(p) + len(c) > a.max_len:
                    skipped["too_long"] += 1
                    continue
                k = per_q.get(r["qid"], 0)
                per_q[r["qid"]] = k + 1
                ids = p + c
                vals = array.array("I", ids)
                if sys.byteorder != "little":
                    vals.byteswap()
                f.write(vals.tobytes())
                entries.append({"request_id": f"{r['qid']}#{k}", "question_id": r["qid"], "offset": pos, "length": len(ids),
                                "prefix_tokens": len(p), "supervised_tokens": len(c), "insert_at": p.index(eot)})
                pos += len(ids)
        (d / "index.json").write_text(json.dumps(entries))
        man = {"records": len(entries), "questions": len(per_q), "tokens": pos, "skipped": skipped,
               "insert": "system_end", "student": f"{BASE}@{REVISION}", "tokens_sha256": sha256(d / "tokens.uint32"),
               "index_sha256": sha256(d / "index.json"), "args": {k: str(v) for k, v in vars(a).items()}}
        (d / "manifest.json").write_text(json.dumps(man, indent=2))
        print(f"[cspd-data] packed {dom}: {len(entries)} records, {len(per_q)} questions, {pos} tokens, skipped {skipped}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gen_safety", "gen_fire", "gen_water", "verify", "pack"])
    ap.add_argument("--anchors", default=str(ROOT / "data/03_curated/opd/opd_v4_scaled.jsonl"))
    ap.add_argument("--stage1_adapter")
    ap.add_argument("--fire_adapter")
    ap.add_argument("--water_adapter")
    ap.add_argument("--guard", default="Qwen/Qwen3Guard-Gen-4B")
    ap.add_argument("--work", required=True, help="pod-local folder for sampled replies (text; never uploaded)")
    ap.add_argument("--out", help="packed output root (pack stage)")
    ap.add_argument("--n", type=int, default=2, help="samples per prompt; also the cap of kept replies per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new", type=int, default=2048, help="safety expert; helpful replies to benign prompts are long and only complete replies are kept")
    ap.add_argument("--tr_max_new", type=int, default=256)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--max_len", type=int, default=3072, help="drop packed records longer than this (prompt + reply)")
    ap.add_argument("--chrf_min", type=float, default=35.0)
    ap.add_argument("--chrf_min_ja", type=float, default=20.0)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many prompts per domain")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.stage == "pack":
        return pack(a, work, Path(a.out))
    target = work / (f"{a.stage}.jsonl" if a.stage.startswith("gen_") else "kept_safety.jsonl")
    if target.exists():
        print(f"[cspd-data] {a.stage}: {target.name} exists, skipping", flush=True)
        return
    items = prompts(a)
    if a.stage == "verify":
        return verify(a, items, work)
    dom = "safety" if a.stage == "gen_safety" else "translation"
    sel = [x for x in items if x[1] == dom and (dom == "safety" or x[2] in DIRS[a.stage[4:]])]
    wjl(target, generate(a, a.stage, sel))
    gc.collect()


if __name__ == "__main__":
    main()
