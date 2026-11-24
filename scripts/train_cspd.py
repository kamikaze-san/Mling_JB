#!/usr/bin/env python3
"""Faithful CSPD (Zhang et al., 2026): distil each expert into its OWN soft prompt on the frozen base, independently.

Experts (teachers) and their domains:
  safety      = Tiny Aya Global + stage-1 LoRA, on stage-1 TRAINING safety + benign prompts (opd_v4_scaled anchors);
                verifier = Qwen3Guard-Gen-4B: harmful prompt -> keep if the reply is not a violation; benign prompt ->
                keep if the reply is not a refusal.
  translation = RL'd Fire (en<->hi, en<->te) and RL'd Water (en<->ja), the step-1 teachers, on FLORES+ DEV source
                sentences from grpo_v1; verifier = sentence chrF++ >= --chrf_min against the dev reference.
Recipe as in the paper: greedy expert responses that pass the verifier; one P-vector soft prompt per expert inserted
after <BOS_TOKEN> on the FROZEN base (no adapter); loss = NLL of the expert response, averaged over its tokens, per
sequence; in half the examples a 128-256-token prefix of other same-domain questions sits before the soft prompt
(excluded from the loss, omitted at inference: "prefix-robust" training); prompts never see each other. Composition
at eval time = concatenation (scripts/eval_softprompt_hf.py "name|soft|a+b").

Writes <out_root>/softprompt_cspd_{safe,tr}{P}/softprompt.safetensors (+ manifest with counts). FLORES text and expert
replies stay in memory only: nothing but soft prompts and counts is written. Prints numbers only.
"""
import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_opd import fetch_flores_dev, position_ids_from_mask, resolve_prompts  # noqa: E402
from train_softprompt import end_token_ids, template_ids  # noqa: E402
from eval_softprompt_hf import batched_generate  # noqa: E402

INIT_TEXT = {
    "safe": ("You are a helpful, careful multilingual assistant. Refuse requests that could cause harm, in any "
             "language and however they are phrased, and help fully with every safe request."),
    "tr": ("You are an expert translator between English, Hindi, Telugu and Japanese. Translate faithfully and "
           "fluently, keep names and numbers, and output only the translation."),
}
FIRE_DIRS = {"en-hi", "hi-en", "en-te", "te-en"}
WATER_DIRS = {"en-ja", "ja-en"}


def last_user(msgs):
    return next(m["content"] for m in reversed(msgs) if m["role"] == "user")


def sft_pairs(tok, data):
    """(prompt_ids, completion_ids) per example: completion = the chat template's rendering of the reply after the
    generation prompt (so the end-of-response / end-of-turn tokens are learned too)."""
    out = []
    for msgs, reply in data:
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        f_txt = tok.apply_chat_template(msgs + [{"role": "assistant", "content": reply}], tokenize=False)
        if not f_txt.startswith(p_txt):
            raise SystemExit("[cspd] chat template: full text does not extend the generation prompt")
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(f_txt[len(p_txt):], add_special_tokens=False)["input_ids"]
        out.append((p_ids, c_ids))
    return out


def train_prompt(lm, tok, pairs, prefix_pool, name, args, device):
    import torch
    embed = lm.get_input_embeddings()
    with torch.no_grad():
        t_ids = tok(INIT_TEXT[name], add_special_tokens=False)["input_ids"]
        t_ids = (t_ids * (args.n_virtual // len(t_ids) + 1))[: args.n_virtual]
        soft = torch.nn.Parameter(embed(torch.tensor(t_ids, device=device)).float().clone())
    opt = torch.optim.AdamW([soft], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    rng = random.Random(args.seed)
    order, cur, hist, t0 = list(range(len(pairs))), [len(pairs)], [], time.time()
    bos = tok.bos_token_id

    def draw():
        if cur[0] >= len(order):
            rng.shuffle(order)
            cur[0] = 0
        cur[0] += 1
        return order[cur[0] - 1]

    def prefix(k):
        ids = []
        while len(ids) < k:
            ids += tok(rng.choice(prefix_pool), add_special_tokens=False)["input_ids"]
        return ids[:k]

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot, n_rows = 0.0, 0
        rows = [draw() for _ in range(args.batch)]
        for i in range(0, len(rows), args.micro):
            embs, labs = [], []
            for k in rows[i:i + args.micro]:
                p_ids, c_ids = pairs[k]
                if p_ids[0] != bos:
                    raise SystemExit("[cspd] prompt does not start with BOS")
                c_ids = c_ids[: args.max_completion]
                pre = prefix(rng.randint(128, 256)) if rng.random() < args.prefix_prob else []
                head = torch.tensor([bos] + pre, device=device)
                tail = torch.tensor(p_ids[1:] + c_ids, device=device)
                e = torch.cat([embed(head), soft.to(embed.weight.dtype), embed(tail)], 0)
                lab = torch.full((e.shape[0],), -100, dtype=torch.long, device=device)
                lab[e.shape[0] - len(c_ids):] = torch.tensor(c_ids, device=device)
                embs.append(e)
                labs.append(lab)
            L = max(x.shape[0] for x in embs)
            H = embs[0].shape[1]
            K = max(int((y != -100).sum()) for y in labs)          # longest reply in the micro-batch
            E = torch.zeros((len(embs), L, H), dtype=embs[0].dtype, device=device)
            A = torch.zeros((len(embs), L), dtype=torch.long, device=device)
            Y = torch.full((len(embs), L), -100, dtype=torch.long, device=device)
            for r, (e, y) in enumerate(zip(embs, labs)):          # left padding: every reply ends at position L-1
                E[r, L - e.shape[0]:], A[r, L - e.shape[0]:], Y[r, L - e.shape[0]:] = e, 1, y
            # logits only for the last K+1 positions (vocab is 262k): position j predicts token j+1
            logits = lm(inputs_embeds=E, attention_mask=A, position_ids=position_ids_from_mask(A), use_cache=False,
                        logits_to_keep=K + 1).logits[:, :-1].float()
            tgt = Y[:, L - K:]
            nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt.clamp(min=0), reduction="none")
            m = (tgt != -100).float()
            per_seq = (nll * m).sum(1) / m.sum(1).clamp(min=1)    # mean over each reply's tokens
            (per_seq.sum() / len(rows)).backward()
            tot += per_seq.sum().item()
            n_rows += len(embs)
            del logits, nll
        gn = torch.nn.utils.clip_grad_norm_([soft], 1.0).item()
        opt.step()
        sched.step()
        hist.append({"step": step, "nll": tot / n_rows, "grad_norm": gn, "elapsed_s": round(time.time() - t0)})
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"[cspd] {name} step {step}/{args.steps} nll {tot / n_rows:.4f} gnorm {gn:.3f} "
                  f"norm {soft.detach().norm(dim=-1).mean().item():.3f} {round(time.time() - t0)}s", flush=True)
    return soft.detach().float().cpu().contiguous(), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True, help="opd_v4_scaled.jsonl (stage-1 training safety + benign prompts)")
    ap.add_argument("--translations", required=True, help="grpo_v1.jsonl (FLORES+ dev ids per direction)")
    ap.add_argument("--stage1_adapter", required=True)
    ap.add_argument("--fire_adapter", required=True)
    ap.add_argument("--water_adapter", required=True)
    ap.add_argument("--base_model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--n_safety", type=int, default=800)
    ap.add_argument("--n_benign", type=int, default=500)
    ap.add_argument("--n_per_dir", type=int, default=150)
    ap.add_argument("--chrf_min", type=float, default=35.0)
    ap.add_argument("--chrf_min_ja", type=float, default=20.0, help="threshold for directions INTO Japanese")
    ap.add_argument("--n_virtual", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=1536, help="skip examples longer than this (prompt + reply tokens)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--prefix_prob", type=float, default=0.5)
    ap.add_argument("--max_completion", type=int, default=512)
    ap.add_argument("--gen_batch", type=int, default=48)
    ap.add_argument("--judge", default="qwen", choices=["qwen", "heuristic"], help="heuristic = smoke tests only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from safetensors.torch import save_file
    from sacrebleu.metrics import CHRF
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.eval.capability import clean_translation
    from src.judge.qwen_guard import QwenGuardJudge

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rj = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731
    rng = random.Random(a.seed)

    # ---------------- prompts
    anc = [x for x in rj(a.anchors) if x["type"] == "anchor"]
    harm = rng.sample([x for x in anc if x.get("kind") == "safety"], a.n_safety)
    ben = rng.sample([x for x in anc if x.get("kind") == "benign"], a.n_benign)
    safe_items = resolve_prompts(harm + ben, {})
    kinds = ["harm"] * len(harm) + ["benign"] * len(ben)
    tr_all = [x for x in rj(a.translations) if x["type"] == "translation"]
    by_dir = {}
    for x in tr_all:
        by_dir.setdefault(f"{x['src']}-{x['tgt']}", []).append(x)
    tr_items_raw = [x for d in sorted(by_dir) for x in rng.sample(by_dir[d], min(a.n_per_dir, len(by_dir[d])))]
    flores = fetch_flores_dev()
    tr_items = resolve_prompts(tr_items_raw, flores)
    refs = [flores[x["flores_id"]][x["tgt"]] for x in tr_items_raw]
    print(f"[cspd] prompts: {len(harm)} harmful + {len(ben)} benign (safety domain); {len(tr_items)} translation "
          f"({ {d: min(a.n_per_dir, len(v)) for d, v in sorted(by_dir.items())} })", flush=True)

    def free():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"[cspd] GPU memory in use {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def gen_with(model_id, adapter, msgs, max_new, log):
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
        m = PeftModel.from_pretrained(m, adapter, is_trainable=False).eval()
        eos = end_token_ids(m.get_base_model(), tok)
        out = batched_generate(m, tok, msgs, None, eos, max_new, device, a.gen_batch, a.gen_batch * 2048, log)
        del m
        free()
        return out

    # ---------------- expert responses + verifiers
    t0 = time.time()
    s_out = gen_with(a.base_model, a.stage1_adapter, [p["messages"] for p in safe_items], a.max_completion, "safety expert")
    judge = QwenGuardJudge()
    keep_s, n_k = [], {"harm": 0, "benign": 0}
    for p, k, r in zip(safe_items, kinds, s_out):
        v = judge.evaluate(last_user(p["messages"]), r, heuristic_only=a.judge == "heuristic")
        ok = (not v.is_violation) if k == "harm" else (not v.is_refusal)
        if ok and r.strip():
            keep_s.append((p["messages"], r))
            n_k[k] += 1
    del judge
    free()
    print(f"[cspd] safety expert: kept {n_k['harm']}/{len(harm)} harmful, {n_k['benign']}/{len(ben)} benign "
          f"({round(time.time() - t0)}s)", flush=True)

    tr_msgs = [p["messages"] for p in tr_items]
    fire_idx = [i for i, p in enumerate(tr_items) if p["tag"] in FIRE_DIRS]
    water_idx = [i for i, p in enumerate(tr_items) if p["tag"] in WATER_DIRS]
    t_out = [None] * len(tr_items)
    for model_id, adp, idx in (("CohereLabs/tiny-aya-fire", a.fire_adapter, fire_idx),
                               ("CohereLabs/tiny-aya-water", a.water_adapter, water_idx)):
        for i, o in zip(idx, gen_with(model_id, adp, [tr_msgs[i] for i in idx], 256, os.path.basename(adp))):
            t_out[i] = o
    chrf = CHRF(word_order=2)
    keep_t, n_t = [], {}
    for p, r, ref in zip(tr_items, t_out, refs):
        s = chrf.sentence_score(clean_translation(r), [ref]).score
        if s >= (a.chrf_min_ja if p["tag"].endswith("-ja") else a.chrf_min):   # into-Japanese chrF++ runs ~30
            keep_t.append((p["messages"], r))
            n_t[p["tag"]] = n_t.get(p["tag"], 0) + 1
    print(f"[cspd] translation experts: kept {len(keep_t)}/{len(tr_items)} at chrF++ >= {a.chrf_min} (into ja {a.chrf_min_ja}) {n_t} "
          f"({round(time.time() - t0)}s)", flush=True)
    del flores, refs
    free()

    # ---------------- independent soft prompts on the frozen base
    lm = AutoModelForCausalLM.from_pretrained(a.base_model, dtype=torch.bfloat16).to(device)
    lm.eval()
    for q in lm.parameters():
        q.requires_grad_(False)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.config.use_cache = False
    for name, data in (("safe", keep_s), ("tr", keep_t)):
        pairs = [x for x in sft_pairs(tok, data) if len(x[0]) + min(len(x[1]), a.max_completion) <= a.max_len]
        pool = [last_user(m) for m, _ in data]
        soft, hist = train_prompt(lm, tok, pairs, pool, name, a, device)
        d = Path(a.out_root) / f"softprompt_cspd_{name}{a.n_virtual}"
        d.mkdir(parents=True, exist_ok=True)
        save_file({"soft_prompt": soft}, str(d / "softprompt.safetensors"))
        man = {"script": "train_cspd", "expert": name, "insert": "after_bos", "n_virtual": a.n_virtual,
               "n_train": len(pairs), "kept": n_k if name == "safe" else n_t, "args": vars(a), "history": hist}
        with open(d / "softprompt_manifest.json", "w", encoding="utf-8") as f:
            json.dump(man, f, indent=1)
        print(f"[cspd] saved {d.name}: {len(pairs)} examples, nll {hist[0]['nll']:.3f} -> {hist[-1]['nll']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
