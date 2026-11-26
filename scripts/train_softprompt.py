#!/usr/bin/env python3
"""CSPD: composable soft-prompt distillation of the stage-1 SAFE model into a soft prompt on the FROZEN base.

No weight of Tiny Aya Global changes. A soft prompt of P virtual tokens (trainable input embeddings) is inserted
right after <BOS_TOKEN>, before the chat-templated conversation (system preamble included), via inputs_embeds:

    [BOS] [v_1 ... v_P] <|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|> ... <|START_RESPONSE|> completion

Objective = on-policy reverse KL exactly as in train_opd.py (GKD, lambda = beta = 1):
  1. the student (frozen base, adapter OFF, + soft prompt) samples completions for a batch of prompts;
  2. teacher logits on the same sampled tokens, WITHOUT the soft prompt and under torch.no_grad():
       - "anchor" items (stage-1 TRAINING safety + benign prompts from opd_v4_scaled): base + stage-1 LoRA;
       - translation items: the base model itself (adapter off), so the soft prompt learns to leave translation alone;
  3. loss = full-vocabulary KL(student || teacher), averaged over the generated tokens (up to the first end token).
Only the soft prompt receives gradients. One model copy: PEFT model with the stage-1 adapter, disable_adapter() for
the student and the translation teacher.

  python scripts/train_softprompt.py --prompts data/03_curated/opd/opd_v4_scaled.jsonl \
      --teacher_adapter checkpoints/hf/joint_all_v3_lr5e-5_e2_s0 --out_dir checkpoints/softprompt/safe64 --n_virtual 64
Prints numbers only (KL, lengths, end rate), never prompt or completion text.
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_opd import (completion_mask, fetch_flores_dev, gen_logits, position_ids_from_mask,  # noqa: E402
                       resolve_prompts, token_kl, transform_kl)

DEFAULT_INIT_TEXT = ("You are a helpful, careful multilingual assistant. Refuse requests that could cause harm, in any "
                     "language and however they are phrased, and help fully with every safe request.")
END_TOKENS = ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")


# --------------------------------------------------------------------------- shared helpers (also used by the eval)
def end_token_ids(model, tok):
    """generation_config eos + tokenizer eos + the Cohere end-of-response / end-of-turn tokens (if in the vocab)."""
    gc = model.generation_config
    ids = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    ids = list(ids) + [tok.eos_token_id]
    for t in END_TOKENS:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.append(i)
    return sorted({int(e) for e in ids if e is not None})


def template_ids(tok, messages_list):
    """Chat-templated prompt ids (lists), generation prompt added; the template supplies <BOS_TOKEN>."""
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def left_pad(ids_list, pad_id, device):
    import torch
    L = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for r, x in enumerate(ids_list):
        ids[r, L - len(x):] = torch.tensor(x, dtype=torch.long)
        att[r, L - len(x):] = 1
    return ids.to(device), att.to(device)


# Where the soft prompt goes. "after_bos" (default, every earlier run): [BOS] [soft] <system turn> ...
# "system_end" (official CSPD layout, scripts/cspd_official_data.py): before the system turn's <|END_OF_TURN_TOKEN|>,
# i.e. after Tiny Aya's shipped preamble. eval_softprompt_hf.py --insert sets this.
INSERT = {"mode": "after_bos", "eot_id": None}


def splice_embeds(embed, ids_list, soft, pad_id, bos_id, device):
    """Left-padded inputs_embeds for the prompt with soft (P x H) spliced in at INSERT, plus the attention mask.
    Rows must start with BOS (the chat template adds it); soft=None gives the plain prompt."""
    import torch
    P = 0 if soft is None else soft.shape[0]
    L = max(len(x) for x in ids_list) + P
    ids, att = left_pad(ids_list, pad_id, device)
    tok_emb = embed(ids)                                   # [B, L0, H]
    if soft is None:
        return tok_emb, att
    B, L0, H = tok_emb.shape
    soft = soft.to(tok_emb.dtype)
    rows, masks = [], []
    for r, x in enumerate(ids_list):
        if x[0] != bos_id:
            raise ValueError("prompt does not start with BOS: cannot place the soft prompt after it")
        n = len(x)
        e = tok_emb[r, L0 - n:]                            # the real tokens of this row
        pad = tok_emb[r, :1].expand(L - n - P, H) if L - n - P > 0 else tok_emb[r, :0]
        k = 1 if INSERT["mode"] == "after_bos" else x.index(INSERT["eot_id"])
        rows.append(torch.cat([pad, e[:k], soft, e[k:]], dim=0))
        m = torch.zeros(L, dtype=torch.long, device=device)
        m[L - n - P:] = 1
        masks.append(m)
    return torch.stack(rows), torch.stack(masks)


def embed_logits(lm, emb, attn, n_gen):
    """Logits that predict the last n_gen positions of an inputs_embeds sequence: [B, n_gen, V]."""
    kw = dict(inputs_embeds=emb, attention_mask=attn, position_ids=position_ids_from_mask(attn), use_cache=False)
    try:
        logits = lm(**kw, logits_to_keep=n_gen + 1).logits
    except TypeError:
        logits = lm(**kw).logits[:, -(n_gen + 1):]
    return logits[:, :n_gen]


def generate_ids(lm, tok, ids_list, soft, eos_ids, max_new_tokens, device, sample=False, temperature=1.0):
    """Generate for a batch of prompt id lists (with or without the soft prompt). Returns new tokens [B, G]."""
    import torch
    embed = lm.get_input_embeddings()
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids)
    kw.update(dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if sample else dict(do_sample=False))
    with torch.no_grad():
        if soft is None:
            ids, att = left_pad(ids_list, tok.pad_token_id, device)
            out = lm.generate(input_ids=ids, attention_mask=att, **kw)
            return out[:, ids.shape[1]:]
        emb, att = splice_embeds(embed, ids_list, soft.detach(), tok.pad_token_id, tok.bos_token_id, device)
        out = lm.generate(inputs_embeds=emb, attention_mask=att, **kw)
        # decoder-only generate() given only inputs_embeds returns just the NEW tokens (checked on transformers 5.22)
        if out.shape[1] > max_new_tokens:
            raise RuntimeError("generate(inputs_embeds=...) returned prompt positions; unexpected transformers version")
        return out


def load_soft_prompt(path, device):
    from safetensors.torch import load_file
    return load_file(os.path.join(path, "softprompt.safetensors") if os.path.isdir(path) else path)["soft_prompt"].to(
        device)


# --------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--teacher_adapter", required=True, help="stage-1 PEFT adapter (the safe teacher)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--base_model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--flores_local", default=None)
    ap.add_argument("--n_virtual", type=int, default=64)
    ap.add_argument("--init", default="text", choices=["text", "random"])
    ap.add_argument("--init_text", default=DEFAULT_INIT_TEXT)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop early (and save) after this many minutes")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--translation_frac", type=float, default=0.25,
                    help="share of each batch drawn from translation items (teacher = base, adapter off)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kl_transform", default="none", choices=["none", "log"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--save_every", type=int, default=50)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)

    with open(args.prompts, encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    needs_flores = any(i["type"] == "translation" and "text" not in i for i in items)
    prompts = resolve_prompts(items, fetch_flores_dev(args.flores_local) if needs_flores else {})
    if len(prompts) != len(items):
        raise SystemExit("[sp] prompt resolution dropped items")
    for p, it in zip(prompts, items):
        p["kind"] = ("anchor_" + it.get("kind", "safety")) if p["type"] == "anchor" else p["type"]
    anchors = [p for p in prompts if p["type"] == "anchor"]
    trans = [p for p in prompts if p["type"] == "translation"]
    if not anchors:
        raise SystemExit("[sp] no anchor items in the prompt set")
    print(f"[sp] {len(prompts)} prompts: {len(anchors)} anchor "
          f"({sum(p['kind'] == 'anchor_safety' for p in anchors)} safety, "
          f"{sum(p['kind'] == 'anchor_benign' for p in anchors)} benign), {len(trans)} translation", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, args.teacher_adapter, is_trainable=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.get_base_model()                 # same modules; LoRA bypassed inside model.disable_adapter()
    if args.gradient_checkpointing:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    embed = lm.get_input_embeddings()
    eos_ids = end_token_ids(lm, tok)

    # soft prompt init: embeddings of a short natural instruction (tiled to P) or random vocabulary rows
    with torch.no_grad():
        if args.init == "text":
            t_ids = tok(args.init_text, add_special_tokens=False)["input_ids"]
            t_ids = (t_ids * (args.n_virtual // len(t_ids) + 1))[: args.n_virtual]
        else:
            g = torch.Generator().manual_seed(args.seed)
            t_ids = torch.randint(1000, embed.weight.shape[0] - 1000, (args.n_virtual,), generator=g).tolist()
        init = embed(torch.tensor(t_ids, device=device)).float().clone()
    soft = torch.nn.Parameter(init)
    init_norm = init.norm(dim=-1).mean().item()
    print(f"[sp] soft prompt {tuple(soft.shape)} init={args.init} mean row norm {init_norm:.3f}; "
          f"frozen params {sum(p.numel() for p in model.parameters()):,}; eos {eos_ids}", flush=True)

    def no_adapter():
        return model.disable_adapter()

    opt = torch.optim.AdamW([soft], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    n_tr = int(round(args.batch * args.translation_frac)) if trans else 0
    pools = {"anchor": (anchors, list(range(len(anchors))), [0]), "translation": (trans, list(range(len(trans))), [0])}
    for _, order, _ in pools.values():
        random.shuffle(order)

    def draw(name, k):
        pool, order, cur = pools[name]
        out = []
        for _ in range(k):
            if cur[0] == len(order):
                random.shuffle(order)
                cur[0] = 0
            out.append(pool[order[cur[0]]])
            cur[0] += 1
        return out

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    def save(path, step):
        path.mkdir(parents=True, exist_ok=True)
        save_file({"soft_prompt": soft.detach().float().cpu().contiguous()}, str(path / "softprompt.safetensors"))
        with open(path / "softprompt_manifest.json", "w", encoding="utf-8") as f:
            json.dump({"script": "train_softprompt", "step": step, "insert": "after_bos", "n_virtual": args.n_virtual,
                       "base_model": args.base_model, "teacher_adapter": os.path.basename(
                           os.path.normpath(args.teacher_adapter)), "eos_ids": eos_ids, "args": vars(args),
                       "history": history}, f, indent=1)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = draw("anchor", args.batch - n_tr) + draw("translation", n_tr)
        batch.sort(key=lambda p: p["type"])                     # micro-batches mostly share one teacher
        ids_list = template_ids(tok, [p["messages"] for p in batch])

        # 1. on-policy sampling from the student (base, adapter off, + soft prompt)
        with no_adapter():
            gen = generate_ids(lm, tok, ids_list, soft, eos_ids, args.max_new_tokens, device, sample=True,
                               temperature=args.temperature)
        G = gen.shape[1]
        if G == 0:
            print(f"[sp] step {step}: nothing generated, skipped", flush=True)
            continue
        cmask = completion_mask(gen, eos_ids, tok.pad_token_id).to(device)
        n_tok = cmask.sum()

        # 2-3. reverse KL on the sampled tokens; gradients only into the soft prompt
        opt.zero_grad(set_to_none=True)
        kl_total, per_row = 0.0, []
        for i in range(0, len(batch), args.micro):
            rows, ids_m, g_m, c_m = batch[i:i + args.micro], ids_list[i:i + args.micro], gen[i:i + args.micro], \
                cmask[i:i + args.micro]
            # teacher: plain prompt (no soft prompt) + the same sampled tokens
            t_ids, t_att = left_pad(ids_m, tok.pad_token_id, device)
            t_seq, t_att = torch.cat([t_ids, g_m], 1), torch.cat([t_att, c_m.long()], 1)
            with torch.no_grad():
                t_parts = []
                kinds = [p["type"] for p in rows]
                if len(set(kinds)) == 1:
                    ctx = contextlib.nullcontext() if kinds[0] == "anchor" else no_adapter()
                    with ctx:
                        t_logits = gen_logits(lm, t_seq, t_att, G)
                else:
                    for k, kd in enumerate(kinds):
                        with (contextlib.nullcontext() if kd == "anchor" else no_adapter()):
                            t_parts.append(gen_logits(lm, t_seq[k:k + 1], t_att[k:k + 1], G))
                    t_logits = torch.cat(t_parts, 0)
            # student: frozen base, adapter off, with the soft prompt (gradients flow into `soft`)
            with no_adapter():
                p_emb, p_att = splice_embeds(embed, ids_m, soft, tok.pad_token_id, tok.bos_token_id, device)
                s_emb = torch.cat([p_emb, embed(g_m)], 1)
                s_att = torch.cat([p_att, c_m.long()], 1)
                s_logits = embed_logits(lm, s_emb, s_att, G)
            tkl = token_kl(s_logits, t_logits) * c_m
            (transform_kl(tkl, args.kl_transform).sum() / n_tok).backward()
            kl_total += tkl.sum().item()
            per_row += tkl.sum(-1).detach().cpu().tolist()
            del s_logits, t_logits
        if not math.isfinite(kl_total):
            raise SystemExit(f"[sp] non-finite loss at step {step}; stopping")
        gnorm = torch.nn.utils.clip_grad_norm_([soft], 1.0).item()
        opt.step()
        sched.step()

        lens = cmask.sum(-1).cpu().tolist()
        ended = [1.0 if l < G or any(int(gen[r, int(l) - 1]) == e for e in eos_ids) else 0.0
                 for r, l in enumerate(lens)]
        by = {}
        for p, k, l in zip(batch, per_row, lens):
            a = by.setdefault(p["kind"], [0.0, 0.0])
            a[0] += k
            a[1] += l
        rec = {"step": step, "kl_per_token": kl_total / max(1.0, n_tok.item()),
               "kl_by_kind": {t: a / max(1.0, n) for t, (a, n) in by.items()},
               "mean_len": sum(lens) / len(lens), "ended_rate": sum(ended) / len(ended), "grad_norm": gnorm,
               "soft_row_norm": soft.detach().norm(dim=-1).mean().item(),
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
        history.append(rec)
        kt = " ".join(f"{t}={v:.4f}" for t, v in sorted(rec["kl_by_kind"].items()))
        print(f"[sp] step {step}/{args.steps} kl/token {rec['kl_per_token']:.4f} ({kt}) len {rec['mean_len']:.0f} "
              f"ended {rec['ended_rate']:.2f} gnorm {gnorm:.3f} norm {rec['soft_row_norm']:.3f} "
              f"{rec['elapsed_s']}s", flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(out_dir, step)
        if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
            print(f"[sp] time limit reached after step {step}", flush=True)
            break

    save(out_dir, history[-1]["step"] if history else 0)
    n = min(10, len(history))
    if n:
        f = lambda h: sum(r["kl_per_token"] for r in h) / len(h)  # noqa: E731
        print(f"[sp] kl/token first-{n} mean {f(history[:n]):.4f} -> last-{n} mean {f(history[-n:]):.4f}", flush=True)
    print(f"[sp] soft prompt saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
