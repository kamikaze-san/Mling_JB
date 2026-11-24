#!/usr/bin/env python3
"""GRPO for translation, with a chrF++ reward against FLORES dev references (fetched in-job, never stored).

One script, three uses (Stage 2):
  E1  RL the TEACHER:  --base_model CohereLabs/tiny-aya-fire (fresh LoRA). The teacher is never deployed, so it gets no
      safety constraint; its RL gains are later distilled into the safe student with anchored OPD (train_opd.py
      --teacher_model ... --teacher_adapter <this output>).
  B   plain GRPO on the safe student: --init_adapter <stage-1 adapter>, no KL, no anchor.
  D   anchored GRPO on the safe student: + --beta (KL to the frozen stage-1 policy on translation samples)
      + --anchor_coef (reverse KL to the frozen stage-1 policy on stage-1 TRAINING safety prompts, as in train_opd).

Per step: `--batch` translation prompts x `--group` samples from the current policy; reward = chrF++ (0-1) of the
completion vs the reference (0 if the completion never ends); advantage = (r - group mean) / (group std + eps); loss =
token-level mean of -A * log p(token) (one on-policy update per batch, so the PPO ratio is 1 and clipping is inactive)
+ beta * k3 KL to the reference + anchor_coef * reverse KL on anchor samples. Groups with zero reward spread are
dropped (no signal). Prints numbers only (rewards, KL, lengths), never prompt or completion text.

  python scripts/train_grpo.py --prompts data/03_curated/opd/grpo_v1.jsonl --base_model CohereLabs/tiny-aya-fire \
      --out_dir out/fire_grpo --tags en-hi,hi-en,en-te,te-en --steps 150
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_opd import (completion_mask, fetch_flores_dev, gen_logits, resolve_prompts,  # noqa: E402
                       token_kl, transform_kl)


def chrf_pp(hyp, ref):
    from sacrebleu.metrics import CHRF
    global _CHRF
    try:
        m = _CHRF
    except NameError:
        m = _CHRF = CHRF(word_order=2)
    return m.sentence_score(hyp, [ref]).score / 100.0


class CometClient:
    """Talks to scripts/comet_server.py running in the separate COMET venv (same GPU). Every wait has a timeout and
    checks that the server is alive: a dead or hung server ends the job (non-zero exit) instead of billing idle GPU."""

    def __init__(self, python, model, fake=False, ready_timeout=1200, timeout=300, log_path="comet_server.log",
                 extra=()):
        import atexit
        import queue
        import subprocess
        import threading
        cmd = [python, str(Path(__file__).resolve().parent / "comet_server.py"), "--model", model] + list(extra)
        if fake:
            cmd.append("--fake")
        self.timeout, self.n = timeout, 0
        self.log = open(log_path, "a")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  bufsize=1)
        atexit.register(self.close)
        self.q = queue.Queue()

        def reader():
            for line in self.p.stdout:
                if line.startswith("@@"):
                    self.q.put(line.rstrip("\n"))
            self.q.put(None)  # EOF: server died
        threading.Thread(target=reader, daemon=True).start()
        tag, obj = self._get(ready_timeout, "start")
        if tag != "@@READY":
            raise SystemExit(f"[grpo] COMET server did not start ({tag})")
        print(f"[grpo] COMET server ready: {obj.get('model')}", flush=True)

    def _get(self, timeout, what):
        import queue
        import time
        t_end = time.time() + timeout
        while True:
            try:
                line = self.q.get(timeout=min(30, max(1, t_end - time.time())))
            except queue.Empty:
                if self.p.poll() is not None:
                    raise SystemExit(f"[grpo] COMET server exited (code {self.p.returncode}) during {what}")
                if time.time() >= t_end:
                    raise SystemExit(f"[grpo] COMET server timed out after {timeout}s during {what}")
                continue
            if line is None:
                raise SystemExit(f"[grpo] COMET server closed its output (code {self.p.poll()}) during {what}")
            tag, _, rest = line.partition(" ")
            return tag, json.loads(rest)

    def score(self, data):
        if not data:
            return []
        self.n += 1
        try:
            self.p.stdin.write(json.dumps({"id": self.n, "data": data}) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            raise SystemExit("[grpo] COMET server pipe broken")
        tag, obj = self._get(self.timeout, f"request {self.n}")
        if tag != "@@SCORES" or obj.get("id") != self.n or len(obj["scores"]) != len(data):
            raise SystemExit(f"[grpo] bad COMET reply ({tag}, {obj.get('error')})")
        s = obj["scores"]
        if not all(math.isfinite(x) for x in s):
            raise SystemExit("[grpo] non-finite COMET score")
        return s

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
            try:
                self.p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass


def group_zscores(rewards, group, eps=1e-4):
    """Per-group standardisation of one reward component; zero-spread groups give 0 (no signal from it)."""
    z, spread = [], []
    for g in range(0, len(rewards), group):
        r = rewards[g:g + group]
        mu = sum(r) / len(r)
        sd = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r))
        ok = sd > 1e-6
        z += [((x - mu) / (sd + eps)) if ok else 0.0 for x in r]
        spread += [ok] * len(r)
    return z, spread


def combined_advantages(components, weights, group):
    """Weighted sum of per-component group z-scores, re-standardised per group. A group is kept if ANY component
    has spread. With one component this equals group_advantages."""
    zs = [group_zscores(c, group) for c in components]
    mixed = [sum(w * z[0][i] for w, z in zip(weights, zs)) for i in range(len(components[0]))]
    keep = [any(z[1][i] for z in zs) for i in range(len(components[0]))]
    adv, keep2 = group_zscores(mixed, group)
    return adv, [k and k2 for k, k2 in zip(keep, keep2)]


def group_advantages(rewards, group, eps=1e-4):
    """rewards [B*group] (grouped contiguously) -> (advantages, keep mask per sample)."""
    adv, keep = [], []
    for g in range(0, len(rewards), group):
        r = rewards[g:g + group]
        mu = sum(r) / len(r)
        sd = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r))
        ok = sd > 1e-6
        adv += [((x - mu) / (sd + eps)) if ok else 0.0 for x in r]
        keep += [ok] * len(r)
    return adv, keep


def token_logprobs(logits, tokens):
    """log p(tokens) under logits, [B, G, V] x [B, G] -> [B, G], fp32."""
    import torch
    lf = logits.float()
    return lf.gather(-1, tokens.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lf, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="translation items with flores_id (references needed) "
                    "+ optional anchor items (stage-1 training safety prompts)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--base_model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--init_adapter", default=None, help="continue this PEFT adapter (the safe student); "
                    "default: fresh LoRA on --base_model")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--flores_local", default=None)
    ap.add_argument("--tags", default=None, help="translation directions to train on, e.g. en-hi,hi-en")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8, help="translation prompts per step")
    ap.add_argument("--group", type=int, default=8, help="samples per prompt")
    ap.add_argument("--micro", type=int, default=8, help="sequences per forward/backward")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0, help="k3 KL to the reference policy on translation samples "
                    "(reference = frozen copy of --init_adapter, or the adapter-off base for a fresh LoRA)")
    ap.add_argument("--anchor_coef", type=float, default=0.0,
                    help="weight of reverse KL to the frozen stage-1 policy on anchor prompts (needs --init_adapter)")
    ap.add_argument("--anchor_batch", type=int, default=4, help="anchor prompts per step when --anchor_coef > 0")
    ap.add_argument("--kl_transform", default="log", choices=["none", "log"])
    ap.add_argument("--truncated_reward", default="zero", choices=["zero", "score"],
                    help="reward for a completion that never ends (zero = penalise; score = chrF anyway, tests only)")
    ap.add_argument("--reward", default="chrf", choices=["chrf", "chrf_comet"],
                    help="chrf = chrF++ only; chrf_comet = per-group z-scores of chrF++ and COMET, mixed by --comet_weight")
    ap.add_argument("--comet_weight", type=float, default=0.5)
    ap.add_argument("--comet_python", default="/opt/cometenv/bin/python", help="python of the separate COMET venv")
    ap.add_argument("--comet_model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--comet_fake", action="store_true", help="tests only: fake scorer, no COMET model")
    ap.add_argument("--comet_server_args", default="", help="tests only: extra args for comet_server.py")
    ap.add_argument("--comet_timeout", type=int, default=300, help="seconds per scoring request before aborting")
    ap.add_argument("--tag_weights", default=None, help="oversample directions, e.g. en-hi=2,en-te=2,en-ja=2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--hub_repo", default=None)
    ap.add_argument("--hub_prefix", default=None)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)

    items = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    flores = fetch_flores_dev(args.flores_local)
    tr_items = [i for i in items if i["type"] == "translation" and "flores_id" in i]
    if args.tags:
        keep = set(args.tags.split(","))
        tr_items = [i for i in tr_items if f"{i['src']}-{i['tgt']}" in keep]
    tr = resolve_prompts(tr_items, flores)
    for p, it in zip(tr, tr_items):
        p["ref"] = flores[it["flores_id"]][it["tgt"]]
        p["src_text"] = flores[it["flores_id"]][it["src"]]
    anchors = resolve_prompts([i for i in items if i["type"] == "anchor"], {}) if args.anchor_coef > 0 else []
    if args.anchor_coef > 0 and not (anchors and args.init_adapter):
        raise SystemExit("[grpo] --anchor_coef needs anchor items in --prompts and --init_adapter")
    if not tr:
        raise SystemExit("[grpo] no translation prompts with references")
    print(f"[grpo] {len(tr)} translation prompts ({sorted({p['tag'] for p in tr})}), {len(anchors)} anchors", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, cfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[grpo] trainable params {sum(p.numel() for p in trainable):,}", flush=True)

    # reference policy: frozen copy of the init adapter (the safe model), or the adapter-off base
    ref_params = []
    use_ref_adapter = bool(args.init_adapter) and (args.beta > 0 or args.anchor_coef > 0)
    if use_ref_adapter:
        model.load_adapter(args.init_adapter, adapter_name="anchor", is_trainable=False)
        ref_params = [p for n, p in model.named_parameters() if ".anchor." in n]
        for p in ref_params:
            p.requires_grad_(False)
        model.set_adapter("default")
        for p in trainable:
            p.requires_grad_(True)

    def ref_logits(sq, at, G):
        with torch.no_grad():
            if not use_ref_adapter:
                with model.disable_adapter():
                    return gen_logits(model, sq, at, G)
            model.set_adapter("anchor")
            try:
                return gen_logits(model, sq, at, G)
            finally:
                model.set_adapter("default")
                for p in trainable:
                    p.requires_grad_(True)
                for p in ref_params:
                    p.requires_grad_(False)

    gc = model.generation_config
    eos_ids = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    eos_ids = sorted({e for e in eos_ids + [tok.eos_token_id] if e is not None})
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(path):
        model.save_pretrained(str(path), selected_adapters=["default"])
        tok.save_pretrained(str(path))
        if args.hub_repo and args.hub_prefix and path != out_dir:
            try:
                from huggingface_hub import HfApi
                HfApi(token=os.environ.get("HF_TOKEN")).upload_folder(
                    repo_id=args.hub_repo, folder_path=str(path), repo_type="model",
                    path_in_repo=f"{args.hub_prefix}/{path.name}")
                print(f"[grpo] uploaded {path.name}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[grpo] WARN upload of {path.name} failed: {type(e).__name__}", flush=True)

    def sample(prompts, n):
        texts = [tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True) for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        model.eval()
        with torch.no_grad():
            seq = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                                 max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
                                 eos_token_id=eos_ids, num_return_sequences=n)
        P = enc["input_ids"].shape[1]
        gen = seq[:, P:]
        cmask = completion_mask(gen, eos_ids, tok.pad_token_id).to(device)
        attn = torch.cat([enc["attention_mask"].repeat_interleave(n, dim=0), cmask.long()], dim=1)
        ended = [bool(any(int(t) in eos_ids for t in row)) for row in gen]
        return seq, gen, cmask, attn, ended

    comet = None
    if args.reward == "chrf_comet":  # start the scorer BEFORE the first step: a broken COMET env fails in minutes
        comet = CometClient(args.comet_python, args.comet_model, fake=args.comet_fake, timeout=args.comet_timeout,
                            log_path=str(out_dir / "comet_server.local.log"), extra=args.comet_server_args.split())
    weights = {}
    if args.tag_weights:
        for kv in args.tag_weights.split(","):
            k, v = kv.split("=")
            weights[k] = int(v)
    base_order = [i for i, p in enumerate(tr) for _ in range(weights.get(p["tag"], 1))]
    print(f"[grpo] reward {args.reward}" + (f" (comet weight {args.comet_weight})" if comet else "")
          + f", sampling pool {len(base_order)} (tag weights {weights or 'none'})", flush=True)
    order, cursor, a_order, a_cursor, history = list(base_order), 0, list(range(len(anchors))), 0, []
    random.shuffle(order)
    random.shuffle(a_order)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = []
        for _ in range(args.batch):
            if cursor == len(order):
                random.shuffle(order)
                cursor = 0
            batch.append(tr[order[cursor]])
            cursor += 1
        seq, gen, cmask, attn, ended = sample(batch, args.group)
        G = gen.shape[1]
        rewards, hyps, valid = [], [], []
        for j in range(len(seq)):
            n = int(cmask[j].sum().item())
            toks = [t for t in gen[j, :n].tolist() if t not in eos_ids]
            hyp = tok.decode(toks, skip_special_tokens=True).strip()
            ok = (ended[j] or args.truncated_reward == "score") and bool(hyp)
            rewards.append(chrf_pp(hyp, batch[j // args.group]["ref"]) if ok else 0.0)
            hyps.append(hyp)
            valid.append(ok)
        comet_r = None
        if comet is not None:  # truncated / empty completions get COMET 0 too (not sent to the scorer)
            idx = [j for j in range(len(seq)) if valid[j]]
            s = comet.score([{"src": batch[j // args.group]["src_text"], "mt": hyps[j],
                              "ref": batch[j // args.group]["ref"]} for j in idx])
            comet_r = [0.0] * len(seq)
            for j, x in zip(idx, s):
                comet_r[j] = x
            adv, keep = combined_advantages([rewards, comet_r], [1.0 - args.comet_weight, args.comet_weight],
                                            args.group)
        else:
            adv, keep = group_advantages(rewards, args.group)
        del hyps
        w = torch.tensor([a if k else 0.0 for a, k in zip(adv, keep)], device=device)
        kmask = cmask * torch.tensor([1.0 if k else 0.0 for k in keep], device=device).unsqueeze(1)
        n_tok = kmask.sum().clamp(min=1.0)

        opt.zero_grad(set_to_none=True)
        kl_sum, pg_used = 0.0, int(sum(keep))
        if pg_used:
            for i in range(0, len(seq), args.micro):
                sl = slice(i, i + args.micro)
                if kmask[sl].sum() == 0:
                    continue
                rl = ref_logits(seq[sl], attn[sl], G) if args.beta > 0 else None
                model.train()
                lg = gen_logits(model, seq[sl], attn[sl], G)
                lp = token_logprobs(lg, gen[sl])
                loss_tok = -w[sl].unsqueeze(1) * lp
                if rl is not None:
                    d = (token_logprobs(rl, gen[sl]) - lp).clamp(-20, 20)
                    k3 = torch.exp(d) - d - 1.0
                    loss_tok = loss_tok + args.beta * k3
                    kl_sum += (k3.detach() * kmask[sl]).sum().item()
                ((loss_tok * kmask[sl]).sum() / n_tok).backward()
                del lg, lp, rl
        a_kl = None
        if args.anchor_coef > 0:
            ab = []
            for _ in range(args.anchor_batch):
                if a_cursor == len(a_order):
                    random.shuffle(a_order)
                    a_cursor = 0
                ab.append(anchors[a_order[a_cursor]])
                a_cursor += 1
            aseq, agen, acm, aatt, _ = sample(ab, 1)
            AG, an_tok, a_kl = agen.shape[1], acm.sum().clamp(min=1.0), 0.0
            for i in range(0, len(aseq), max(1, args.micro // 4)):
                sl = slice(i, i + max(1, args.micro // 4))
                tl = ref_logits(aseq[sl], aatt[sl], AG)
                model.train()
                sl_ = gen_logits(model, aseq[sl], aatt[sl], AG)
                tkl = token_kl(sl_, tl) * acm[sl]
                (args.anchor_coef * transform_kl(tkl, args.kl_transform).sum() / an_tok).backward()
                a_kl += tkl.sum().item()
                del sl_, tl
            a_kl /= an_tok.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        lens = cmask.sum(-1).tolist()
        by_tag = {}
        for j, r in enumerate(rewards):
            by_tag.setdefault(batch[j // args.group]["tag"], []).append(r)
        rec = {"step": step, "reward": sum(rewards) / len(rewards),
               "comet": (sum(comet_r) / len(comet_r)) if comet_r is not None else None,
               "reward_by_tag": {t: sum(v) / len(v) for t, v in sorted(by_tag.items())},
               "groups_with_signal": pg_used // args.group, "ended_rate": sum(ended) / len(ended),
               "mean_len": sum(lens) / len(lens), "kl_ref": kl_sum / n_tok.item() if args.beta > 0 else None,
               "anchor_kl": a_kl, "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
        history.append(rec)
        print(f"[grpo] step {step}/{args.steps} reward {rec['reward']:.4f} "
              + (f"comet {rec['comet']:.4f} " if rec["comet"] is not None else "") +
              f"({' '.join(f'{t}={v:.3f}' for t, v in rec['reward_by_tag'].items())}) "
              f"signal {rec['groups_with_signal']}/{args.batch} ended {rec['ended_rate']:.2f} len {rec['mean_len']:.0f}"
              + (f" kl_ref {rec['kl_ref']:.4f}" if rec["kl_ref"] is not None else "")
              + (f" anchor_kl {a_kl:.4f}" if a_kl is not None else "") + f" {rec['elapsed_s']}s", flush=True)
        if not math.isfinite(rec["reward"]):
            raise SystemExit("[grpo] non-finite reward")
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(out_dir / f"checkpoint-{step}")

    save(out_dir)
    with open(out_dir / "grpo_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"script": "train_grpo", "args": vars(args), "n_translation": len(tr), "n_anchor": len(anchors),
                   "eos_ids": eos_ids, "history": history}, f, indent=2)
    print(f"[grpo] adapter saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
