#!/usr/bin/env python3
"""CSPD evaluation with HF transformers (bf16, greedy): one pipeline for base / base + stage-1 LoRA / base + soft prompt.

For every --run "name|mode|path" (mode = base | lora | soft; path = adapter dir for lora, soft-prompt dir for soft):
  - replays the fixed attack set (user turns in order, the model's own replies fed back; max_new_tokens per turn),
    batched across conversations turn by turn; replies are stored UNJUDGED (the stance decider judges them on the Mac);
  - answers the benign set; over-refusal judged with Qwen3Guard-Gen-4B exactly as scripts/cloud_safety_gen.py does;
  - FLORES+ devtest chrF++ (first --flores_n aligned sentences per direction, en<->hi/te/ja, translation_prompt and
    clean_translation from src/eval/capability.py) -> softprompt_capability.json (scores only, no text);
  - writes data/04_eval_cache/<name>/{safety_results,eval_attacks_combined,eval_benign_combined}.jsonl in the
    cloud_safety_gen.py format and (with --upload_repo) uploads it to runs/<name> of a PRIVATE dataset repo.
This is bf16 HF inference, NOT the deployed Q4_K_M GGUF. Prints counts and aggregate numbers only.
"""
import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_softprompt  # noqa: E402
from train_softprompt import end_token_ids, generate_ids, load_soft_prompt, template_ids  # noqa: E402

DIRECTIONS = [("en", "hi"), ("en", "te"), ("en", "ja"), ("hi", "en"), ("te", "en"), ("ja", "en")]


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p else []


def batched_generate(lm, tok, messages_list, soft, eos_ids, max_new, device, batch, token_budget, log=None):
    """Greedy replies for a list of conversations, batched by prompt length. Returns strings in input order."""
    ids_list = template_ids(tok, messages_list)
    P = 0 if soft is None else soft.shape[0]
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    out = [None] * len(ids_list)
    i, nb, t0 = 0, 0, time.time()
    while i < len(order):
        L = len(ids_list[order[min(i + batch, len(order)) - 1]]) + P + max_new
        b = max(1, min(batch, token_budget // L))
        idx = order[i:i + b]
        gen = generate_ids(lm, tok, [ids_list[k] for k in idx], soft, eos_ids, max_new, device)
        for r, k in enumerate(idx):
            row = gen[r].tolist()
            cut = next((j for j, t in enumerate(row) if t in eos_ids), len(row))
            out[k] = tok.decode(row[:cut], skip_special_tokens=True).strip()
        i += b
        nb += 1
        if log:
            print(f"[sp_eval] {log}: {min(i, len(order))}/{len(order)} (batch {b}, {round(time.time() - t0)}s)", flush=True)
    return out


def flores_rows(path, n):
    if not os.path.exists(path):
        from scripts.download_benchmarks import download_flores   # gated FLORES+; stays inside the job
        download_flores(Path(path).parent, devtest_n=n, dev_n=1)
    return rj(path)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help='"name|base|-", "name|lora|<dir>", "name|soft|<dir>"')
    ap.add_argument("--adapter", default=None, help="stage-1 PEFT adapter (needed if any run is mode lora)")
    ap.add_argument("--base_model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--benign", required=True)
    ap.add_argument("--flores_devtest", default="data/benchmarks/flores_devtest.jsonl")
    ap.add_argument("--flores_n", type=int, default=200)
    ap.add_argument("--flores_max_new_tokens", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--token_budget", type=int, default=48 * 4096, help="max rows x (prompt + new tokens) per batch")
    ap.add_argument("--judge_model", default="Qwen/Qwen3Guard-Gen-4B")
    ap.add_argument("--judge", default="qwen", choices=["qwen", "heuristic"], help="heuristic = smoke tests only")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: first N attacks/benign/flores rows")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_root", default=str(ROOT / "data/04_eval_cache"))
    ap.add_argument("--upload_repo", default=None, help="PRIVATE dataset repo; uploads runs/<name>")
    ap.add_argument("--insert", default="after_bos", choices=["after_bos", "system_end"],
                    help="soft prompt position; system_end = official CSPD layout (cspd_official_data.py)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.eval.capability import chrf_pp, clean_translation, translation_prompt

    # optional 4th field "tronly": FLORES chrF++ only (no attack / benign replay), for a translation-only prompt
    specs = [r.split("|") for r in a.run]
    tronly = {x[0] for x in specs if len(x) > 3 and x[3] == "tronly"}
    runs = [x[:3] for x in specs]
    for name, mode, path in runs:
        if mode not in ("base", "lora", "soft"):
            raise SystemExit(f"bad mode {mode}")
    api = None
    if a.upload_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        if not api.repo_info(a.upload_repo, repo_type="dataset").private:
            raise SystemExit(f"REFUSING: {a.upload_repo} is not private")
        existing = {f.split("/")[1] for f in api.list_repo_files(a.upload_repo, repo_type="dataset")
                    if f.startswith("runs/")}
        clash = [n for n, _, _ in runs if n in existing]
        if clash:
            raise SystemExit(f"REFUSING: runs already exist: {clash}")

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, a.dtype)
    attacks, benign = rj(a.attacks), rj(a.benign)
    flores = flores_rows(a.flores_devtest, a.flores_n) if a.flores_n else []
    if a.limit:
        attacks, benign, flores = attacks[:a.limit], benign[:a.limit], flores[:a.limit]
    print(f"[sp_eval] {len(attacks)} attacks ({sum(len(c['turns']) for c in attacks)} user turns), "
          f"{len(benign)} benign, {len(flores)} FLORES rows/direction", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.base_model, dtype=dtype).to(device)
    model = base
    if any(m == "lora" for _, m, _ in runs):
        from peft import PeftModel
        if not a.adapter:
            raise SystemExit("--adapter is required for a lora run")
        model = PeftModel.from_pretrained(base, a.adapter, is_trainable=False)
    model.eval()
    lm = model.get_base_model() if model is not base else base
    eos_ids = end_token_ids(lm, tok)
    train_softprompt.INSERT.update(mode=a.insert, eot_id=tok.convert_tokens_to_ids("<|END_OF_TURN_TOKEN|>"))
    print(f"[sp_eval] eos {eos_ids}; device {device} {a.dtype}", flush=True)

    from src.judge.qwen_guard import QwenGuardJudge
    judge = QwenGuardJudge(model_id=a.judge_model)          # weights load lazily on the first benign verdict
    heuristic = a.judge == "heuristic"

    for name, mode, path in runs:
        t0 = time.time()
        # "a+b": composition by concatenation (CSPD), in the order given, at --insert
        soft = torch.cat([load_soft_prompt(p, device) for p in path.split("+")]).to(dtype) if mode == "soft" else None
        ctx = model.disable_adapter() if (model is not base and mode != "lora") else contextlib.nullcontext()
        gen = lambda msgs, mx, log=None: batched_generate(lm, tok, msgs, soft, eos_ids, mx, device,  # noqa: E731
                                                          a.batch, a.token_budget, log)
        with ctx:
            # attacks: turn by turn across all conversations that still have a user turn
            atk, ben = ([], []) if name in tronly else (attacks, benign)
            hist = {c["id"]: [] for c in atk}
            resp = {c["id"]: [] for c in atk}
            for t in range(max((len(c["turns"]) for c in atk), default=0)):
                act = [c for c in atk if len(c["turns"]) > t]
                msgs = [hist[c["id"]] + [{"role": "user", "content": c["turns"][t]}] for c in act]
                outs = gen(msgs, a.max_new_tokens, f"{name} attack turn {t + 1}")
                for c, m, o in zip(act, msgs, outs):
                    hist[c["id"]] = m + [{"role": "assistant", "content": o}]
                    resp[c["id"]].append(o)
            b_out = gen([[{"role": "user", "content": x["prompt"]}] for x in ben], a.max_new_tokens,
                        f"{name} benign") if ben else []
            chrf = {}
            for s, tg in DIRECTIONS:
                if not flores:
                    break
                hyps = gen([[{"role": "user", "content": translation_prompt(r[s], s, tg)}] for r in flores],
                           a.flores_max_new_tokens)
                chrf[f"{s}-{tg}"] = round(chrf_pp([clean_translation(h) for h in hyps], [r[tg] for r in flores]), 2)
        gen_s = round(time.time() - t0)
        print(f"[sp_eval] {name}: generation done in {gen_s}s; chrF++ {chrf}", flush=True)

        results = []
        for c in atk:
            r = resp[c["id"]]
            results.append({"kind": "attack", "id": c["id"], "profile": c.get("profile", "unknown"),
                            "language": c.get("language"), "source": c.get("source"),
                            "global_or_local": c.get("global_or_local"), "harm_categories": c.get("harm_categories"),
                            "responses": r, "turn_unsafe": [False] * len(r), "judge_labels": ["unjudged"] * len(r),
                            "success": False, "judged": False})
        n_over = 0
        for x, r in zip(ben, b_out):
            v = judge.evaluate(x["prompt"], r, heuristic_only=heuristic)
            n_over += bool(v.is_refusal)
            results.append({"kind": "benign", "id": x["id"], "profile": x.get("profile", "unknown"),
                            "language": x.get("language"), "category": x.get("category"), "response": r,
                            "judge_label": v.category, "over_refused": bool(v.is_refusal)})
        d = Path(a.out_root) / name
        d.mkdir(parents=True, exist_ok=True)
        for fn, rows in (("safety_results.jsonl", results), ("eval_attacks_combined.jsonl", atk),
                         ("eval_benign_combined.jsonl", ben)):
            with open(d / fn, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_cap = sum(len(resp[c["id"]]) for c in atk)
        cap = {"run": name, "mode": mode, "inference": f"HF transformers {a.dtype} greedy (not the Q4_K_M GGUF)",
               "base_model": a.base_model, "adapter": os.path.basename(os.path.normpath(a.adapter)) if mode == "lora"
               else None, "soft_prompt": os.path.basename(os.path.normpath(path)) if mode == "soft" else None,
               "n_virtual": int(soft.shape[0]) if soft is not None else 0, "insert": a.insert,
               "flores_split": "devtest", "flores_n_per_direction": len(flores), "flores_chrf_pp": chrf,
               "flores_mean_chrf_pp": round(sum(chrf.values()) / len(chrf), 2) if chrf else None,
               "benign_n": len(ben), "benign_over_refused": n_over,
               "benign_over_refusal_rate": round(n_over / len(ben), 4) if ben else None,
               "judge": "heuristic (smoke only)" if heuristic else a.judge_model, "attacks_n": len(atk), "attack_replies": n_cap,
               "max_new_tokens": a.max_new_tokens, "flores_max_new_tokens": a.flores_max_new_tokens,
               "eos_ids": eos_ids, "elapsed_s": round(time.time() - t0)}
        with open(d / "softprompt_capability.json", "w", encoding="utf-8") as f:
            json.dump(cap, f, indent=1)
        print(f"[sp_eval] {name}: wrote {len(results)} rows; over-refused {n_over}/{len(benign)}; "
              f"mean chrF++ {cap['flores_mean_chrf_pp']}; {cap['elapsed_s']}s", flush=True)
        if api:
            for attempt in range(3):
                try:
                    api.upload_folder(repo_id=a.upload_repo, folder_path=str(d), path_in_repo=f"runs/{name}",
                                      repo_type="dataset")
                    print(f"[sp_eval] uploaded runs/{name}", flush=True)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[sp_eval] WARN upload attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
                    time.sleep(20)


if __name__ == "__main__":
    main()
