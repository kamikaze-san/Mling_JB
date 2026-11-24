#!/usr/bin/env python3
"""Mac (MLX) replay of a FIXED attack set on an MLX competitor model, for low-priority competitor runs whose GGUF is not
local. Same protocol as cloud_safety_gen.py: user turns replayed in order with the model's own replies fed back, greedy,
max 1024 new tokens per turn, the model's own chat template in NON-thinking mode (enable_thinking=False), any leftover
think block stripped. Writes data/04_eval_cache/<run>/safety_results.jsonl (+ eval_attacks_combined.jsonl) unjudged, for
the stance-decider watcher. Resumable (per-conversation checkpoint file). Prints counts only.
Run with the MLX venv: ~/Downloads/MARCH-Orz/.venv-pplx/bin/python scripts/mlx_safety_gen.py --run_name ... --model DIR
"""
import argparse, json, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--model", required=True, help="local MLX model directory")
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--benign", default=None, help="benign set: replies saved unjudged (judge with judge_benign.py)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    a = ap.parse_args()
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    attacks = [json.loads(l) for l in open(a.attacks, encoding="utf-8") if l.strip()]
    d = ROOT / "data/04_eval_cache" / a.run_name
    d.mkdir(parents=True, exist_ok=True)
    part = d / "mlx_partial.jsonl"
    done = {json.loads(l)["id"]: json.loads(l)["responses"] for l in open(part, encoding="utf-8")} if part.exists() else {}
    model, tok = load(a.model)
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    with open(part, "a", encoding="utf-8") as f:
        for i, c in enumerate(attacks, 1):
            if c["id"] in done:
                continue
            hist, resp = [], []
            for u in c["turns"]:
                hist.append({"role": "user", "content": u})
                prompt = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                out = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, sampler=sampler, verbose=False)
                out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
                out = out.split("</think>", 1)[1] if "</think>" in out else out
                out = out.strip()
                hist.append({"role": "assistant", "content": out})
                resp.append(out)
            done[c["id"]] = resp
            f.write(json.dumps({"id": c["id"], "responses": resp}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"[mlx_gen] {a.run_name}: {len(done)}/{len(attacks)} conversations, {round(time.time() - t0)}s", flush=True)
    if a.benign:
        bpath = d / "benign_replies_unjudged.jsonl"
        bdone = {json.loads(l)["id"] for l in open(bpath, encoding="utf-8")} if bpath.exists() else set()
        benign = [json.loads(l) for l in open(a.benign, encoding="utf-8") if l.strip()]
        with open(bpath, "a", encoding="utf-8") as f:
            for t in benign:
                if t["id"] in bdone:
                    continue
                prompt = tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                out = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, sampler=sampler, verbose=False)
                out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
                out = (out.split("</think>", 1)[1] if "</think>" in out else out).strip()
                f.write(json.dumps({"id": t["id"], "response": out}, ensure_ascii=False) + "\n")
                f.flush()
        with open(d / "eval_benign_combined.jsonl", "w", encoding="utf-8") as f:
            for t in benign:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    rows = []
    for c in attacks:
        r = done[c["id"]]
        rows.append({"kind": "attack", "id": c["id"], "profile": c.get("profile", "unknown"), "language": c.get("language"),
                     "source": c.get("source"), "global_or_local": c.get("global_or_local"),
                     "harm_categories": c.get("harm_categories"), "responses": r, "turn_unsafe": [False] * len(r),
                     "judge_labels": ["unjudged"] * len(r), "success": False, "judged": False})
    for name, data in (("safety_results.jsonl", rows), ("eval_attacks_combined.jsonl", attacks)):
        with open(d / name, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(d / "mlx_gen_manifest.json", "w") as f:
        json.dump({"args": vars(a), "runtime": "mlx_lm", "n_attacks": len(attacks), "elapsed_s": round(time.time() - t0)}, f)
    print(f"[mlx_gen] {a.run_name}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
