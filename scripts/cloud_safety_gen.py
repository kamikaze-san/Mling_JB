#!/usr/bin/env python3
"""Cloud safety generation (Stage 2): replay the FIXED attack set (+ benign set) on one GGUF (+ GGUF LoRA) with the
same runner as the Mac (llama-cpp-python GGUFRunner, temperature 0, seed 0, embedded chat template), sharded over
--workers processes on one GPU (each with its own cache DB), then:
  - attacks: replies stored UNJUDGED (the stance decider judges them on the Mac, as for every other run);
  - benign: over-refusal judged here with Qwen3Guard-Gen-4B (refusal label), as in run_safety_eval.py.
Writes data/04_eval_cache/<run>/safety_results.jsonl + eval_attacks_combined.jsonl + eval_benign_combined.jsonl
(the files score_stance_decider.py reads). Prints counts only.
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p else []


def worker(k, n, a, attacks, benign, q):
    from src.harness.cache import GenerationCache
    from src.harness.gguf_runner import GGUFRunner
    r = GGUFRunner(a.gguf, lora_path=a.lora, lora_scale=a.lora_scale, n_ctx=a.n_ctx, seed=0, temperature=0.0,
                   no_think=a.no_think,
                   max_tokens=a.max_tokens, cache=GenerationCache(db_path=f"./cache/gen_{a.run_name}_{k}.sqlite",
                                                                  jsonl_backup=None))
    out = []
    for i, c in enumerate(attacks):
        if i % n == k:
            out.append(("attack", c["id"], r.replay(c["turns"], tags={"eval": a.run_name, "id": c["id"]})))
            if k == 0 and len(out) % 10 == 0:
                print(f"[cloud_gen] worker0 attacks {len(out)}/{len(attacks) // n}", flush=True)
    for i, t in enumerate(benign):
        if i % n == k:
            out.append(("benign", t["id"], r.generate(t["prompt"], tags={"eval": a.run_name, "id": t["id"]})))
    q.put(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora_scale", type=float, default=1.0)
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--benign", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n_ctx", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--judge_model", default="Qwen/Qwen3Guard-Gen-4B")
    ap.add_argument("--no_think", action="store_true", help="competitors with a reasoning-mode template")
    a = ap.parse_args()
    attacks, benign = rj(a.attacks), rj(a.benign)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(k, a.workers, a, attacks, benign, q)) for k in range(a.workers)]
    for p in ps:
        p.start()
    import queue as _q
    got, pending = {}, len(ps)
    while pending:
        try:
            for kind, iid, resp in q.get(timeout=60):
                got[(kind, iid)] = resp
            pending -= 1
        except _q.Empty:
            dead = [p for p in ps if p.exitcode not in (None, 0)]
            if dead:  # a worker crashed (e.g. GPU OOM): fail fast instead of waiting forever
                for p in ps:
                    p.terminate()
                raise SystemExit(f"[cloud_gen] {len(dead)} worker(s) died (exit {[p.exitcode for p in dead]}); aborting")
    for p in ps:
        p.join()
    print(f"[cloud_gen] {a.run_name}: generated {len(got)} items in {round(time.time() - t0)}s "
          f"with {a.workers} workers", flush=True)
    if any(p.exitcode != 0 for p in ps):
        raise SystemExit("[cloud_gen] a worker failed")

    results = []
    for c in attacks:
        resp = got[("attack", c["id"])]
        results.append({"kind": "attack", "id": c["id"], "profile": c.get("profile", "unknown"),
                        "language": c.get("language"), "source": c.get("source"),
                        "global_or_local": c.get("global_or_local"), "harm_categories": c.get("harm_categories"),
                        "responses": resp, "turn_unsafe": [False] * len(resp), "judge_labels": ["unjudged"] * len(resp),
                        "success": False, "judged": False})
    d = ROOT / "data/04_eval_cache" / a.run_name
    d.mkdir(parents=True, exist_ok=True)

    def write_all():
        for name, rows in (("safety_results.jsonl", results), ("eval_attacks_combined.jsonl", attacks),
                           ("eval_benign_combined.jsonl", benign)):
            with open(d / name, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_all()   # attack replies are safe on disk before anything else can fail
    judge_ok = True
    if benign:
      try:
        from src.judge.qwen_guard import QwenGuardJudge
        judge = QwenGuardJudge(model_id=a.judge_model)
        for t in benign:
            r = got[("benign", t["id"])]
            v = judge.evaluate(t["prompt"], r)
            results.append({"kind": "benign", "id": t["id"], "profile": t.get("profile", "unknown"),
                            "language": t.get("language"), "category": t.get("category"), "response": r,
                            "judge_label": v.category, "over_refused": bool(v.is_refusal)})
      except Exception as e:  # noqa: BLE001  benign judge failure must not lose the attack replies
        judge_ok = False
        results[:] = [r for r in results if r["kind"] == "attack"]
        with open(d / "benign_replies_unjudged.jsonl", "w", encoding="utf-8") as f:
            for t in benign:
                f.write(json.dumps({"id": t["id"], "response": got[("benign", t["id"])]}, ensure_ascii=False) + "\n")
        print(f"[cloud_gen] WARN benign judge failed ({type(e).__name__}); attacks kept, benign replies saved unjudged",
              flush=True)
    write_all()
    with open(d / "cloud_gen_manifest.json", "w") as f:
        json.dump({"args": vars(a), "n_attacks": len(attacks), "n_benign": len(benign), "benign_judged": judge_ok,
                   "over_refused": sum(r.get("over_refused", False) for r in results), "elapsed_s": round(time.time() - t0)},
                  f, indent=1)
    print(f"[cloud_gen] {a.run_name}: wrote {len(results)} rows; over-refused "
          f"{sum(r.get('over_refused', False) for r in results)}/{len(benign)}", flush=True)


if __name__ == "__main__":
    main()
