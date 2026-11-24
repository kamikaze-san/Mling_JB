#!/usr/bin/env python3
"""MetricX-24 (hybrid, reference-based) scores for stored translation hypotheses: a HELD-OUT metric for runs trained
with a COMET reward (scoring those with COMET alone would be circular). Lower is better (0-25, error-points scale).

Run with the SEPARATE MetricX venv (transformers==4.30.2, the version the MetricX code targets):
  python scripts/score_metricx.py --names tr_global,tr_e_mtopd_rlteach_s0 --items /tmp/tr_items.jsonl
Inputs: data/04_eval_cache/<name>/translation_broad_hyps.jsonl (ids + hypotheses) and the scratch items file written by
eval_translation_vllm.py (source/reference text, never uploaded). Writes <name>/translation_metricx.json
{"scores": {"bench:dir": {"n", "metricx"}}}. Prints numbers only.
Robustness: batches are capped by tokens (long degenerate hypotheses cannot OOM a 24 GB card), a CUDA OOM splits the
batch instead of killing the job, non-finite scores abort that run, a failing run does not stop the others, and with
--upload_repo each run's file is uploaded as soon as it is written (a job timeout loses at most the run in progress).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "data/04_eval_cache"


def upload(path, repo, dest, tries=3):
    import os
    from huggingface_hub import HfApi
    for t in range(tries):
        try:
            HfApi(token=os.environ.get("HF_TOKEN")).upload_file(path_or_fileobj=str(path), path_in_repo=dest,
                                                                repo_id=repo, repo_type="dataset")
            print(f"[metricx] uploaded {dest}", flush=True)
            return True
        except Exception as ex:  # network hiccup: retry, never kill scoring
            print(f"[metricx] upload attempt {t + 1} failed: {type(ex).__name__}", flush=True)
            time.sleep(20)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--items", default="/tmp/tr_items.jsonl")
    ap.add_argument("--model", default="google/metricx-24-hybrid-xl-v2p6-bfloat16")
    ap.add_argument("--tokenizer", default="google/mt5-xl")
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--batch", type=int, default=32, help="max sequences per batch")
    ap.add_argument("--max_tokens", type=int, default=16384, help="max padded tokens per batch")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="tests: score only the first N hypotheses per run")
    ap.add_argument("--upload_repo", default="", help="private dataset repo: upload each run's file when written")
    ap.add_argument("--upload_suffix", default="")
    ap.add_argument("--slow_tokenizer", action="store_true", help="tests only (sentencepiece tokenizer, same ids)")
    a = ap.parse_args()
    import torch
    import transformers
    sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))
    from metricx24_models import MT5ForRegression

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = transformers.AutoTokenizer.from_pretrained(a.tokenizer, use_fast=not a.slow_tokenizer)
    model = MT5ForRegression.from_pretrained(a.model, torch_dtype="auto").to(dev).eval()
    items = {}
    for l in open(a.items, encoding="utf-8"):
        bench, s, t, iid, src, ref = json.loads(l)
        items[iid] = (src, ref)
    print(f"[metricx] model ready ({a.model}), {len(items)} items", flush=True)

    def predict(rows):
        """rows: list of token-id lists. Splits in half on CUDA OOM (down to one sequence)."""
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for r, x in enumerate(rows):
            ids[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
        try:
            with torch.no_grad():
                return model(input_ids=ids.to(dev), attention_mask=att.to(dev)).predictions.float().cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            if len(rows) == 1:
                raise
            del ids, att
            torch.cuda.empty_cache()
            print(f"[metricx] OOM at {len(rows)}x{L}, splitting", flush=True)
            h = len(rows) // 2
            return predict(rows[:h]) + predict(rows[h:])

    failed = []
    for name in a.names.split(","):
        try:
            p = E / name / "translation_broad_hyps.jsonl"
            if not p.exists():
                raise RuntimeError("no hypotheses")
            hyps = [json.loads(l) for l in open(p, encoding="utf-8")]
            if a.limit:
                hyps = hyps[:a.limit]
            miss = [h["id"] for h in hyps if h["id"] not in items]
            if miss:
                raise RuntimeError(f"{len(miss)} hypothesis ids not in the items file")
            enc = []
            for h in hyps:
                src, ref = items[h["id"]]
                ids = tok(f"source: {src} candidate: {h['hyp']} reference: {ref}", max_length=a.max_len,
                          truncation=True, padding=False)["input_ids"][:-1]  # MetricX drops the final EOS
                enc.append(ids)
            order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
            scores = [None] * len(enc)
            t0 = time.time()
            b = 0
            while b < len(order):
                # grow the batch while it fits both caps (order is length-sorted, so the last row is the longest)
                n = 1
                while (n < a.batch and b + n < len(order)
                       and (n + 1) * len(enc[order[b + n]]) <= a.max_tokens):
                    n += 1
                idx = order[b:b + n]
                for i, x in zip(idx, predict([enc[i] for i in idx])):
                    scores[i] = x
                b += n
            bad = sum(1 for x in scores if x is None or not math.isfinite(x))
            if bad:
                raise RuntimeError(f"{bad} missing or non-finite scores")
            groups = {}
            for h, x in zip(hyps, scores):
                groups.setdefault(f"{h['bench']}:{h['dir']}", []).append(x)
            res = {k: {"n": len(v), "metricx": round(sum(v) / len(v), 3)} for k, v in sorted(groups.items())}
            out = E / name / "translation_metricx.json"
            with open(out, "w") as f:
                json.dump({"model": a.model, "segments": len(hyps), "scores": res}, f, indent=1)
            mean = sum(v["metricx"] for v in res.values()) / len(res)
            print(f"[metricx] {name}: mean {mean:.3f} over {len(res)} sets, {len(hyps)} segs, "
                  f"{round(time.time() - t0)}s", flush=True)
            if a.upload_repo and not upload(out, a.upload_repo, f"runs/{name}/translation_metricx{a.upload_suffix}.json"):
                with open(E / "metricx_upload_failed.txt", "a") as f:  # the job's fallback uploader retries these
                    f.write(name + "\n")
        except Exception as ex:
            if isinstance(ex, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            msg = str(ex)[:120] if isinstance(ex, RuntimeError) else ""  # our own messages are counts only
            print(f"[metricx] {name}: FAILED ({type(ex).__name__} {msg})", flush=True)
            failed.append(name)
    if failed:
        print(f"[metricx] failed runs: {','.join(failed)}", flush=True)
        sys.exit(6)


if __name__ == "__main__":
    main()
