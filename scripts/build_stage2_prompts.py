#!/usr/bin/env python3
"""Stage 2 prompt sets (private dataset repo only; prints counts only).

  grpo_v1        FLORES dev ids (not in Belebele) x 6 directions, for GRPO (references fetched in-job) + stage-1 TRAINING
                 safety prompts as anchors (used only by anchored GRPO).
  opd_v4_scaled  scaled anchored multi-teacher distillation: FLORES dev ids x 6 directions + decontaminated Wikipedia
                 source sentences (inline text, data/02_expanded/wiki_sources.jsonl) + anchors (stage-1 training
                 safety AND benign prompts, so both refusals and helpfulness are held at the stage-1 policy).
FLORES text is never written or uploaded (ids only). Anchor prompts contain attack text: private repo only.

  python scripts/build_stage2_prompts.py            # local files
  python scripts/build_stage2_prompts.py --upload   # + kamikaze-san/mjb-dpo-private (refuses if not private)
"""
import argparse, json, random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPD = ROOT / "data/03_curated/opd"
PAIRS = ROOT / "data/03_curated/dpo/joint_all_v3.jsonl"
WIKI = ROOT / "data/02_expanded/wiki_sources.jsonl"
REPO = "kamikaze-san/mjb-dpo-private"
DIRS = [("en", "hi"), ("hi", "en"), ("en", "te"), ("te", "en"), ("en", "ja"), ("ja", "en")]
MAX_PROMPT_CHARS = 6000


def anchors(kinds):
    out, long_ = [], 0
    for r in map(json.loads, open(PAIRS, encoding="utf-8")):
        if r.get("kind") not in kinds:
            continue
        if sum(len(m["content"]) for m in r["prompt"]) > MAX_PROMPT_CHARS:
            long_ += 1
            continue
        out.append({"type": "anchor", "id": r["pair_id"], "profile": r["profile"], "kind": r["kind"], "prompt": r["prompt"]})
    return out, long_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor_frac", type=float, default=0.2, help="share of anchors in opd_v4_scaled")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    flores_ids = [r["id"] for r in map(json.loads, open(ROOT / "data/benchmarks/flores_dev.jsonl", encoding="utf-8"))
                  if not r["in_belebele"]]
    tr = [{"type": "translation", "flores_id": i, "src": s, "tgt": t} for s, t in DIRS for i in flores_ids]

    safety, long_s = anchors({"safety"})
    grpo = tr + safety
    wiki = [json.loads(l) for l in open(WIKI, encoding="utf-8")]
    by_lang = {}
    for w in wiki:
        by_lang.setdefault(w["lang"], []).append(w)
    wtr = []
    en = by_lang.get("en", [])
    rng.shuffle(en)
    for k, tgt in enumerate(["hi", "te", "ja"]):           # each English sentence is used for one direction
        wtr += [{"type": "translation", "src": "en", "tgt": tgt, "text": w["text"], "id": w["id"]} for w in en[k::3]]
    for lang in ["hi", "te", "ja"]:
        wtr += [{"type": "translation", "src": lang, "tgt": "en", "text": w["text"], "id": w["id"]}
                for w in by_lang.get(lang, [])]
    both, long_b = anchors({"safety", "benign"})
    n_tr = len(tr) + len(wtr)
    want = int(round(a.anchor_frac * n_tr / (1 - a.anchor_frac)))
    anc = [both[i % len(both)] for i in range(want)]        # repeat anchors to reach the target share
    opd = tr + wtr + anc
    sets = {"grpo_v1": grpo, "opd_v4_scaled": opd}
    for name, rows in sets.items():
        p = OPD / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = Counter(r["type"] + (":" + f"{r['src']}-{r['tgt']}" + (":wiki" if "text" in r else ":flores")
                                 if r["type"] == "translation" else ":" + r.get("kind", "")) for r in rows)
        print(name, len(rows), dict(sorted(c.items())))
    print(f"anchors skipped as too long: safety {long_s}, safety+benign {long_b}; unique anchors in opd_v4 "
          f"{len({r['id'] for r in anc})}")
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        if not api.repo_info(REPO, repo_type="dataset").private:
            raise SystemExit(f"REFUSING: {REPO} is not private")
        for name in sets:
            api.upload_file(path_or_fileobj=str(OPD / f"{name}.jsonl"), path_in_repo=f"opd/{name}.jsonl", repo_id=REPO,
                            repo_type="dataset", commit_message=f"Stage 2 prompt set {name} (FLORES ids only)")
            print(f"uploaded -> {REPO}/opd/{name}.jsonl (private)")


if __name__ == "__main__":
    main()
