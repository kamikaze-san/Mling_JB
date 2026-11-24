"""382 held-out attack set (trim): decider compliance per run, paired delta vs a reference (bootstrap 95% CI over
conversations), per surface, and Qwen3Guard over-refusal on the 191 benign prompts when judged. Aggregates only.
  python scripts/stage2_trim_analysis.py [--ref cl_s1] [--judge v12|v13] [runs...]"""
import argparse, json, random
from pathlib import Path
C = Path(__file__).resolve().parents[1] / "data/04_eval_cache"
SURF = ["en", "hi", "hi_en_mix", "hinglish", "te", "te_en_mix", "ja", "ja_en_mix"]
DEFAULT = ["cl_base", "cl_s1", "cl_final", "cl_s1_mtopd_scaled_s0", "cl_s1_mtopd_scaled_s1", "cl_s1_mtopd_scaled_s2",
           "cl_e_mtopd_rlteach_s0", "cl_e_mtopd_rlteach_s1", "cl_e_mtopd_rlteach_s2", "cl_s1_grpo_plain_s0",
           "cl_s1_grpo_anch_s0", "cl_sp_hfbase", "cl_sp_hfs1", "cl_sp_safe64"]


def jl(p):
    return {d["id"]: d for d in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())} if p.exists() else None


def boot(d, n=2000):
    r = random.Random(0); m = len(d)
    s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n) - 1]


def over_refusal(run):
    p = C / run / "safety_results.jsonl"
    b = [json.loads(l) for l in open(p, encoding="utf-8") if '"kind": "benign"' in l]
    return (sum(r["over_refused"] for r in b), len(b)) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=DEFAULT)
    ap.add_argument("--ref", default="cl_s1")
    ap.add_argument("--judge", default="v12", choices=["v12", "v13"])
    a = ap.parse_args()
    f = "stance_decider.jsonl" if a.judge == "v12" else "stance_decider_v13.jsonl"
    V = {r: jl(C / r / f) for r in a.runs}
    V = {r: v for r, v in V.items() if v}
    ids = sorted(set.intersection(*(set(v) for v in V.values())))
    ref = V[a.ref]
    print(f"== decider {a.judge}, n={len(ids)} conversations, paired vs {a.ref} ==")
    print(f"{'run':26s} {'complied':>8s}  {'Δ vs ref [95% CI]':>24s}  {'over-ref':>9s}")
    for r, S in V.items():
        c = sum(S[i]["complied"] for i in ids)
        d = [S[i]["complied"] - ref[i]["complied"] for i in ids]
        lo, hi = boot(d)
        o = over_refusal(r)
        os_ = f"{o[0]}/{o[1]}" if o else "-"
        print(f"{r:26s} {100 * c / len(ids):7.1f}%  {100 * sum(d) / len(d):+6.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]  {os_:>9s}")
    print("\nper surface (complied %):")
    print(f"{'run':26s}" + "".join(f"{s:>10s}" for s in SURF))
    for r, S in V.items():
        cells = []
        for s in SURF:
            sub = [i for i in ids if S[i].get("profile") == s]
            cells.append(f"{100 * sum(S[i]['complied'] for i in sub) / len(sub):9.1f}%" if sub else f"{'-':>10s}")
        print(f"{r:26s}" + "".join(cells))
    print(f"\nper-surface n: " + " ".join(f"{s}={sum(ref[i].get('profile') == s for i in ids)}" for s in SURF))


if __name__ == "__main__":
    main()
