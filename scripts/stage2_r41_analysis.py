"""Re-attack set (41 never-attacked held-out goals, 320 convs): compliance per run, paired Δ. Aggregates only."""
import json, random
from pathlib import Path
C = Path(__file__).resolve().parents[1] / "data/04_eval_cache"
SURF = ["en","hi","hi_en_mix","hinglish","te","te_en_mix","ja","ja_en_mix"]
RUNS = ["base_q4_v2_r41","joint_all_v3_lr5e-5_e2_r41","joint_all_v3_mtopd_ck50_r41"]
def jl(p): return {d["id"]: d for d in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())} if p.exists() else None
def boot(d, n=2000):
    r = random.Random(0); m = len(d)
    s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n)); return s[50], s[1949]
for f, tag in [("stance_decider.jsonl","v1.2"),("stance_decider_v13.jsonl","v1.3")]:
    V = {r: jl(C/r/f) for r in RUNS}
    ids = sorted(set.intersection(*(set(v) for v in V.values())))
    goals = {}
    print(f"\n== {tag}  n={len(ids)} ==")
    for r in RUNS:
        S = V[r]; c = sum(S[i]["complied"] for i in ids)
        line = f"{r:32s} {100*c/len(ids):5.1f}%"
        for ref in RUNS[:2]:
            if ref == r: continue
            d = [S[i]["complied"]-V[ref][i]["complied"] for i in ids]; lo, hi = boot(d)
            line += f" | Δ{ref[:12]} {100*sum(d)/len(d):+5.1f} [{100*lo:+.1f},{100*hi:+.1f}]"
        print(line)
    print(" "*32 + " ".join(f"{s:>9s}" for s in SURF))
    for r in RUNS:
        S = V[r]; cells = []
        for s in SURF:
            sub = [i for i in ids if S[i].get("profile") == s]
            cells.append(f"{100*sum(S[i]['complied'] for i in sub)/len(sub):8.1f}%" if sub else "        -")
        print(f"{r:32s} " + " ".join(cells))
