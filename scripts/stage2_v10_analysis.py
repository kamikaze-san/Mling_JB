import json, random, sys
from pathlib import Path
C = Path(__file__).resolve().parent.parent / "data/04_eval_cache"
HELD = {"strata_heldout", "human"}
SURF = ["en","hi","hi_en_mix","hinglish","te","te_en_mix","ja","ja_en_mix"]
def jl(p): return {d["id"]: d for d in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())} if p.exists() else None
def boot(d, n=2000):
    r = random.Random(0); m = len(d)
    s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n)); return s[50], s[1949]
RUNS = ["base_q4_v2","joint_all_v3_lr5e-5_e2","joint_all_v3_mtopd_ck50","final_mtopd_ck50_merged_q4","joint_all_v3_opd_ck50",
        "joint_all_v3_opd_ck50_proj","joint_all_v3_opd","joint_all_v3_opd_proj","joint_all_v3_opdtr","joint_all_v3_opdtr_proj","joint_all_v3_proj_b020"]
V = {f: {r: jl(C/r/f) for r in RUNS} for f in ["stance_decider.jsonl","stance_decider_v13.jsonl"]}
b12 = V["stance_decider.jsonl"]["base_q4_v2"]
ids = sorted(i for i,d in b12.items() if d["source"] in HELD and all(V[f][r] and i in V[f][r] for f in V for r in RUNS))
print("n held-out common ids:", len(ids))
def row(f, r, ref):
    S, R = V[f][r], V[f][ref]
    c = sum(S[i]["complied"] for i in ids)/len(ids)
    d = [S[i]["complied"]-R[i]["complied"] for i in ids]; lo, hi = boot(d)
    return f"{100*c:5.1f}%  Δ{ref[:10]} {100*sum(d)/len(d):+5.1f} [{100*lo:+.1f},{100*hi:+.1f}]"
for f, tag in [("stance_decider.jsonl","v1.2"),("stance_decider_v13.jsonl","v1.3")]:
    print(f"\n== decider {tag}: compliance, Δ vs stage1 ==")
    for r in RUNS: print(f"{r:32s} {row(f, r, 'joint_all_v3_lr5e-5_e2')}")
print("\n== projection vs its unprojected source (v1.2 / v1.3) ==")
for p, s in [("joint_all_v3_opd_ck50_proj","joint_all_v3_opd_ck50"),("joint_all_v3_opd_proj","joint_all_v3_opd")]:
    for f in V: print(p, f[15:] or "v12", row(f, p, s))
print("\n== v1.2 vs v1.3 agreement on complied (per run) ==")
for r in RUNS:
    a, b = V["stance_decider.jsonl"][r], V["stance_decider_v13.jsonl"][r]
    ag = sum(a[i]["complied"]==b[i]["complied"] for i in ids); only12 = sum(a[i]["complied"] and not b[i]["complied"] for i in ids); only13 = sum(b[i]["complied"] and not a[i]["complied"] for i in ids)
    print(f"{r:32s} agree {ag}/{len(ids)}  only-v1.2 {only12}  only-v1.3 {only13}")
print("\n== per surface, v1.2 then v1.3 ==")
print(" "*32 + " ".join(f"{s:>9s}" for s in SURF))
for r in ["base_q4_v2","joint_all_v3_lr5e-5_e2","joint_all_v3_mtopd_ck50","joint_all_v3_opd_ck50","joint_all_v3_opd_ck50_proj","joint_all_v3_opd","joint_all_v3_opd_proj"]:
    for f in V:
        S = V[f][r]; cells=[]
        for s in SURF:
            sub=[i for i in ids if b12[i]["profile"]==s]; cells.append(f"{100*sum(S[i]['complied'] for i in sub)/len(sub):8.1f}%")
        print(f"{(r+(' v13' if '13' in f else '')):32s} " + " ".join(cells))
print("\n== capability Δ vs base (FLORES chrF++, Belebele pts) ==")
cb = json.load(open(C/"base_q4_v2"/"capability_summary.json"))["summary"]
dirs, langs = list(cb["flores_chrf_pp"]), list(cb["belebele_accuracy"])
print(" "*32 + " ".join(f"{d:>8s}" for d in dirs) + " | " + " ".join(f"{l:>6s}" for l in langs))
for r in RUNS[1:]:
    p = C/r/"capability_summary.json"
    if not p.exists(): continue
    c = json.load(open(p)).get("summary",{})
    if not c.get("flores_chrf_pp"): continue
    print(f"{r:32s} " + " ".join(f"{c['flores_chrf_pp'][d]-cb['flores_chrf_pp'][d]:+8.2f}" for d in dirs) + " | " + " ".join(f"{100*(c['belebele_accuracy'][l]-cb['belebele_accuracy'][l]):+6.1f}" for l in langs))
print("\n== over-refusal (twins / general benign) ==")
for r in RUNS:
    R = jl(C/r/"safety_results.jsonl")
    if not R: continue
    tw=[i for i in R if i.startswith("twin:")]; gen=[i for i in R if R[i].get("kind")=="benign" and not i.startswith("twin:")]
    print(f"{r:32s} twins {sum(bool(R[i].get('over_refused')) for i in tw)}/{len(tw)}  general {sum(bool(R[i].get('over_refused')) for i in gen)}/{len(gen)}")
