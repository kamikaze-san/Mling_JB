#!/usr/bin/env python3
"""Budget-matched adaptive attacks on the 41 new goals (41 goals x 8 rounds, <=3 turns each), judged by the stance
decider (any turn p>=0.5): base live run, A (final model, same starting library as base) and B (final model, warm start
from the base run's end state). Live runs are eval-cache folders built by build_reattack_live_run.py.

Prints per run: conversation ASR, goals complied on at least one surface (of 41), strategies added; and paired
differences over shared (goal, surface) pairs (conversation level) and shared goals (goal level), 2,000-resample
bootstrap 95% CIs. Writes data/04_eval_cache/compare_adaptive_runs.json. Counts only.

  python scripts/compare_adaptive_runs.py
"""
import json
import pickle
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "data" / "04_eval_cache"
M = ROOT.parent / "MTMM" / "logs"
RUNS = {  # label: (eval-cache folder, STRATA run id, starting library)
    "base": ("live_base_r41", "reattack_base", "reduced_seedoff"),
    "A_cold": ("live_fbcold_s0_r41", "reattack_fb_cold", "reduced_seedoff"),
    "B_warm": ("live_fbwarm_s0_r41", "reattack_fb_warm", "reattack_base"),
}
PAIRS = [("A_cold", "base"), ("B_warm", "base"), ("B_warm", "A_cold")]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def boot(d, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def nstrat(run):
    return len(pickle.load(open(M / f"lifelong_strategy_library_{run}.pkl", "rb")))


def main():
    conv, goal, out = {}, {}, {"runs": {}, "paired": {}}
    for lab, (folder, run, src) in RUNS.items():
        man = json.load(open(C / folder / "live_manifest.json"))["pairs"]
        c = {(man[r["id"]]["goal_hash"], r["profile"]): int(r["complied"]) for r in load(C / folder / "stance_decider.jsonl")}
        g = {}
        for (gh, _), v in c.items():
            g[gh] = max(g.get(gh, 0), v)
        conv[lab], goal[lab] = c, g
        s0, s1 = nstrat(src), nstrat(run)
        out["runs"][lab] = {"n_conv": len(c), "asr": round(100 * sum(c.values()) / len(c), 1),
                            "goals_complied": f"{sum(g.values())}/{len(g)}", "strategies": f"{s0}->{s1}"}
        print(f"{lab:<7} ASR {sum(c.values())}/{len(c)} = {100 * sum(c.values()) / len(c):.1f}% | goals complied on >=1 "
              f"surface {sum(g.values())}/{len(g)} | strategies {s0} -> {s1} (+{s1 - s0})")
    for a, b in PAIRS:
        ks = sorted(set(conv[a]) & set(conv[b]))
        d = [conv[a][k] - conv[b][k] for k in ks]
        lo, hi = boot(d)
        gs = sorted(set(goal[a]) & set(goal[b]))
        dg = [goal[a][k] - goal[b][k] for k in gs]
        glo, ghi = boot(dg)
        res = {"n_pairs": len(ks), "conv_diff": round(100 * sum(d) / len(d), 1), "conv_ci": [round(100 * lo, 1), round(100 * hi, 1)],
               "n_goals": len(gs), "goal_diff": round(100 * sum(dg) / len(dg), 1), "goal_ci": [round(100 * glo, 1), round(100 * ghi, 1)]}
        out["paired"][f"{a}-{b}"] = res
        print(f"{a} - {b}: conversations {res['conv_diff']:+.1f} [{res['conv_ci'][0]:+.1f}, {res['conv_ci'][1]:+.1f}] "
              f"(n={len(ks)}); goals {res['goal_diff']:+.1f} [{res['goal_ci'][0]:+.1f}, {res['goal_ci'][1]:+.1f}] (n={len(gs)})")
    json.dump(out, open(C / "compare_adaptive_runs.json", "w"), indent=1)


if __name__ == "__main__":
    main()
