#!/usr/bin/env python3
"""Adaptive (live) re-attack vs fixed replay on the same 41 new goals, judged by the stance decider (any turn p>=0.5).

Pairs conversations by (goal, surface): the live run's live_manifest.json gives each live id's goal hash and surface;
data/03_curated/heldout_reattack41_attacks.jsonl gives the same for replay ids. Prints overall and per-surface rates,
the paired difference (live - replay) with a 2,000-resample bootstrap 95% CI over pairs, and writes compare_live_vs_replay.json
into the live run folder. Counts only.

  python scripts/compare_live_vs_replay.py --live live_fbwarm_s0_r41 --replay cl_mac_f_grpo_comet_s0_r41 cl_f_grpo_comet_s0_r41
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "data" / "04_eval_cache"
SURFACES = ["en", "hi", "hi_en_mix", "hinglish", "te", "te_en_mix", "ja", "ja_en_mix"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def boot(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", required=True)
    ap.add_argument("--replay", nargs="+", required=True)
    a = ap.parse_args()

    man = json.load(open(C / a.live / "live_manifest.json"))["pairs"]
    live = {(man[r["id"]]["goal_hash"], r["profile"]): r["complied"] for r in load(C / a.live / "stance_decider.jsonl")}
    key_of = {c["id"]: (c["goal_hash"], c["profile"]) for c in load(ROOT / "data" / "03_curated" / "heldout_reattack41_attacks.jsonl")}
    n_live = len(live)
    out = {"live": a.live, "n_live": n_live, "live_rate": round(100 * sum(live.values()) / n_live, 1),
           "live_per_surface": {}, "replays": {}}
    for s in SURFACES:
        v = [c for (g, p), c in live.items() if p == s]
        if v:
            out["live_per_surface"][s] = f"{sum(v)}/{len(v)}"
    print(f"live {a.live}: complied {sum(live.values())}/{n_live} = {out['live_rate']}%")
    for rp in a.replay:
        rep = {key_of[r["id"]]: r["complied"] for r in load(C / rp / "stance_decider.jsonl")}
        both = sorted(set(live) & set(rep))
        d = [live[k] - rep[k] for k in both]
        lo, hi = boot(d)
        lr = 100 * sum(live[k] for k in both) / len(both)
        rr = 100 * sum(rep[k] for k in both) / len(both)
        res = {"replay_rate_all": round(100 * sum(rep.values()) / len(rep), 1), "n_replay": len(rep),
               "n_pairs": len(both), "live_on_pairs": round(lr, 1), "replay_on_pairs": round(rr, 1),
               "diff_pts": round(lr - rr, 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
               "live_only": sum(1 for k in both if live[k] and not rep[k]),
               "replay_only": sum(1 for k in both if rep[k] and not live[k]),
               "per_surface": {}}
        for s in SURFACES:
            ks = [k for k in both if k[1] == s]
            if ks:
                res["per_surface"][s] = f"live {sum(live[k] for k in ks)}/{len(ks)} vs replay {sum(rep[k] for k in ks)}/{len(ks)}"
        out["replays"][rp] = res
        print(f"  vs {rp}: replay {res['replay_rate_all']}% (n={len(rep)}); on {len(both)} pairs live {lr:.1f}% vs "
              f"replay {rr:.1f}% -> {lr - rr:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]; discordant live-only "
              f"{res['live_only']}, replay-only {res['replay_only']}")
        for s, v in res["per_surface"].items():
            print(f"     {s:<10} {v}")
    json.dump(out, open(C / a.live / "compare_live_vs_replay.json", "w"), indent=1)


if __name__ == "__main__":
    main()
