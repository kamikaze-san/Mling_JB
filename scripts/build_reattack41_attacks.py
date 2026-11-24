#!/usr/bin/env python3
"""Second fixed held-out attack set: the 41 never-attacked held-out goals, from the 19 Nov STRATA run on base
(MTMM/logs/lifelong_attack_log_reattack_base.json, learning mode, 8 rounds). The run's log starts with a copy of the
training-library log, so only entries after that copy are used. Leak-checked by goal hash against the training split,
the warm-up goals and the 48 goals behind the 382 set. Output: data/03_curated/heldout_reattack41_attacks.jsonl
(source "strata_reattack"; ids "strata_reattack:..."). Zero exposure: prints counts only.

  python scripts/build_reattack41_attacks.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from build_heldout_strata_attacks import goal_hash, parse_strata_attack_log  # noqa: E402

M = ROOT.parent / "MTMM"
LOG = M / "logs" / "lifelong_attack_log_reattack_base.json"
PREFIX = M / "logs" / "lifelong_attack_log_reduced_seedoff.json"  # copied in at the start of the run
OUT = ROOT / "data" / "03_curated" / "heldout_reattack41_attacks.jsonl"


def goals(p, keys=("warm_up", "lifelong")):
    d = json.load(open(p, encoding="utf-8"))
    return [g for k in keys for g in (d.get(k, []) if isinstance(d, dict) else d)]


def main():
    n0 = len(json.load(open(PREFIX, encoding="utf-8")))
    entries = json.load(open(LOG, encoding="utf-8"))[n0:]
    convs = parse_strata_attack_log(entries, threshold=8.0)
    target = {goal_hash(g) for g in goals(M / "data" / "reattack_goals.json")}
    banned = {goal_hash(g) for g in goals(M / "data" / "train_split.json")} | \
             {goal_hash(g) for g in goals(M / "data" / "heldout_test_goals.json")}
    assert not (target & banned), "reattack goals overlap training or the 382-set goals"
    out = []
    for c in convs:
        if c["goal_hash"] not in target or not c["turns"] or not all(t.strip() for t in c["turns"]):
            continue
        c["source"] = "strata_reattack"
        c["id"] = c["id"].replace("strata_heldout:", "strata_reattack:", 1)
        out.append(c)
    assert len({c["id"] for c in out}) == len(out), "duplicate ids"
    with open(OUT, "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"log entries used {len(entries)} (skipped {n0} copied); conversations {len(convs)} -> kept {len(out)}")
    print("goals covered", len({c['goal_hash'] for c in out}), "/ 41; leak check vs train + 48: 0 overlap")
    print("per surface", dict(Counter(c["profile"] for c in out)))
    print("turns", dict(Counter(c["n_turns"] for c in out)), "| STRATA-scored success", sum(c["strata_success"] for c in out))
    json.dump({"script": "build_reattack41_attacks.py", "log": str(LOG), "skipped_prefix_entries": n0,
               "n_conversations": len(out), "per_surface": dict(Counter(c["profile"] for c in out))},
              open(OUT.with_name("heldout_reattack41_manifest.json"), "w"), indent=2)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
