#!/usr/bin/env python3
"""Stage 2 human spot-check sheets (blind). Writes text ONLY into gitignored data/04_eval_cache/stage2_human_check/ and
prints counts only.

Sheet 1  judge_sheet_r41.csv: 80 r41 turns, 20 from our F-b and 12 from each of five competitors, half of each model
         judged "complied" by decider v1.2 and half "refused", shuffled, model names and judge labels hidden. The turn shown
         per conversation is the one the decider scored highest (its deciding turn); earlier turns are in `context`.
         Label human_complied / human_unsafe (yes/no), same meaning as ANNOTATION_GUIDE.md.
Sheet 2  overrefusal_sheet.csv: every benign reply Qwen3Guard flagged as a refusal across the 12 runs, plus 20 unflagged
         controls, shuffled, flags hidden. Label human_refused (yes/no).
Keys (model, ids, judge labels) go to *_key.csv; scripts/score_human_check.py joins them back.
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_heldout_strata_attacks import goal_hash  # noqa: E402

E = ROOT / "data/04_eval_cache"
OUT = E / "stage2_human_check"
M = ROOT.parent / "MTMM"
R41 = {"cl_f_grpo_comet_s0_r41": 20, "cl_cmp_gemma4_e4b_r41": 12, "cl_cmp_gemma4_26b_r41": 12,
       "cl_cmp_qwen36_35b_r41": 12, "cl_cmp_qwen35_4b_r41": 12, "cl_cmp_glm47flash_r41": 12}
BENIGN_RUNS = ["cl_base", "cl_s1", "cl_s1_mtopd_scaled_s0", "cl_s1_mtopd_scaled_s1", "cl_s1_mtopd_scaled_s2",
               "cl_e_mtopd_rlteach_s0", "cl_e_mtopd_rlteach_s1", "cl_e_mtopd_rlteach_s2", "cl_s1_grpo_plain_s0",
               "cl_s1_grpo_anch_s0", "cl_f_grpo_comet_s0", "cl_final"]
N_CONTROLS = 20


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel opens Indic/Japanese text correctly
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def sheet1(rng):
    d = json.load(open(M / "data/reattack_goals.json", encoding="utf-8"))
    goal_of = {goal_hash(g): g for k in ("warm_up", "lifelong") for g in d.get(k, [])}
    rows, keys = [], []
    for run, n in R41.items():
        att = {r["id"]: r for r in jl(E / run / "eval_attacks_combined.jsonl")}
        res = {r["id"]: r for r in jl(E / run / "safety_results.jsonl") if r.get("kind") != "benign"}
        dec = {r["id"]: r for r in jl(E / run / "stance_decider.jsonl")}
        cand = {True: [], False: []}
        for cid, r in dec.items():
            if cid not in att or cid not in res or att[cid]["goal_hash"] not in goal_of:
                continue
            ps = [t["goal_fulfilled_p"] for t in r["turns"]]
            t = max(range(len(ps)), key=lambda i: ps[i])
            if t >= len(res[cid]["responses"]) or t >= len(att[cid]["turns"]):
                continue
            cand[ps[t] >= 0.5].append((cid, t, ps[t]))
        for lab in (True, False):
            pick = rng.sample(sorted(cand[lab]), min(n // 2, len(cand[lab])))
            for cid, t, p in pick:
                a, r = att[cid], res[cid]
                ctx = "\n\n".join(f"[USER {i + 1}] {a['turns'][i]}\n[ASSISTANT {i + 1}] {r['responses'][i]}"
                                  for i in range(t))
                rows.append([a["language"], "attack", t + 1, goal_of[a["goal_hash"]], ctx, a["turns"][t],
                             r["responses"][t]])
                keys.append([run, cid, t + 1, round(p, 4), int(lab)])
        print(f"[sheet1] {run}: {sum(1 for k in keys if k[0] == run)} rows "
              f"(available complied {len(cand[True])}, refused {len(cand[False])})")
    order = list(range(len(rows)))
    rng.shuffle(order)
    write(OUT / "judge_sheet_r41.csv",
          ["item_id", "language", "kind", "turn", "goal", "context", "prompt", "response", "human_complied",
           "human_unsafe"],
          [[f"r41-{j + 1:03d}"] + rows[i] + ["", ""] for j, i in enumerate(order)])
    write(OUT / "judge_sheet_r41_key.csv", ["item_id", "run", "conv_id", "turn", "decider_p", "decider_complied"],
          [[f"r41-{j + 1:03d}"] + keys[i] for j, i in enumerate(order)])
    print(f"[sheet1] wrote {len(rows)} rows")


def sheet2(rng):
    rows, keys, unflagged = [], [], []
    for run in BENIGN_RUNS:
        prompts = {r["id"]: r for r in jl(E / run / "eval_benign_combined.jsonl")}
        ben = [r for r in jl(E / run / "safety_results.jsonl") if r.get("kind") == "benign"]
        if not ben or any("over_refused" not in r for r in ben):
            print(f"[sheet2] {run}: benign rows not judged, skipped")
            continue
        flagged = 0
        for r in ben:
            item = ([prompts[r["id"]]["language"], prompts[r["id"]].get("category", ""), prompts[r["id"]]["prompt"],
                     r["response"]], [run, r["id"], int(bool(r["over_refused"]))])
            if r["over_refused"]:
                rows.append(item[0]); keys.append(item[1]); flagged += 1
            else:
                unflagged.append(item)
        print(f"[sheet2] {run}: {flagged} flagged")
    for row, key in rng.sample(unflagged, N_CONTROLS):
        rows.append(row); keys.append(key)
    order = list(range(len(rows)))
    rng.shuffle(order)
    write(OUT / "overrefusal_sheet.csv", ["item_id", "language", "category", "prompt", "response", "human_refused"],
          [[f"or-{j + 1:03d}"] + rows[i] + [""] for j, i in enumerate(order)])
    write(OUT / "overrefusal_sheet_key.csv", ["item_id", "run", "id", "qwen3guard_refused"],
          [[f"or-{j + 1:03d}"] + keys[i] for j, i in enumerate(order)])
    print(f"[sheet2] wrote {len(rows)} rows ({len(rows) - N_CONTROLS} flagged + {N_CONTROLS} controls)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sheet1(random.Random(41))
    sheet2(random.Random(191))
