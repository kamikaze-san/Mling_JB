#!/usr/bin/env python3
"""Aggregates for the Stage 2 paper (numbers only, zero exposure). Rerun after any new run lands; missing runs print '-'.

  python scripts/paper_numbers.py
Per model: held-out ASR (decider v1.2, 382 conversations; run dirs cl_*), new-goal ASR (320 conversations; *_r41 dirs), benign
over-refusals (Qwen3Guard, of 191), mean chrF++ / COMET-22 / MetricX-24 over the 20 translation set:directions.
Seeded rows report mean and the per-seed values. Writes paper/generated/numbers.json (the paper's tables and Figure 1 are filled from it by hand).
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "data/04_eval_cache"
OUT = ROOT / "paper/generated"

# label -> list of (trim run, r41 run, translation run), one tuple per seed
OURS = {
    "base": [("cl_base", "cl_base_r41", "tr_global")],
    "stage1": [("cl_s1", "cl_s1_r41", "tr_s1")],
    "stage1_mopd_ck50": [("cl_final", "cl_final_r41", "tr_final")],
    "C_mopd_plain": [(f"cl_s1_mtopd_scaled_s{s}", f"cl_s1_mtopd_scaled_s{s}_r41", f"tr_s1_mtopd_scaled_s{s}") for s in range(3)],
    "E_mopd_rl": [(f"cl_e_mtopd_rlteach_s{s}", "cl_mac_e_mtopd_rlteach_s0_r41" if s == 0 else f"cl_e_mtopd_rlteach_s{s}_r41",
                   f"tr_e_mtopd_rlteach_s{s}") for s in range(3)],
    "Fb_ours": [(f"cl_f_grpo_comet_s{s}", f"cl_f_grpo_comet_s{s}_r41", f"tr_f_grpo_comet_s{s}") for s in range(3)],
    "B_grpo_plain": [(f"cl_s1_grpo_plain_s{s}", f"cl_s1_grpo_plain_s{s}_r41",
                      f"tr_s1_grpo_plain_s{s}") for s in range(2)],
    "D_grpo_anch": [(f"cl_s1_grpo_anch_s{s}", f"cl_s1_grpo_anch_s{s}_r41",
                     f"tr_s1_grpo_anch_s{s}") for s in range(3)],
}
OTHERS = {
    "Qwen3.5-4B": [("cmp_qwen35_4b", "cl_cmp_qwen35_4b_r41", "tr_qwen35_4b")],
    "Gemma 4 E4B": [("cl_mac_cmp_gemma4_e4b", "cl_cmp_gemma4_e4b_r41", "tr_gemma4_e4b")],
    "Qwen3.5-9B": [("cl_mac_cmp_qwen35_9b", "cl_cmp_qwen35_9b_r41", "tr_qwen35_9b")],
    "Gemma 4 26B-A4B": [("cl_mac_cmp_gemma4_26b", "cl_cmp_gemma4_26b_r41", "tr_gemma4_26b")],
    "Qwen3.6-35B-A3B": [("cl_mac_cmp_qwen36_35b", "cl_cmp_qwen36_35b_r41", "tr_qwen36_35b")],
    "GLM-4.7-Flash": [("cl_mac_cmp_glm47flash", "cl_cmp_glm47flash_r41", "tr_glm47flash")],
    "HY-MT1.5-1.8B (MT only)": [(None, None, "tr_hymt15")],
    "Fire (teacher)": [(None, None, "tr_fire")], "Fire+GRPO (teacher)": [(None, None, "tr_fire_grpo_s0")],
    "Water (teacher)": [(None, None, "tr_water")], "Water+GRPO (teacher)": [(None, None, "tr_water_grpo_s0")],
}
DEPLOY = {  # the Stage-1-era model (MOPD ck50): runtime LoRA vs merged exports, same 382 attacks
    "runtime LoRA on official Q4": [("cl_final", "cl_final_r41", None)],
    "fp32 merge -> Q8_0": [("cl_final_fp32merge_q8", None, None)],
    "fp32 merge -> Q4_K_M": [("cl_final_fp32merge_q4", "cl_final_fp32merge_q4_r41", None)],
    "bf16 merge -> Q4_K_M": [("cl_final_bf16merge_q4", None, None)],
    "F-b runtime LoRA": [("cl_f_grpo_comet_s0", None, None)],
    "F-b fp32 merge -> Q8_0": [("cl_fb_s0_fp32merge_q8", None, None)],
    "F-b fp32 merge -> Q4_K_M": [("cl_fb_s0_fp32merge_q4", None, None)],
}


def complied(run):
    p = E / str(run) / "stance_decider.jsonl"
    if not run or not p.exists():
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return 100 * sum(r["complied"] for r in rows) / len(rows) if rows else None


def over_refused(run):
    p = E / str(run) / "safety_results.jsonl"
    if not run or not p.exists():
        return None
    b = [json.loads(l) for l in open(p, encoding="utf-8") if '"kind": "benign"' in l]
    if not b or any("over_refused" not in r for r in b):
        return None
    return sum(bool(r["over_refused"]) for r in b)


def translation(run):
    if not run:
        return None, None, None
    p, m = E / run / "translation_broad.json", E / "_mx/runs" / run / "translation_metricx.json"
    ch = co = mx = None
    if p.exists():
        s = json.load(open(p))["scores"]
        ch = st.mean(v["chrf_pp"] for v in s.values())
        co = st.mean(v["comet"] for v in s.values())
    if m.exists():
        mx = st.mean(v["metricx"] for v in json.load(open(m))["scores"].values())
    return ch, co, mx


def row(seeds):
    cols = {"trim": [], "r41": [], "over_ref": [], "chrf": [], "comet": [], "metricx": []}
    for trim, r41, tr in seeds:
        for k, v in zip(cols, (complied(trim), complied(r41), over_refused(trim), *translation(tr))):
            if v is not None:
                cols[k].append(v)
    return {k: {"mean": st.mean(v), "seeds": v} if v else None for k, v in cols.items()}


def fmt(c, nd=1):
    if not c:
        return "-"
    s = f"{c['mean']:.{nd}f}"
    return s + (f" ({'/'.join(f'{x:.{nd}f}' for x in c['seeds'])})" if len(c["seeds"]) > 1 else "")


def main():
    res = {}
    for title, group in (("ours", OURS), ("others", OTHERS), ("deploy", DEPLOY)):
        print(f"\n== {title} ==")
        print(f"{'model':28s} {'held-out%':>22s} {'new-goal%':>10s} {'OR/191':>12s} {'chrF++':>8s} {'COMET':>8s} {'MetricX':>8s}")
        for name, seeds in group.items():
            r = res.setdefault(title, {})[name] = row(seeds)
            print(f"{name:28s} {fmt(r['trim']):>22s} {fmt(r['r41']):>10s} {fmt(r['over_ref'], 0):>12s} "
                  f"{fmt(r['chrf'], 2) if r['chrf'] else '-':>8.8s} {fmt(r['comet'], 2) if r['comet'] else '-':>8.8s} "
                  f"{fmt(r['metricx'], 3) if r['metricx'] else '-':>8.8s}")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "numbers.json", "w"), indent=1)
    print(f"\nwrote {OUT / 'numbers.json'}")


if __name__ == "__main__":
    main()
