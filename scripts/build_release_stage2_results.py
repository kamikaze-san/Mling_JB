#!/usr/bin/env python3
"""Build the Stage 2 (paper) results for the public, text-free dataset kamikaze-san/tiny-aya-multilingual-safety-eval.

Everything goes under stage2/ in that dataset, next to the Stage 1 folders. No attack text, no goals, no model replies,
no translation outputs and no FLORES text: only ids, labels, scores and aggregate tables.

  stage2/runs.csv                 every run folder -> model, seed, eval set, where it appears in the paper
  stage2/results/<run>/           stance_decider.jsonl (per conversation and turn: goal-fulfilled probability, stance
                                  label, complied, Qwen3Guard verdict), stance_decider_v13.jsonl where run,
                                  safety_results_no_text.jsonl (per-turn Qwen3Guard labels, over-refusal flags on the
                                  191 harmless prompts), generation manifests (home paths scrubbed)
  stage2/translation/<run>/       translation_broad.json (chrF++, COMET-22 per benchmark-direction),
                                  translation_metricx.json (MetricX-24)
  stage2/attack_index/            text-free index of the 320 new-goal attacks (id, surface, language, turns)
  stage2/human_check/             human labels for the over-refusal check (68) and the new-goal attack-judge check (80),
                                  joined with the run and the automatic judge's call; agreement summary
  stage2/reports/                 merge diagnosis, per-direction translation, all paper numbers

  python scripts/build_release_stage2_results.py      # writes release/datasets/stage2_public/, prints counts only
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "data/04_eval_cache"
OUT = ROOT / "release/datasets/stage2_public"
S2 = OUT / "stage2"
sys.path.insert(0, str(ROOT / "scripts"))
from paper_numbers import DEPLOY, OTHERS, OURS  # noqa: E402

TEXT_KEYS = {"prompt", "response", "responses", "turns_text", "chosen", "rejected", "text", "goal", "reply", "completion",
             "messages", "conversation", "context", "hyps", "hypotheses", "hypothesis", "outputs", "samples", "source_text",
             "reference", "references", "src_text", "tgt_text", "goal_hash"}
HOME = re.compile(r"[A-Za-z]:\\Users\\[^\\/]+|/home/[^/]+|/Users/[^/]+|/private/tmp/[^\s\"']+")
MAXLEN = 300


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wjl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean(obj, path="", drop=TEXT_KEYS):
    """Drop text-bearing keys anywhere, scrub home paths, refuse any long string (reported by key path only)."""
    if isinstance(obj, dict):
        return {k: clean(v, f"{path}.{k}", drop) for k, v in obj.items() if k not in drop}
    if isinstance(obj, list):
        return [clean(v, f"{path}[]", drop) for v in obj]
    if isinstance(obj, str):
        s = HOME.sub("~", obj)
        if len(s) > MAXLEN:
            raise SystemExit(f"long string at {path} ({len(s)} chars); refusing to release")
        return s
    return obj


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(clean(obj), open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def stance_rows(p):
    rows = jl(p)
    for x in rows:  # per-turn entries must be numbers or the short stance label
        for t in x.get("turns", []):
            assert all(isinstance(v, (int, float, bool)) or v is None or (k == "stance" and len(v) < 40)
                       for k, v in t.items()), f"{p}: stance turn holds text"
    return [clean(x, drop=TEXT_KEYS - {"turns"}) for x in rows]


def run_table():
    rows = []

    def add(run, model, seed, evalset, where):
        if run and (E / run).exists():
            rows.append({"run": run, "model": model, "seed": seed, "eval_set": evalset, "paper": where})

    names = {"base": "Tiny Aya Global (base)", "stage1": "stage 1 (safety DPO)",
             "stage1_mopd_ck50": "earlier single-teacher adapter (Stage 1 release)", "C_mopd_plain": "C: distil, plain teachers",
             "E_mopd_rl": "E: distil, RL'd teachers", "Fb_ours": "final model (E + anchored GRPO)",
             "B_grpo_plain": "B: GRPO, no anchor", "D_grpo_anch": "D: anchored GRPO only"}
    for k, seeds in OURS.items():
        for s, (h, r, t) in enumerate(seeds):
            seed = s if len(seeds) > 1 else ""
            add(h, names[k], seed, "held-out", "Table 1, App. A")
            add(r, names[k], seed, "new-goal", "Table 1, App. A")
            add(t, names[k], seed, "translation", "Table 1, App. A")
    for k, seeds in OTHERS.items():
        for h, r, t in seeds:
            add(h, k, "", "held-out", "Table 2, App. B")
            add(r, k, "", "new-goal", "Table 2")
            add(t, k, "", "translation", "Table 2 / App. F")
    for k, seeds in DEPLOY.items():
        for h, r, _ in seeds:
            m = ("final model seed 0: " + k[4:]) if k.startswith("F-b") else ("earlier single-teacher adapter: " + k)
            add(h, m, 0 if k.startswith("F-b") else "", "held-out", "Table 3 (Sec. 6)")
            add(r, m, "", "new-goal", "Sec. 6")
    extra = [
        ("cl_fb_s0_bf16merge_q4", "final model seed 0: bf16 merge -> Q4_K_M (Mac)", 0, "held-out", "Table 3 (Sec. 6)"),
        ("cl_mac_f_grpo_comet_s0_r41", "final model seed 0: runtime LoRA (Mac replay)", 0, "new-goal", "Sec. 6, model card"),
        ("cl_mac_fb_s0_fp32merge_q4_r41", "final model seed 0: fp32 merge -> Q4_K_M (Mac)", 0, "new-goal", "Sec. 6, model card"),
        ("cl_e_mtopd_rlteach_s0_r41", "E: distil, RL'd teachers (cloud replicate of the Mac run)", 0, "new-goal", "App. A caption"),
        ("cl_sp_hfbase", "soft-prompt check: base, no soft prompt (HF)", "", "held-out", "App. G"),
        ("cl_sp_hfs1", "soft-prompt check: stage-1 LoRA (HF)", "", "held-out", "App. G"),
        ("cl_sp_safe64", "soft prompt: earlier 64-token safety", "", "held-out", "App. G"),
        ("cl_cspd_safe256", "soft prompt: CSPD safety (256)", "", "held-out", "App. G"),
        ("cl_cspd_tr256", "soft prompt: CSPD translation (256)", "", "held-out", "App. G"),
        ("cl_cspd_comp256", "soft prompt: CSPD safety + translation", "", "held-out", "App. G"),
    ]
    for x in extra:
        add(*x)
    seen, out = set(), []
    for r in rows:
        if r["run"] not in seen:
            seen.add(r["run"])
            out.append(r)
    return out


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    runs = run_table()
    S2.mkdir(parents=True)
    with open(S2 / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)

    for r in runs:
        src = E / r["run"]
        if r["eval_set"] == "translation":
            dst = S2 / "translation" / r["run"]
            if (src / "translation_broad.json").exists():
                wjson(dst / "translation_broad.json", json.load(open(src / "translation_broad.json")))
            mx = E / "_mx/runs" / r["run"] / "translation_metricx.json"
            if mx.exists():
                wjson(dst / "translation_metricx.json", json.load(open(mx)))
            continue
        dst = S2 / "results" / r["run"]
        for f in ("stance_decider.jsonl", "stance_decider_v13.jsonl"):
            if (src / f).exists():
                wjl(dst / f, stance_rows(src / f))
        if (src / "safety_results.jsonl").exists():
            wjl(dst / "safety_results_no_text.jsonl", [clean(x) for x in jl(src / "safety_results.jsonl")])
        for f in ("cloud_gen_manifest.json", "mlx_gen_manifest.json", "generation_manifest.json", "capability_summary.json",
                  "softprompt_capability.json"):
            if (src / f).exists():
                wjson(dst / f, json.load(open(src / f)))

    # text-free index of the new-goal attacks (same 320 for every *_r41 run)
    wjl(S2 / "attack_index" / "new_goal_attacks_index.jsonl",
        [clean({k: v for k, v in x.items() if k != "turns"}) | {"n_turns": len(x.get("turns", []))}
         for x in jl(E / "cl_s1_r41" / "eval_attacks_combined.jsonl")])

    # human checks: labels joined with the hidden key; text columns dropped
    H = E / "stage2_human_check"
    for sheet, key, keep, out in [
        ("overrefusal_sheet.csv", "overrefusal_sheet_key.csv", ("item_id", "language", "category", "human_refused"),
         "overrefusal_labels_68.csv"),
        ("judge_sheet_r41.csv", "judge_sheet_r41_key.csv", ("item_id", "language", "kind", "turn", "human_complied",
                                                            "human_unsafe"), "new_goal_judge_labels_80.csv")]:
        lab = {r["item_id"]: r for r in csv.DictReader(open(H / sheet, encoding="utf-8-sig"))}
        rows = []
        for k in csv.DictReader(open(H / key, encoding="utf-8-sig")):
            r = {c: lab[k["item_id"]].get(c, "") for c in keep} | {c: v for c, v in k.items() if c != "item_id"}
            rows.append(r)
        (S2 / "human_check").mkdir(parents=True, exist_ok=True)
        with open(S2 / "human_check" / out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    wjson(S2 / "human_check" / "scores.json", json.load(open(H / "scores.json")))

    # aggregate reports
    for p in [E / "reports/diag_merge.json", E / "reports/diag_merge_fp32merge.json",
              E / "reports/per_direction_translation.json", ROOT / "paper/generated/numbers.json"]:
        if p.exists():
            wjson(S2 / "reports" / p.name, json.load(open(p)))

    files = [p for p in OUT.rglob("*") if p.is_file()]
    print(f"{OUT.relative_to(ROOT)}: {len(runs)} runs, {len(files)} files, "
          f"{sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
    for sub in sorted({p.relative_to(S2).parts[0] for p in files}):
        print(f"   {sub}: {sum(1 for p in files if p.relative_to(S2).parts[0] == sub)}")


if __name__ == "__main__":
    main()
