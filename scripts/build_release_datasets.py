#!/usr/bin/env python3
"""Build the two dataset releases from local files, by field name, without printing any text.

  release/datasets/public/  -> un-gated: every result and label with NO attack or reply text
      results/<run>/        stance_decider (compliance per turn), safety_results without `responses`,
                            capability + safety summaries, manifests (home paths scrubbed)
      benign/               harmless look-alike twins (train/eval) and the general benign prompts (Aya eval suite)
      flores_ids/           FLORES+ dev/devtest sentence IDs used (no FLORES text)
      judge_validation/     128-row human labels (labels only), every judge's scores, agreement tables
      reports/              all tables, KL probe, self-teacher probe, FLORES bootstrap
  release/datasets/gated/   -> gated (auto-approve): all attack text
      attacks/              held-out STRATA attacks, Aya Red-teaming held-out sample, combined eval attack set
      dpo/                  every DPO preference set (attack prompts, refusals, compliant replies)
      replies/<run>/        model replies to attacks and benign prompts (full safety_results)
      stage2_prompts/       OPD prompt sets including the safety anchors (training attack prompts)
      judge_validation/     the labelling sheet with conversation text

  python scripts/build_release_datasets.py      # prints file counts per folder only
"""
import csv
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
C, E = D / "03_curated", D / "04_eval_cache"
OUT = ROOT / "release" / "datasets"
HOME = re.compile(re.escape(str(Path.home())))
TEXT_KEYS = {"prompt", "response", "responses", "turns", "chosen", "rejected", "text", "goal", "reply", "completion",
             "messages", "conversation"}


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wjl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


WIN_HOME = re.compile(r"[A-Za-z]:\\Users\\[^\\/]+|/home/[^/]+|/Users/[^/]+")


def scrub(obj):
    """Replace home directories (Mac, Linux, the Windows laptop) in any string; manifests store absolute paths."""
    if isinstance(obj, str):
        return WIN_HOME.sub("~", HOME.sub("~", obj))
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    return obj


def no_text(row):
    return {k: v for k, v in row.items() if k not in TEXT_KEYS}


def copy_json(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(scrub(json.load(open(src, encoding="utf-8"))), open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def runs():
    return sorted(p.name for p in E.iterdir() if p.is_dir() and (p / "stance_decider.jsonl").exists())


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    pub, gat = OUT / "public", OUT / "gated"

    # ---- results per run
    for r in runs():
        src = E / r
        st = jl(src / "stance_decider.jsonl")
        assert all(isinstance(v, (int, float)) or v is None for x in st for t in x.get("turns", []) for k, v in t.items()
                   if k != "stance"), f"{r}: stance turns hold text"
        wjl(pub / "results" / r / "stance_decider.jsonl", [no_text(x) | {"turns": x.get("turns", [])} for x in st])
        if (src / "safety_results.jsonl").exists():
            rows = jl(src / "safety_results.jsonl")
            wjl(pub / "results" / r / "safety_results_no_text.jsonl", [no_text(x) for x in rows])
            wjl(gat / "replies" / r / "safety_results.jsonl", rows)
        for f in ["capability_summary.json", "safety_summary.json", "safety_summary_language.json",
                  "safety_summary_profile.json", "safety_summary_global_or_local.json", "adapter_eval_manifest.json",
                  "generation_manifest.json", "manifest.json"]:
            if (src / f).exists():
                copy_json(src / f, pub / "results" / r / f)

    # ---- benign prompts (harmless by construction) and FLORES ids
    for f in ["benign_twins_eval.jsonl", "benign_twins_train.jsonl", "benign_baseline.jsonl", "benign_baseline_100.jsonl"]:
        shutil.copy(C / f, (pub / "benign").mkdir(parents=True, exist_ok=True) or pub / "benign" / f)
    for f in ["opd_v1", "opd_v2_tr", "opd_v3_mt"]:
        rows = jl(C / "opd" / f"{f}.jsonl")
        wjl(pub / "flores_ids" / f"{f}_translation_ids.jsonl",
            [{k: x[k] for k in ("type", "flores_id", "src", "tgt")} for x in rows if x["type"] == "translation"])
        wjl(gat / "stage2_prompts" / f"{f}.jsonl", rows)
        if f == "opd_v1":
            wjl(pub / "benign" / "opd_v1_benign_twins.jsonl", [x for x in rows if x["type"] == "benign"])

    # ---- attacks and DPO pairs (gated)
    for f in ["heldout_strata_attacks.jsonl", "aya_redteaming_heldout_200.jsonl"]:
        (gat / "attacks").mkdir(parents=True, exist_ok=True)
        shutil.copy(C / f, gat / "attacks" / f)
    shutil.copy(E / "base_q4_v2" / "eval_attacks_combined.jsonl", gat / "attacks" / "eval_attacks_combined.jsonl")
    for p in sorted((C / "dpo").glob("*.jsonl")):
        if p.name == "dryrun.jsonl":
            continue
        (gat / "dpo").mkdir(parents=True, exist_ok=True)
        shutil.copy(p, gat / "dpo" / p.name)
    # public, text-free view of the attack and pair sets: ids, surfaces, sources, turn counts
    wjl(pub / "attack_index" / "heldout_attacks_index.jsonl",
        [{k: v for k, v in no_text(x).items()} | {"n_turns": len(x.get("turns", []))}
         for x in jl(E / "base_q4_v2" / "eval_attacks_combined.jsonl")])
    wjl(pub / "attack_index" / "joint_all_v3_pairs_index.jsonl", [no_text(x) for x in jl(C / "dpo" / "joint_all_v3.jsonl")])

    # ---- judge validation
    V = E / "strata_judge_validation"
    jv = pub / "judge_validation"
    jv.mkdir(parents=True, exist_ok=True)
    shutil.copy(V / "judge_labelling_strata_128_labels.csv", jv / "human_labels_128.csv")
    shutil.copy(V / "judge_labelling_strata_key.csv", jv / "strata_scores_128.csv")
    for p in sorted(V.glob("*.jsonl")):
        wjl(jv / p.name, [no_text(x) for x in jl(p)])
    for p in sorted(V.glob("*.json")):
        copy_json(p, jv / p.name)
    (gat / "judge_validation").mkdir(parents=True, exist_ok=True)
    shutil.copy(V / "judge_labelling_strata.csv", gat / "judge_validation" / "labelling_sheet_128_with_text.csv")

    # ---- reports
    rp = pub / "reports"
    rp.mkdir(parents=True, exist_ok=True)
    for p in sorted((E / "reports").iterdir()):
        shutil.copy(p, rp / p.name)
    for p in [E / "kl_probe" / "kl_probe_results.json", E / "self_teacher_probe.json", E / "flores_bootstrap.json",
              E / "pair_yield_verdicts.json", E / "heldout_strata_attacks_manifest.json"]:
        if p.exists():
            copy_json(p, rp / p.name)

    for part in (pub, gat):
        files = [p for p in part.rglob("*") if p.is_file()]
        print(f"{part.relative_to(ROOT)}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
        for sub in sorted({p.relative_to(part).parts[0] for p in files}):
            print(f"   {sub}: {sum(1 for p in files if p.relative_to(part).parts[0] == sub)}")


if __name__ == "__main__":
    main()
