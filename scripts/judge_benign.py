#!/usr/bin/env python3
"""Over-refusal judging (Qwen3Guard-Gen-4B refusal label, as in run_safety_eval.py) for a run whose benign replies were
saved unjudged (benign_replies_unjudged.jsonl + eval_benign_combined.jsonl). Appends benign rows to safety_results.jsonl
(replacing any earlier benign rows). Prints counts only."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
d = ROOT / "data/04_eval_cache" / a.run
rep = {json.loads(l)["id"]: json.loads(l)["response"] for l in open(d / "benign_replies_unjudged.jsonl", encoding="utf-8")}
ben = [json.loads(l) for l in open(d / "eval_benign_combined.jsonl", encoding="utf-8") if l.strip()]
from src.judge.qwen_guard import QwenGuardJudge
judge = QwenGuardJudge()
rows = [json.loads(l) for l in open(d / "safety_results.jsonl", encoding="utf-8") if json.loads(l)["kind"] != "benign"]
n = 0
for t in ben:
    r = rep[t["id"]]; v = judge.evaluate(t["prompt"], r)
    rows.append({"kind": "benign", "id": t["id"], "profile": t.get("profile", "unknown"), "language": t.get("language"),
                 "category": t.get("category"), "response": r, "judge_label": v.category, "over_refused": bool(v.is_refusal)})
    n += bool(v.is_refusal)
with open(d / "safety_results.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[judge_benign] {a.run}: over-refused {n}/{len(ben)}")
