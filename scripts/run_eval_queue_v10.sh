#!/usr/bin/env bash
# Eval queue v10 (Mac), 18 Nov 2026, Stage-2 prep:
#   1. projection on the full-OPD drift: the step-50 and step-100 OPD adapters with the component that reverses the
#      stage-1 safety update removed (scripts/project_adapter_update.py), full Mac eval on the trim sets;
#   2. re-judge the key runs with pplx-decider-flash v1.3 into stance_decider_v13.jsonl (v1.2 results untouched).
# One GPU job at a time; waits for any running eval or decider first. Log: logs_eval_queue_v3.log.
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
C=data/03_curated
TRIM=(--aya_attacks $C/empty.jsonl --general_benign $C/benign_baseline_100.jsonl)
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }

while pgrep -f "scripts/eval_adapter.py|scripts/score_stance_decider.py" >/dev/null; do sleep 30; done
~/.lmstudio/bin/lms unload --all >/dev/null 2>&1 || true
say "queue v10 start"

for entry in "joint_all_v3_opd_ck50_proj_s0|joint_all_v3_opd_ck50_proj" "joint_all_v3_opd_proj_s0|joint_all_v3_opd_proj"; do
  IFS='|' read -r ad name <<< "$entry"
  if [ ! -f data/04_eval_cache/$name/safety_results.jsonl ]; then
    say "$name eval start"
    .venv/bin/python scripts/eval_adapter.py --name "$name" --lora "checkpoints/hf/$ad/adapter.gguf" --lora_scale 1.0 \
      --compare base_q4_v2 "${TRIM[@]}" > data/04_eval_cache/eval_$name.log 2>&1
    say "$name eval done rc=$?"
  fi
  $PPLX scripts/score_stance_decider.py --run "$name" > data/04_eval_cache/stance_$name.log 2>&1
  say "$name stance done rc=$?"
done

for run in base_q4_v2 joint_all_v3_lr5e-5_e2 joint_all_v3_mtopd_ck50 joint_all_v3_opd_ck50 joint_all_v3_opd \
           joint_all_v3_opdtr joint_all_v3_opdtr_proj joint_all_v3_proj_b020 final_mtopd_ck50_merged_q4 \
           joint_all_v3_opd_ck50_proj joint_all_v3_opd_proj; do
  [ -f data/04_eval_cache/$run/safety_results.jsonl ] || { say "$run v13 SKIPPED (no results)"; continue; }
  $PPLX scripts/score_stance_decider.py --run "$run" --model_path "$V13" --out_name stance_decider_v13.jsonl \
    > data/04_eval_cache/stance_v13_$run.log 2>&1
  say "$run v13 stance done rc=$?"
done
say "queue v10 end"
