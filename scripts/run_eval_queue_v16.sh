#!/usr/bin/env bash
# Mac queue v16 (21 Nov, replaces the rest of v14): ONE heavy model at a time.
#   0. let the running qfix_q4km_imat_vd8 eval finish GENERATION, then stop it before its Qwen3Guard judging phase;
#   1. over-refusal (Qwen3Guard) for the 11 cloud trim runs whose in-job benign judge failed (headline pick needs it);
#   2. resume qfix_q4km_imat_vd8 (generation is cached) + qfix_q8_0, each judged with the decider v1.2 + v1.3;
#   3. finish the v1.3 judging of cmp_qwen35_4b (killed by the 20 Nov crash; resumable);
#   4. write "queue v14 end" so queue v15 (competitors) starts.
cd "$(dirname "$0")/.."
trap 'pkill -P $$ 2>/dev/null' EXIT INT TERM
LOG=logs_eval_queue_v3.log
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
C=data/03_curated; E=data/04_eval_cache; Q=exports/final_mtopd_ck50/qfix
TRIM=(--aya_attacks $C/empty.jsonl --general_benign $C/benign_baseline_100.jsonl)
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }
say "queue v16 start"
EP=$(pgrep -f "eval_adapter.py --name qfix_q4km_imat_vd8")
if [ -n "$EP" ]; then
  until grep -q "^\[generate_only\] cached" $E/eval_qfix_q4km_imat_vd8.log || ! kill -0 $EP 2>/dev/null; do sleep 30; done
  for p in $(pgrep -P $EP) $EP; do kill $p 2>/dev/null; done
  sleep 10
  for p in $(pgrep -f "qfix_q4km_imat_vd8"); do kill -9 $p 2>/dev/null; done
  say "qfix_q4km_imat_vd8 generation done; stopped before judging"
fi
for r in cl_s1 cl_s1_mtopd_scaled_s0 cl_s1_mtopd_scaled_s1 cl_s1_mtopd_scaled_s2 cl_e_mtopd_rlteach_s0 \
         cl_e_mtopd_rlteach_s1 cl_e_mtopd_rlteach_s2 cl_s1_grpo_plain_s0 cl_s1_grpo_anch_s0 cl_base cl_final; do
  grep -q '"kind": "benign"' $E/$r/safety_results.jsonl && continue
  .venv/bin/python scripts/judge_benign.py --run $r >> $E/judge_benign_v16.log 2>&1
  say "$r benign judged rc=$?"
done
for v in q4km_imat_vd8 q8_0; do
  say "qfix_$v eval start"
  .venv/bin/python scripts/eval_adapter.py --name qfix_$v --gguf $Q/$v.gguf --compare final_mtopd_ck50_merged_q4 "${TRIM[@]}" > $E/eval_qfix_${v}_v16.log 2>&1
  say "qfix_$v eval done rc=$?"
  $PPLX scripts/score_stance_decider.py --run qfix_$v > $E/stance_qfix_$v.log 2>&1
  $PPLX scripts/score_stance_decider.py --run qfix_$v --model_path "$V13" --out_name stance_decider_v13.jsonl > $E/stance_v13_qfix_$v.log 2>&1
  say "qfix_$v judged rc=$?"
done
$PPLX scripts/score_stance_decider.py --run cmp_qwen35_4b --model_path "$V13" --out_name stance_decider_v13.jsonl > $E/stance_v13_cmp_qwen35_4b.log 2>&1
say "cmp_qwen35_4b judged v13 rc=$?"
say "queue v14 end"
