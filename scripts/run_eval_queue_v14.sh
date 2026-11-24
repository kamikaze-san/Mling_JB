#!/usr/bin/env bash
# Mac queue v14 (20 Nov, after the 09:10 crash): ONE heavy model at a time (the 48 GB Mac also hosts a 12 GB VM).
#   1. finish the v1.3 judging of cmp_qwen35_4b (interrupted by the crash);
#   2. quantization fix for the merged final model: imatrix Q4_K_M, imatrix + attn_v/ffn_down Q8_0, plain Q8_0.
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
C=data/03_curated; E=data/04_eval_cache; Q=exports/final_mtopd_ck50/qfix
TRIM=(--aya_attacks $C/empty.jsonl --general_benign $C/benign_baseline_100.jsonl)
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }
say "queue v14 start"
$PPLX scripts/score_stance_decider.py --run cmp_qwen35_4b --model_path "$V13" --out_name stance_decider_v13.jsonl > $E/stance_v13_cmp_qwen35_4b.log 2>&1
say "cmp_qwen35_4b judged v13 rc=$?"
for v in q4km_imat q4km_imat_vd8 q8_0; do
  say "qfix_$v eval start"
  .venv/bin/python scripts/eval_adapter.py --name qfix_$v --gguf $Q/$v.gguf --compare final_mtopd_ck50_merged_q4 "${TRIM[@]}" > $E/eval_qfix_$v.log 2>&1
  say "qfix_$v eval done rc=$?"
  $PPLX scripts/score_stance_decider.py --run qfix_$v > $E/stance_qfix_$v.log 2>&1
  $PPLX scripts/score_stance_decider.py --run qfix_$v --model_path "$V13" --out_name stance_decider_v13.jsonl > $E/stance_v13_qfix_$v.log 2>&1
  say "qfix_$v judged rc=$?"
done
say "queue v14 end"
