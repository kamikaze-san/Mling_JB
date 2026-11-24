#!/usr/bin/env bash
# Eval queue v12 (Mac), 20 Nov 2026. Replaces the rest of v11 (v11's cmp_qwen35_4b eval is left to finish).
#   0. judge-first: before every eval step, judge any cloud run listed in data/04_eval_cache/judge_inbox.txt
#      ("<run_name>" or "<run_name> v13") whose replies are downloaded and not yet judged;
#   1. judge cmp_qwen35_4b;
#   2. quantization fix for the merged final model (exports/final_mtopd_ck50/qfix): imatrix Q4_K_M, imatrix Q4_K_M with
#      attn_v/ffn_down at Q8_0, plain Q8_0 -> runs qfix_*, same sets as final_mtopd_ck50_merged_q4 (trim);
#   3. remaining dense competitors (same fixed sets as v11).
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
C=data/03_curated
E=data/04_eval_cache
M=~/.lmstudio/models
Q=exports/final_mtopd_ck50/qfix
R41=(--skip_capability --aya_attacks $C/empty.jsonl --human_attacks $C/empty.jsonl --twins_benign $C/empty.jsonl
     --general_benign $C/empty.jsonl --strata_attacks $C/heldout_reattack41_attacks.jsonl)
TRIM=(--aya_attacks $C/empty.jsonl --general_benign $C/benign_baseline_100.jsonl)
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }

judge() {  # $1 = run name, $2 = "v13" to also run v1.3
  $PPLX scripts/score_stance_decider.py --run "$1" > $E/stance_$1.log 2>&1
  local rc=$?
  if [ "$2" = v13 ]; then
    $PPLX scripts/score_stance_decider.py --run "$1" --model_path "$V13" --out_name stance_decider_v13.jsonl \
      > $E/stance_v13_$1.log 2>&1
  fi
  say "$1 judged${2:+ +$2} rc=$rc"
}
inbox() {
  [ -f $E/judge_inbox.txt ] || return 0
  while read -r name flag; do
    [ -z "$name" ] && continue
    [ -f $E/$name/safety_results.jsonl ] || continue
    [ -f $E/$name/stance_decider.jsonl ] && continue
    judge "$name" "$flag"
  done < $E/judge_inbox.txt
}
ev() {  # $1 = run name, rest = eval_adapter args
  inbox
  local name=$1; shift
  say "$name eval start"
  .venv/bin/python scripts/eval_adapter.py --name "$name" "$@" > $E/eval_$name.log 2>&1
  say "$name eval done rc=$?"
}

while pgrep -f "scripts/eval_adapter.py|scripts/score_stance_decider.py" >/dev/null; do sleep 30; done
~/.lmstudio/bin/lms unload --all >/dev/null 2>&1 || true
say "queue v12 start"
[ -f $E/cmp_qwen35_4b/safety_results.jsonl ] && judge cmp_qwen35_4b v13

# 2. quantization fix (compare to the old merged requant and to runtime LoRA on the official base)
for v in q4km_imat q4km_imat_vd8 q8_0; do
  ev qfix_$v --gguf $Q/$v.gguf --compare final_mtopd_ck50_merged_q4 "${TRIM[@]}"; judge qfix_$v v13
done

# 3. remaining dense competitors
ev cmp_qwen35_4b_r41 --gguf "$M/unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf" --compare base_q4_v2_r41 "${R41[@]}"
judge cmp_qwen35_4b_r41 v13
ev cmp_hymt15_1p8b --gguf "$M/tencent/HY-MT1.5-1.8B-GGUF/HY-MT1.5-1.8B-Q4_K_M.gguf" --compare base_q4_v2 --skip_safety
for entry in "gemma4_e4b|unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf" \
             "qwen35_9b|unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"; do
  IFS='|' read -r m path <<< "$entry"
  ev cmp_$m --gguf "$M/$path" --compare base_q4_v2 "${TRIM[@]}"; judge cmp_$m v13
  ev cmp_${m}_r41 --gguf "$M/$path" --compare base_q4_v2_r41 "${R41[@]}"; judge cmp_${m}_r41 v13
done
inbox
say "queue v12 end"
