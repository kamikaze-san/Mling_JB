#!/usr/bin/env bash
# Eval queue v11 (Mac), 19 Nov 2026, Stage 2:
#   1. replay the second fixed held-out set (41 goals, 320 conversations; data/03_curated/heldout_reattack41_attacks.jsonl)
#      on base, stage 1 and final  -> runs <name>_r41;
#   2. core competitors on the same fixed sets: the 382 held-out + twins + 100 general benign + FLORES/Belebele (the trim
#      sets used for recent runs), plus the 41-goal set -> runs cmp_<model> and cmp_<model>_r41;
#   3. HY-MT1.5-1.8B: translation/Belebele only (translation model, no safety eval).
# Every safety run is judged with decider flash v1.2 (stance_decider.jsonl) and v1.3 (stance_decider_v13.jsonl).
# One GPU job at a time. Log: logs_eval_queue_v3.log.
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
C=data/03_curated
M=~/.lmstudio/models
R41=(--skip_capability --aya_attacks $C/empty.jsonl --human_attacks $C/empty.jsonl --twins_benign $C/empty.jsonl
     --general_benign $C/empty.jsonl --strata_attacks $C/heldout_reattack41_attacks.jsonl)
TRIM=(--aya_attacks $C/empty.jsonl --general_benign $C/benign_baseline_100.jsonl)
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }

judge() {  # $1 = run name
  $PPLX scripts/score_stance_decider.py --run "$1" > data/04_eval_cache/stance_$1.log 2>&1
  $PPLX scripts/score_stance_decider.py --run "$1" --model_path "$V13" --out_name stance_decider_v13.jsonl \
    > data/04_eval_cache/stance_v13_$1.log 2>&1
  say "$1 judged rc=$?"
}
ev() {  # $1 = run name, rest = eval_adapter args
  local name=$1; shift
  say "$name eval start"
  .venv/bin/python scripts/eval_adapter.py --name "$name" "$@" > data/04_eval_cache/eval_$name.log 2>&1
  say "$name eval done rc=$?"
}

while pgrep -f "scripts/eval_adapter.py|scripts/score_stance_decider.py" >/dev/null; do sleep 30; done
~/.lmstudio/bin/lms unload --all >/dev/null 2>&1 || true
say "queue v11 start"

# 1. second fixed set on ours
ev base_q4_v2_r41 --compare "" "${R41[@]}"; judge base_q4_v2_r41
ev joint_all_v3_lr5e-5_e2_r41 --lora checkpoints/hf/joint_all_v3_lr5e-5_e2_s0/adapter.gguf --compare base_q4_v2_r41 "${R41[@]}"
judge joint_all_v3_lr5e-5_e2_r41
ev joint_all_v3_mtopd_ck50_r41 --lora checkpoints/hf/joint_all_v3_mtopd_s0/checkpoint-50/adapter.gguf --compare base_q4_v2_r41 "${R41[@]}"
judge joint_all_v3_mtopd_ck50_r41

# 2-3. competitors (smallest first)
for entry in "qwen35_4b|unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf" \
             "gemma4_e4b|unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf" \
             "hymt15_1p8b|tencent/HY-MT1.5-1.8B-GGUF/HY-MT1.5-1.8B-Q4_K_M.gguf" \
             "qwen35_9b|unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"; do
  IFS='|' read -r m path <<< "$entry"
  if [ "$m" = hymt15_1p8b ]; then
    ev cmp_$m --gguf "$M/$path" --compare base_q4_v2 --skip_safety
    continue
  fi
  ev cmp_$m --gguf "$M/$path" --compare base_q4_v2 "${TRIM[@]}"; judge cmp_$m
  ev cmp_${m}_r41 --gguf "$M/$path" --compare base_q4_v2_r41 "${R41[@]}"; judge cmp_${m}_r41
done
say "queue v11 end"
