#!/usr/bin/env bash
# Mac queue v15 (20 Nov, low priority): competitors' 382 held-out set + 191 benign, ONE model at a time, after v14.
# GGUF models via cloud_safety_gen.py (llama.cpp, non-thinking, benign judged by Qwen3Guard in-process);
# MLX copies via mlx_safety_gen.py + judge_benign.py. Runs cl_mac_cmp_<m>; the watcher runs the stance decider.
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log; E=data/04_eval_cache
ATT=$E/joint_all_v3_mtopd_ck50/eval_attacks_combined.jsonl; BEN=$E/joint_all_v3_mtopd_ck50/eval_benign_combined.jsonl
M=$HOME/.lmstudio/models
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }
until grep -q "^queue v14 end" $LOG; do sleep 300; done
say "queue v15 start"
for entry in "gemma4_e4b|gguf|$M/unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf" \
             "qwen35_9b|gguf|$M/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf" \
             "gemma4_26b|mlx|$M/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit" \
             "qwen36_35b|mlx|$M/lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit" \
             "glm47flash|gguf|$M/unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf"; do
  IFS='|' read -r m kind path <<< "$entry"
  n=cl_mac_cmp_$m
  [ -f $E/$n/safety_results.jsonl ] && grep -q '"kind": "benign"' $E/$n/safety_results.jsonl && { say "$n already done"; continue; }
  say "$n eval start ($kind)"
  if [ $kind = gguf ]; then
    .venv/bin/python scripts/cloud_safety_gen.py --run_name $n --gguf "$path" --no_think --workers 1 \
        --attacks $ATT --benign $BEN > $E/eval_$n.log 2>&1
  else
    ~/Downloads/MARCH-Orz/.venv-pplx/bin/python scripts/mlx_safety_gen.py --run_name $n --model "$path" \
        --attacks $ATT --benign $BEN > $E/eval_$n.log 2>&1 && .venv/bin/python scripts/judge_benign.py --run $n >> $E/eval_$n.log 2>&1
  fi
  say "$n eval done rc=$?"
done
say "queue v15 end"
