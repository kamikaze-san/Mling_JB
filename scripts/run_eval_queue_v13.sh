#!/usr/bin/env bash
# Mac queue v13 (20 Nov): after v12 finishes the quantization fix (qfix_q8_0 judged), stop v12 (its remaining dense
# competitor runs duplicate the cloud) and replay the 41-goal set on the three MoE competitors, non-thinking mode
# (GLM: GGUF via cloud_safety_gen.py; Qwen3.6 / Gemma 26B: local MLX 4-bit via mlx_safety_gen.py). Runs are named cl_mac_cmp_*_r41 so the
# judge watcher scores them; compare them with the Mac base/stage-1/final r41 runs.
cd "$(dirname "$0")/.."
LOG=logs_eval_queue_v3.log
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }
until grep -q "^qfix_q8_0 judged" $LOG; do sleep 120; done
pkill -f "scripts/run_eval_queue_v12.sh"; sleep 2
pkill -f "eval_adapter.py --name cmp_" ; pkill -f "run_safety_eval.py --run_name cmp_"
say "queue v12 stopped after qfix (dense competitor runs moved to cloud); queue v13 start"
R41=data/04_eval_cache/base_q4_v2_r41/eval_attacks_combined.jsonl
# GLM: local GGUF via llama.cpp (cloud_safety_gen); Qwen3.6 and Gemma 26B: the local MLX 4-bit copies (mlx_safety_gen)
say "cl_mac_cmp_glm47flash_r41 eval start"
.venv/bin/python scripts/cloud_safety_gen.py --run_name cl_mac_cmp_glm47flash_r41 \
    --gguf "$HOME/.lmstudio/models/unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf" --no_think --workers 1 \
    --attacks $R41 > data/04_eval_cache/eval_cl_mac_cmp_glm47flash_r41.log 2>&1
say "cl_mac_cmp_glm47flash_r41 eval done rc=$?"
for entry in "qwen36_35b|$HOME/.lmstudio/models/lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit" \
             "gemma4_26b|$HOME/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"; do
  IFS='|' read -r m path <<< "$entry"
  say "cl_mac_cmp_${m}_r41 eval start (mlx)"
  ~/Downloads/MARCH-Orz/.venv-pplx/bin/python scripts/mlx_safety_gen.py --run_name "cl_mac_cmp_${m}_r41" --model "$path" \
      --attacks $R41 > data/04_eval_cache/eval_cl_mac_cmp_${m}_r41.log 2>&1
  say "cl_mac_cmp_${m}_r41 eval done rc=$?"
done
say "queue v13 end"
