#!/usr/bin/env bash
# Cancel each cloud MoE competitor eval once its trim (382) run is uploaded; its r41 replay moves to the Mac.
cd "$(dirname "$0")/.."
export HF_TOKEN="$(env -u HF_TOKEN .venv/bin/python -c 'from huggingface_hub import get_token; print(get_token())')"
LEFT="6affa178efaf5e14f4b25a1b:cl_cmp_glm47flash 6affa180efaf5e14f4b25a30:cl_cmp_gemma4_26b 6affa186efaf5e14f4b25a3b:cl_cmp_qwen36_35b"
while [ -n "$LEFT" ]; do
  NEXT=""
  for pair in $LEFT; do
    id=${pair%%:*}; n=${pair##*:}
    st=$(.venv/bin/python -c "from huggingface_hub import HfApi; print(HfApi().inspect_job(job_id='$id').status.stage)" 2>/dev/null)
    if [ "$st" != RUNNING ] && [ "$st" != SCHEDULING ]; then echo "=== $(date '+%a %H:%M') $n job ended: $st" >> logs_stage2_launch.log; continue; fi
    if perl -e 'alarm 90; exec @ARGV' .venv/bin/hf jobs logs kamikaze-san/$id 2>/dev/null | grep -q "^uploaded $n\$"; then
      .venv/bin/hf jobs cancel kamikaze-san/$id >/dev/null 2>&1
      echo "=== $(date '+%a %H:%M') cancelled $n after trim upload (r41 moves to Mac)" >> logs_stage2_launch.log
      continue
    fi
    NEXT="$NEXT $pair"
  done
  LEFT="$NEXT"
  [ -n "$LEFT" ] && sleep 300
done
