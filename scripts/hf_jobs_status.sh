#!/usr/bin/env bash
# Status + last progress lines of every job id in logs_stage2_launch.log (numbers only: trainers never print text).
cd "$(dirname "$0")/.."
export HF_TOKEN="$(env -u HF_TOKEN .venv/bin/python -c 'from huggingface_hub import get_token; print(get_token())')"
for id in $(grep -oE "^id=[0-9a-f]+" logs_stage2_launch.log | cut -d= -f2 | awk '!s[$0]++'); do
  st=$(.venv/bin/python -c "
from huggingface_hub import HfApi
j = HfApi().inspect_job(job_id='$id')
print(j.status.stage, j.labels.get('name','') if j.labels else '', (j.flavor or ''))" 2>/dev/null)
  last=$(perl -e 'alarm 90; exec @ARGV' .venv/bin/hf jobs logs kamikaze-san/$id 2>/dev/null | grep -E "^\[(grpo|opd|cloud_gen|tr)\]|FAILED|Error|Traceback|=== \[HF Job\]|OutOfMemory|uploaded|\[mem\]" | tail -${N:-1} | cut -c1-230)
  echo "$id | $st"; [ -n "$last" ] && echo "$last" | sed 's/^/    /'
done
