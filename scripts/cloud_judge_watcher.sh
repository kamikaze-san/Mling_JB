#!/usr/bin/env bash
# Mac: every 10 min pull finished cloud runs and judge new safety runs with the stance decider (v1.2; v1.3 too for
# runs listed in data/04_eval_cache/judge_v13.txt). One judge at a time; a .judging lock per run.
cd "$(dirname "$0")/.."
trap 'pkill -P $$ 2>/dev/null' EXIT INT TERM   # never leave a decider holding GPU memory behind
E=data/04_eval_cache
PPLX=~/Downloads/MARCH-Orz/.venv-pplx/bin/python
V13=~/Downloads/decision-models/pplx-flash-v1.3-mlx/4bit-g64
LOG=logs_cloud_judge.log
say() { echo "$* $(date '+%a %H:%M')" >> $LOG; }
say "watcher start"
while true; do
  .venv/bin/python scripts/pull_cloud_runs.py >> $LOG 2>&1
  for d in $E/cl_*; do
    n=$(basename "$d")
    [ -f "$d/safety_results.jsonl" ] || continue
    [ -f "$d/stance_decider.jsonl" ] && [ ! -f "$d/.judging" ] && continue
    [ -f "$d/.judging" ] && continue
    touch "$d/.judging"
    say "$n judge start"
    $PPLX scripts/score_stance_decider.py --run "$n" > $E/stance_$n.log 2>&1; rc=$?
    if grep -qx "$n" $E/judge_v13.txt 2>/dev/null; then
      $PPLX scripts/score_stance_decider.py --run "$n" --model_path "$V13" --out_name stance_decider_v13.jsonl > $E/stance_v13_$n.log 2>&1
    fi
    rm -f "$d/.judging"
    say "$n judged rc=$rc"
  done
  sleep 600
done
