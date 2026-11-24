#!/usr/bin/env bash
# Runs the adaptive re-attack (MTMM/run_reattack.sh) on base, then on the final model, after eval queue v10 is done,
# so only one GPU job runs at a time. Log lines go to Multilingual_JB/logs_eval_queue_v3.log.
cd "$(dirname "$0")/.."
LOG=$PWD/logs_eval_queue_v3.log
say() { echo "$* $(date '+%a %H:%M')" >> "$LOG"; }
while pgrep -f "run_eval_queue_v10.sh" >/dev/null; do sleep 60; done
while pgrep -f "scripts/eval_adapter.py|scripts/score_stance_decider.py" >/dev/null; do sleep 30; done
for which in base final; do
  say "reattack $which start"
  ( cd ../MTMM && ./run_reattack.sh $which ); say "reattack $which done rc=$?"
done
~/.lmstudio/bin/lms unload --all >/dev/null 2>&1 || true
say "reattack end"
