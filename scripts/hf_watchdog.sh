#!/usr/bin/env bash
# Every 15 min: spend summary + stall check (stalled training jobs are cancelled after 3 unchanged checks = 45 min).
cd "$(dirname "$0")/.."
while true; do
  { echo "--- $(date '+%a %H:%M')"; env -u HF_TOKEN .venv/bin/python scripts/hf_spend.py --watch 2>&1 | grep -v Warn; } >> logs_hf_spend.log
  sleep 900
done
