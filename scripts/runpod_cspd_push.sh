#!/bin/bash
# Copy the CODE needed by scripts/runpod_cspd.sh to a RunPod pod (no data: the pod downloads its inputs from the private
# HF repos with its own HF_TOKEN).
#   bash scripts/runpod_cspd_push.sh <pod ip> <ssh port> [ssh key, default ~/.ssh/id_ed25519]
# (RunPod -> Connect -> "SSH over exposed TCP" shows the ip and port.)
set -euo pipefail
cd "$(dirname "$0")/.."
IP=${1:?pod ip}; PORT=${2:?ssh port}; KEY=${3:-$HOME/.ssh/id_ed25519}
SSH=(ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=accept-new "root@$IP")
"${SSH[@]}" "mkdir -p /workspace/cspd/mjb/scripts /workspace/cspd/mjb/src && command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null)"
rsync -rltz --no-owner --no-group --no-perms -e "ssh -p $PORT -i $KEY" --exclude __pycache__ \
  scripts/runpod_cspd.sh scripts/cspd_official_data.py scripts/train_opd.py scripts/train_softprompt.py \
  scripts/eval_softprompt_hf.py scripts/download_benchmarks.py "root@$IP:/workspace/cspd/mjb/scripts/"
rsync -rltz --no-owner --no-group --no-perms -e "ssh -p $PORT -i $KEY" --exclude __pycache__ src/ "root@$IP:/workspace/cspd/mjb/src/"
echo "pushed code to $IP:/workspace/cspd/mjb"
