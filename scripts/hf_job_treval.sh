#!/usr/bin/env bash
# scripts/hf_job_treval.sh — broad translation eval (scripts/eval_translation_vllm.py) for several models in ONE HF job.
#   --run "name|hf_model_id|adapter"   repeatable; adapter = a path in the PRIVATE adapter repo, or "-" for none
#   --merge_teacher "name"             (optional) nothing; teachers with a GRPO LoRA are evaluated as model + adapter
# Each run is generated in its own process (frees the GPU), then all are scored (chrF++ + COMET) and
# data/04_eval_cache/<name>/translation_broad*.json(l) are uploaded to <DATASET_REPO>/runs/<name>/ (hypotheses + scores
# only; no source or reference text).
#
#   ./scripts/hf_job_treval.sh --flavor l40sx1 --timeout 2h --detach \
#       --run "tr_base|CohereLabs/tiny-aya-global|-" --run "tr_s1|CohereLabs/tiny-aya-global|joint_all_v3_lr5e-5_e2_s0"
#   PRINT_CMD=1 ./scripts/hf_job_treval.sh ...    # print the container script, submit nothing
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FLAVOR="l40sx1"; TIMEOUT="2h"; DETACH=false; JOB="treval"; N=500
IMAGE="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"
DATASET_REPO="kamikaze-san/mjb-dpo-private"
ADAPTER_REPO="kamikaze-san/mjb-adapters-private"
RUNS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --run) RUNS+=("$2"); shift 2 ;;
    --flavor) FLAVOR="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --job) JOB="$2"; shift 2 ;;
    --n_per_dir) N="$2"; shift 2 ;;
    --detach) DETACH=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
[[ ${#RUNS[@]} -gt 0 ]] || { echo "at least one --run"; exit 1; }
HF_BIN="$ROOT_DIR/.venv/bin/hf"; [[ -x "$HF_BIN" ]] || HF_BIN="hf"
STORED_TOKEN="$(env -u HF_TOKEN "$ROOT_DIR/.venv/bin/python" -c 'from huggingface_hub import get_token; print(get_token() or "")' 2>/dev/null | tail -1)"
[[ -n "$STORED_TOKEN" ]] && export HF_TOKEN="$STORED_TOKEN"
[[ -n "${HF_TOKEN:-}" ]] || { echo "Error: no Hugging Face token"; exit 1; }

echo "=== Checking repos and adapters before paying for a GPU ==="
"$ROOT_DIR/.venv/bin/python" - "$DATASET_REPO" "$ADAPTER_REPO" "${RUNS[@]}" <<'PY' || exit 1
import sys
from huggingface_hub import HfApi
ds, ad, *runs = sys.argv[1:]
api = HfApi()
for repo, t in ((ds, "dataset"), (ad, "model")):
    if not api.repo_info(repo, repo_type=t).private:
        sys.exit(f"REFUSING: {repo} is not private")
files = set(api.list_repo_files(ad))
for r in runs:
    name, model, adp = r.split("|")
    api.model_info(model)
    if adp != "-" and f"{adp}/adapter_model.safetensors" not in files:
        sys.exit(f"Missing adapter {ad}/{adp}")
    print("ok:", name, model, adp)
PY

STAGING_DIR="$(mktemp -d /tmp/mjb_treval_XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT
mkdir -p "$STAGING_DIR/scripts" "$STAGING_DIR/src"
cp "$ROOT_DIR/scripts/eval_translation_vllm.py" "$STAGING_DIR/scripts/"
cp -r "$ROOT_DIR/src"/* "$STAGING_DIR/src/"
RUNS_STR="$(printf '%q ' "${RUNS[@]}")"
NAMES="$(for r in "${RUNS[@]}"; do echo -n "${r%%|*},"; done)"; NAMES="${NAMES%,}"

CONTAINER_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /app && cp -r /workspace/* /app/ && cd /app
(apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc g++ libc6-dev > /dev/null) || { echo "FATAL: gcc install failed"; exit 2; }
export CC=gcc CXX=g++
# runtime image has no nvcc: skip JIT-compiled FlashInfer sampling and DeepGEMM (greedy decoding needs neither)
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
pip install --no-cache-dir vllm==0.33.0 sacrebleu==2.6.0 peft pandas pyarrow datasets > /tmp/pip.log 2>&1 || { tail -30 /tmp/pip.log; exit 2; }
# COMET pins huggingface_hub<1.0 while vLLM needs >=1.31: separate venv for scoring (reuses the system torch)
python3 -m venv /opt/cometenv
/opt/cometenv/bin/pip install --no-cache-dir unbabel-comet==2.2.7 sacrebleu==2.6.0 'numpy<2' 'setuptools<81' >> /tmp/pip.log 2>&1 || { tail -30 /tmp/pip.log; exit 2; }
python3 -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "FATAL: no CUDA device"; exit 3; }
for spec in ${RUNS_STR}; do
  IFS='|' read -r name model adp <<< "\$spec"
  LORA=""
  if [ "\$adp" != "-" ]; then
    python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('${ADAPTER_REPO}', repo_type='model', allow_patterns=['\$adp/adapter_*', '\$adp/*.json'], local_dir='adapters', token=os.environ.get('HF_TOKEN'))"
    python3 -c "
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained('\$model', dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, 'adapters/\$adp').merge_and_unload()
m.save_pretrained('merged/\$name'); AutoTokenizer.from_pretrained('\$model').save_pretrained('merged/\$name')
print('merged', '\$name')"
    model="merged/\$name"
  fi
  echo "=== [HF Job] gen \$name (\$model \$adp) ==="
  python3 scripts/eval_translation_vllm.py gen --name "\$name" --model "\$model" \$LORA --n_per_dir ${N} || echo "WARN: gen failed for \$name"
done
echo "=== [HF Job] score ==="
/opt/cometenv/bin/python scripts/eval_translation_vllm.py score --names "${NAMES}" --n_per_dir ${N} || echo "WARN: scoring failed (hypotheses still uploaded)"
python3 - <<'PYUP'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN"))
for name in "${NAMES}".split(","):
    d = f"data/04_eval_cache/{name}"
    if os.path.isdir(d):
        api.upload_folder(repo_id="${DATASET_REPO}", folder_path=d, path_in_repo=f"runs/{name}", repo_type="dataset",
                          allow_patterns=["translation_broad*"])
        print("uploaded", name)
PYUP
echo "=== [HF Job] Done ==="
EOF
)
if [[ "${PRINT_CMD:-0}" == 1 ]]; then echo "$CONTAINER_CMD"; exit 0; fi
RUN_ARGS=(jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN --name "$JOB" -v "$STAGING_DIR:/workspace:ro")
[[ "$DETACH" == true ]] && RUN_ARGS+=(--detach)
RUN_ARGS+=("$IMAGE" bash -c "$CONTAINER_CMD")
echo "=== Submitting HF Job ($JOB: ${NAMES} on ${FLAVOR}) ==="
"$HF_BIN" "${RUN_ARGS[@]}"
