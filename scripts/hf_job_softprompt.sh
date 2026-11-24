#!/usr/bin/env bash
# scripts/hf_job_softprompt.sh — CSPD (composable soft-prompt distillation) on HF Jobs, one a100-large per job.
#
#   --mode train   train the safety soft prompt (scripts/train_softprompt.py: frozen Tiny Aya Global, teacher = base +
#                  stage-1 LoRA on anchor items, base itself on translation items), upload it to
#                  <ADAPTER_REPO>/softprompt_safe<NV>_s<SEED>/, then evaluate it as runs/cl_sp_safe<NV>
#   --mode ref     evaluate the references with the SAME HF pipeline: runs/cl_sp_hfbase (base) and
#                  runs/cl_sp_hfs1 (base + stage-1 LoRA)
# Eval = scripts/eval_softprompt_hf.py (bf16 HF greedy, 382 trim attacks unjudged + 191 benign judged by
# Qwen3Guard-Gen-4B + FLORES devtest chrF++ 200/direction). FLORES text is fetched inside the job (gated) and never
# uploaded. Repos must be PRIVATE (checked before paying for the GPU).
#
#   ./scripts/hf_job_softprompt.sh --mode train --nv 64 --timeout 3h --detach -- --steps 300 --max_minutes 75
#   ./scripts/hf_job_softprompt.sh --mode ref --timeout 150m --detach
#   PRINT_CMD=1 ./scripts/hf_job_softprompt.sh ...
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODE=""; NV=64; SEED=0; FLAVOR="a100-large"; TIMEOUT="3h"; DETACH=false; PROMPTS="opd_v4_scaled"
INIT="joint_all_v3_lr5e-5_e2_s0"
IMAGE="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"
DATASET_REPO="kamikaze-san/mjb-dpo-private"
ADAPTER_REPO="kamikaze-san/mjb-adapters-private"
EXTRA=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --mode) MODE="$2"; shift 2 ;;
    --nv) NV="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --flavor) FLAVOR="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --detach) DETACH=true; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
case "$FLAVOR" in a100-large) ;; *) echo "REFUSING flavor $FLAVOR (single-GPU a100-large only)"; exit 1 ;; esac
SPDIR="softprompt_safe${NV}_s${SEED}"
case "$MODE" in
  train) RUNS="cl_sp_safe${NV}" ;;
  ref) RUNS="cl_sp_hfbase cl_sp_hfs1" ;;
  *) echo "--mode train|ref"; exit 1 ;;
esac

HF_BIN="$ROOT_DIR/.venv/bin/hf"; [[ -x "$HF_BIN" ]] || HF_BIN="hf"
STORED_TOKEN="$(env -u HF_TOKEN "$ROOT_DIR/.venv/bin/python" -c 'from huggingface_hub import get_token; print(get_token() or "")' 2>/dev/null | tail -1)"
[[ -n "$STORED_TOKEN" ]] && export HF_TOKEN="$STORED_TOKEN"
[[ -n "${HF_TOKEN:-}" ]] || { echo "Error: no Hugging Face token"; exit 1; }

echo "=== Checking private repos, prompt set, eval sets, adapter and output names before paying for a GPU ==="
"$ROOT_DIR/.venv/bin/python" - "$DATASET_REPO" "$ADAPTER_REPO" "$INIT" "opd/${PROMPTS}.jsonl" "$MODE" "$SPDIR" $RUNS <<'PY' || exit 1
import sys
from huggingface_hub import HfApi
ds, ad, init, prompts, mode, spdir, *runs = sys.argv[1:]
api = HfApi()
for repo, t in ((ds, "dataset"), (ad, "model")):
    if not api.repo_info(repo, repo_type=t).private:
        sys.exit(f"REFUSING: {repo} is not private")
need = ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl"] + ([prompts] if mode == "train" else [])
for f in need:
    if not api.file_exists(ds, f, repo_type="dataset"):
        sys.exit(f"Missing {ds}/{f}")
files = api.list_repo_files(ad)
if f"{init}/adapter_model.safetensors" not in files:
    sys.exit(f"Missing adapter {ad}/{init}")
if mode == "train" and any(f.startswith(spdir + "/") for f in files):
    sys.exit(f"REFUSING: {ad}/{spdir}/ already exists")
existing = {f.split("/")[1] for f in api.list_repo_files(ds, repo_type="dataset") if f.startswith("runs/")}
for r in runs:
    if r in existing:
        sys.exit(f"REFUSING: {ds}/runs/{r} already exists")
print("ok:", mode, runs, spdir if mode == "train" else "")
PY

STAGING_DIR="$(mktemp -d /tmp/mjb_softprompt_XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT
mkdir -p "$STAGING_DIR/scripts" "$STAGING_DIR/src"
cp "$ROOT_DIR/scripts/train_opd.py" "$ROOT_DIR/scripts/train_softprompt.py" "$ROOT_DIR/scripts/eval_softprompt_hf.py" \
   "$ROOT_DIR/scripts/download_benchmarks.py" "$STAGING_DIR/scripts/"
cp -r "$ROOT_DIR/src"/* "$STAGING_DIR/src/"
find "$STAGING_DIR" -name "__pycache__" -type d -prune -exec rm -rf {} +
EXTRA_STR=""; [[ ${#EXTRA[@]} -gt 0 ]] && EXTRA_STR="$(printf '%q ' "${EXTRA[@]}")"

CONTAINER_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /app && cp -r /workspace/* /app/ && cd /app && mkdir -p data/benchmarks data/04_eval_cache stage1 out
echo "=== [HF Job] Installing pinned dependencies ==="
(apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev > /dev/null) || echo "WARN: gcc install failed"
export CC=gcc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install --no-cache-dir "torch==2.6.0" transformers==5.22.2 peft==0.21.2 accelerate==1.15.0 datasets huggingface_hub safetensors sentencepiece protobuf "jinja2>=3.1.6" sacrebleu==2.6.0 > /tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; exit 2; }
pip uninstall -y torchvision torchaudio > /dev/null 2>&1 || true
python3 -c "import sys, torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__); sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "FATAL: no CUDA device"; exit 3; }
( while sleep 300; do echo "[mem] RAM \$(free -m | awk '/Mem/{print \$3 "/" \$2}') MB | GPU \$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"; done ) &
python3 - <<'PYDL'
import os, shutil
from huggingface_hub import hf_hub_download, snapshot_download
tok = os.environ.get("HF_TOKEN")
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl"]:
    shutil.copy(hf_hub_download("${DATASET_REPO}", f, repo_type="dataset", token=tok), "data/" + f.split("/")[1])
if "${MODE}" == "train":
    hf_hub_download("${DATASET_REPO}", "opd/${PROMPTS}.jsonl", repo_type="dataset", local_dir="data/03_curated", token=tok)
snapshot_download("${ADAPTER_REPO}", repo_type="model", allow_patterns=["${INIT}/adapter_*", "${INIT}/*.json"],
                  local_dir="stage1", token=tok)
print("downloaded eval sets + stage-1 adapter files:", sorted(os.listdir("stage1/${INIT}")))
PYDL
EVAL_COMMON="--adapter stage1/${INIT} --attacks data/stage2_attacks_trim.jsonl --benign data/stage2_benign_trim.jsonl --flores_devtest data/benchmarks/flores_devtest.jsonl --flores_n 200 --max_new_tokens 1024 --upload_repo ${DATASET_REPO}"
if [ "${MODE}" = train ]; then
  echo "=== [HF Job] Training soft prompt (P=${NV}) ==="
  python3 scripts/train_softprompt.py --prompts data/03_curated/opd/${PROMPTS}.jsonl --teacher_adapter stage1/${INIT} \
      --out_dir out/${SPDIR} --n_virtual ${NV} --seed ${SEED} ${EXTRA_STR}
  for attempt in 1 2 3; do
    python3 -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get('HF_TOKEN'))
assert api.repo_info('${ADAPTER_REPO}').private, 'adapter repo not private'
api.upload_folder(repo_id='${ADAPTER_REPO}', folder_path='out/${SPDIR}', path_in_repo='${SPDIR}', repo_type='model')
print('uploaded soft prompt -> ${SPDIR}')" && break
    [ \$attempt -eq 3 ] && echo "WARN: soft prompt upload failed 3 times"
    sleep 20
  done
  echo "=== [HF Job] Evaluating cl_sp_safe${NV} ==="
  python3 scripts/eval_softprompt_hf.py --run "cl_sp_safe${NV}|soft|out/${SPDIR}" \${EVAL_COMMON}
else
  echo "=== [HF Job] Evaluating references cl_sp_hfbase, cl_sp_hfs1 ==="
  python3 scripts/eval_softprompt_hf.py --run "cl_sp_hfbase|base|-" --run "cl_sp_hfs1|lora|-" \${EVAL_COMMON}
fi
echo "=== [HF Job] Done ==="
EOF
)
if [[ "${PRINT_CMD:-0}" == 1 ]]; then echo "$CONTAINER_CMD"; exit 0; fi
RUN_ARGS=(jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN --name "cspd-${MODE}-${NV}"
          -v "$STAGING_DIR:/workspace:ro")
[[ "$DETACH" == true ]] && RUN_ARGS+=(--detach)
RUN_ARGS+=("$IMAGE" bash -c "$CONTAINER_CMD")
echo "=== Submitting HF Job (CSPD ${MODE}, ${FLAVOR}, timeout ${TIMEOUT}) ==="
"$HF_BIN" "${RUN_ARGS[@]}"
