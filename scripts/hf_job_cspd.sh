#!/usr/bin/env bash
# scripts/hf_job_cspd.sh — faithful CSPD on ONE HF Job: expert responses + verifiers, two independent 256-vector soft
# prompts on the frozen base (scripts/train_cspd.py), then the same HF eval pipeline as App. G
# (scripts/eval_softprompt_hf.py) for safety-only, translation-only and composed (safe+tr) prompts.
#   --mode smoke   tiny sizes, heuristic judge, nothing uploaded (checks the whole path end to end)
#   --mode train   experts + verifiers + both soft prompts, uploaded to <ADAPTER_REPO>/softprompt_cspd_*256/
#   --mode eval    evaluates the uploaded prompts; only runs not yet in runs/ (resumable: each run uploads when done)
#   extra train_cspd.py args after --  (e.g. -- --n_safety 600 --steps 150)
# FLORES text and expert replies never leave the job. Prints counts only.
#   bash scripts/hf_job_cspd.sh --mode smoke --flavor l40sx1 --timeout 45m --detach
#   bash scripts/hf_job_cspd.sh --mode full  --flavor l40sx1 --timeout 5h --detach
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODE=""; FLAVOR="l40sx1"; TIMEOUT="5h"; DETACH=false; FLORES_N=100; EXTRA=()
IMAGE="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"
DATASET_REPO="kamikaze-san/mjb-dpo-private"
ADAPTER_REPO="kamikaze-san/mjb-adapters-private"
S1="joint_all_v3_lr5e-5_e2_s0"; FIRE="fire_grpo_s0"; WATER="water_grpo_s0"
while [[ $# -gt 0 ]]; do
  case $1 in
    --mode) MODE="$2"; shift 2 ;;
    --flavor) FLAVOR="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --detach) DETACH=true; shift ;;
    --flores_n) FLORES_N="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
case "$FLAVOR" in l40sx1|a10g-large|l4x1) ;; *) echo "REFUSING flavor $FLAVOR"; exit 1 ;; esac
case "$MODE" in
  smoke) RUNS="" ;;
  train) RUNS="" ;;
  eval) RUNS="cl_cspd_safe256 cl_cspd_tr256 cl_cspd_comp256" ;;
  *) echo "--mode smoke|train|eval"; exit 1 ;;
esac

HF_BIN="$ROOT_DIR/.venv/bin/hf"; [[ -x "$HF_BIN" ]] || HF_BIN="hf"
STORED_TOKEN="$(env -u HF_TOKEN "$ROOT_DIR/.venv/bin/python" -c 'from huggingface_hub import get_token; print(get_token() or "")' 2>/dev/null | tail -1)"
[[ -n "$STORED_TOKEN" ]] && export HF_TOKEN="$STORED_TOKEN"
[[ -n "${HF_TOKEN:-}" ]] || { echo "Error: no Hugging Face token"; exit 1; }

echo "=== Checking private repos, inputs and output names before paying for a GPU ==="
TODO_RUNS=$("$ROOT_DIR/.venv/bin/python" - "$DATASET_REPO" "$ADAPTER_REPO" "$MODE" "$S1" "$FIRE" "$WATER" $RUNS <<'PY'
import sys
from huggingface_hub import HfApi
ds, ad, mode, *rest = sys.argv[1:]
adps, runs = rest[:3], rest[3:]
api = HfApi()
for repo, t in ((ds, "dataset"), (ad, "model")):
    if not api.repo_info(repo, repo_type=t).private:
        sys.exit(f"REFUSING: {repo} is not private")
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl", "opd/opd_v4_scaled.jsonl", "opd/grpo_v1.jsonl"]:
    if not api.file_exists(ds, f, repo_type="dataset"):
        sys.exit(f"Missing {ds}/{f}")
files = api.list_repo_files(ad)
for a in adps:
    if f"{a}/adapter_model.safetensors" not in files:
        sys.exit(f"Missing adapter {ad}/{a}")
if mode == "train" and any(f.startswith("softprompt_cspd_") for f in files):
    sys.exit("REFUSING: softprompt_cspd_* already exists")
todo = runs
if mode == "eval":
    for d in ("softprompt_cspd_safe256", "softprompt_cspd_tr256"):
        if f"{d}/softprompt.safetensors" not in files:
            sys.exit(f"Missing {ad}/{d} (run --mode train first)")
    existing = {f.split("/")[1] for f in api.list_repo_files(ds, repo_type="dataset") if f.startswith("runs/")}
    todo = [r for r in runs if r not in existing]
    if not todo:
        sys.exit("nothing to do: all eval runs exist")
print(" ".join(todo) if todo else "-")
PY
) || { echo "$TODO_RUNS"; exit 1; }
echo "ok: $MODE; eval runs to do: $TODO_RUNS"

STAGING_DIR="$(mktemp -d /tmp/mjb_cspd_XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT
mkdir -p "$STAGING_DIR/scripts" "$STAGING_DIR/src"
cp "$ROOT_DIR/scripts/train_opd.py" "$ROOT_DIR/scripts/train_softprompt.py" "$ROOT_DIR/scripts/eval_softprompt_hf.py" \
   "$ROOT_DIR/scripts/train_cspd.py" "$ROOT_DIR/scripts/download_benchmarks.py" "$STAGING_DIR/scripts/"
cp -r "$ROOT_DIR/src"/* "$STAGING_DIR/src/"
find "$STAGING_DIR" -name "__pycache__" -type d -prune -exec rm -rf {} +

EXTRA_STR=""; [[ ${#EXTRA[@]} -gt 0 ]] && EXTRA_STR="$(printf '%q ' "${EXTRA[@]}")"
SP=out/softprompt_cspd_safe256; TP=out/softprompt_cspd_tr256
if [ "$MODE" = smoke ]; then
  TRAIN_ARGS="--n_safety 6 --n_benign 4 --n_per_dir 3 --steps 3 --batch 4 --micro 2 --judge heuristic --gen_batch 8"
  EVAL_ARGS="--limit 3 --flores_n 3 --judge heuristic --max_new_tokens 64"
  EVAL_RUNS="--run cl_cspd_smoke_safe|soft|$SP --run cl_cspd_smoke_tr|soft|$TP|tronly --run cl_cspd_smoke_comp|soft|$SP+$TP"
  DO_TRAIN=1; DO_EVAL=1; UPLOAD=0
elif [ "$MODE" = train ]; then
  TRAIN_ARGS="$EXTRA_STR"; DO_TRAIN=1; DO_EVAL=0; UPLOAD=1; EVAL_ARGS=""; EVAL_RUNS=""
else
  DO_TRAIN=0; DO_EVAL=1; UPLOAD=0; TRAIN_ARGS=""
  EVAL_ARGS="--flores_n ${FLORES_N} --max_new_tokens 1024 --upload_repo ${DATASET_REPO}"
  EVAL_RUNS=""
  for r in $TODO_RUNS; do
    case $r in
      cl_cspd_safe256) EVAL_RUNS="$EVAL_RUNS --run $r|soft|$SP" ;;
      cl_cspd_tr256) EVAL_RUNS="$EVAL_RUNS --run $r|soft|$TP|tronly" ;;
      cl_cspd_comp256) EVAL_RUNS="$EVAL_RUNS --run $r|soft|$SP+$TP" ;;
    esac
  done
fi

CONTAINER_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /app && cp -r /workspace/* /app/ && cd /app && mkdir -p data/benchmarks data/04_eval_cache adapters out
echo "=== [HF Job] Installing pinned dependencies ==="
(apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev > /dev/null) || echo "WARN: gcc install failed"
export CC=gcc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install --no-cache-dir "torch==2.6.0" transformers==5.22.2 peft==0.21.2 accelerate==1.15.0 datasets huggingface_hub safetensors sentencepiece protobuf "jinja2>=3.1.6" sacrebleu==2.6.0 > /tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; exit 2; }
pip uninstall -y torchvision torchaudio > /dev/null 2>&1 || true
python3 -c "import sys, torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__); sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "FATAL: no CUDA device"; exit 3; }
( while sleep 300; do echo "[mem] GPU \$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"; done ) &
python3 - <<'PYDL'
import os, shutil
from huggingface_hub import hf_hub_download, snapshot_download
tok = os.environ.get("HF_TOKEN")
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl", "opd/opd_v4_scaled.jsonl", "opd/grpo_v1.jsonl"]:
    shutil.copy(hf_hub_download("${DATASET_REPO}", f, repo_type="dataset", token=tok), "data/" + f.split("/")[1])
for a in ["${S1}", "${FIRE}", "${WATER}"]:
    snapshot_download("${ADAPTER_REPO}", repo_type="model", allow_patterns=[a + "/adapter_model.safetensors", a + "/adapter_config.json"],
                      local_dir="adapters", token=tok)
print("downloaded inputs:", sorted(os.listdir("adapters")))
PYDL
if [ "${DO_TRAIN}" = 1 ]; then
echo "=== [HF Job] Experts, verifiers, two soft prompts ==="
python3 scripts/train_cspd.py --anchors data/opd_v4_scaled.jsonl --translations data/grpo_v1.jsonl \
    --stage1_adapter adapters/${S1} --fire_adapter adapters/${FIRE} --water_adapter adapters/${WATER} --out_root out ${TRAIN_ARGS} || echo "WARN: train_cspd failed; uploading whatever prompts were saved"
if [ "${UPLOAD}" = 1 ]; then
  for attempt in 1 2 3; do
    python3 -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get('HF_TOKEN'))
assert api.repo_info('${ADAPTER_REPO}').private, 'adapter repo not private'
for d in ('softprompt_cspd_safe256', 'softprompt_cspd_tr256'):
    if os.path.exists('out/' + d): api.upload_folder(repo_id='${ADAPTER_REPO}', folder_path='out/' + d, path_in_repo=d, repo_type='model')
print('uploaded soft prompts')" && break
    [ \$attempt -eq 3 ] && echo "WARN: soft prompt upload failed 3 times"
    sleep 20
  done
fi
fi
if [ "${DO_EVAL}" = 1 ]; then
if [ "${DO_TRAIN}" = 0 ]; then
  python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('${ADAPTER_REPO}', repo_type='model', allow_patterns=['softprompt_cspd_*256/*'], local_dir='out', token=os.environ.get('HF_TOKEN'))
print('downloaded soft prompts:', sorted(os.listdir('out')))"
fi
echo "=== [HF Job] Evaluating:${EVAL_RUNS} ==="
python3 scripts/eval_softprompt_hf.py ${EVAL_RUNS} \
    --attacks data/stage2_attacks_trim.jsonl --benign data/stage2_benign_trim.jsonl \
    --flores_devtest data/benchmarks/flores_devtest.jsonl ${EVAL_ARGS}
fi
echo "=== [HF Job] Done ==="
EOF
)
if [[ "${PRINT_CMD:-0}" == 1 ]]; then echo "$CONTAINER_CMD"; exit 0; fi
RUN_ARGS=(jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN --name "cspd-faithful-${MODE}"
          -v "$STAGING_DIR:/workspace:ro")
[[ "$DETACH" == true ]] && RUN_ARGS+=(--detach)
RUN_ARGS+=("$IMAGE" bash -c "$CONTAINER_CMD")
echo "=== Submitting HF Job (CSPD ${MODE}, ${FLAVOR}, timeout ${TIMEOUT}) ==="
"$HF_BIN" "${RUN_ARGS[@]}"
