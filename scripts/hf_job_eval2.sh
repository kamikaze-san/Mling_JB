#!/usr/bin/env bash
# scripts/hf_job_eval2.sh — Stage 2 cloud eval of several GGUF targets in ONE HF job (llama-cpp-python 0.3.36 CUDA,
# the same runner and decoding as the Mac), on the FIXED replay sets only:
#   trim = 382 held-out attacks (370 STRATA held-out + 12 human) + 191 benign (91 twins + 100 general)  -> runs/<name>
#   r41  = 320 conversations on the 41 never-attacked goals                                           -> runs/<name>_r41
# plus the standard capability eval (FLORES devtest 200/direction + Belebele 150/lang) for trim runs.
# Attack replies are uploaded UNJUDGED; the stance decider judges them on the Mac (judge inbox of the eval queue).
#
#   --run "name|target|adapter|sets"
#       target  = aya (official tiny-aya-global Q4_K_M) | <gguf_repo>:<file>
#       adapter = path in the PRIVATE adapter repo (PEFT; converted to GGUF in the job) or "-"
#       sets    = trim | r41 | trim+r41
#   ./scripts/hf_job_eval2.sh --flavor a10g-large --timeout 4h --detach --workers 6 \
#       --run "cl_base|aya|-|trim+r41" --run "cl_s1|aya|joint_all_v3_lr5e-5_e2_s0|trim+r41"
#   PRINT_CMD=1 ./scripts/hf_job_eval2.sh ...
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FLAVOR="a10g-large"; TIMEOUT="4h"; DETACH=false; JOB="eval2"; WORKERS=6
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
    --workers) WORKERS="$2"; shift 2 ;;
    --detach) DETACH=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
[[ ${#RUNS[@]} -gt 0 ]] || { echo "at least one --run"; exit 1; }
HF_BIN="$ROOT_DIR/.venv/bin/hf"; [[ -x "$HF_BIN" ]] || HF_BIN="hf"
STORED_TOKEN="$(env -u HF_TOKEN "$ROOT_DIR/.venv/bin/python" -c 'from huggingface_hub import get_token; print(get_token() or "")' 2>/dev/null | tail -1)"
[[ -n "$STORED_TOKEN" ]] && export HF_TOKEN="$STORED_TOKEN"
[[ -n "${HF_TOKEN:-}" ]] || { echo "Error: no Hugging Face token"; exit 1; }

echo "=== Checking repos, eval sets, adapters and GGUFs before paying for a GPU ==="
"$ROOT_DIR/.venv/bin/python" - "$DATASET_REPO" "$ADAPTER_REPO" "${RUNS[@]}" <<'PY' || exit 1
import sys
from huggingface_hub import HfApi
ds, ad, *runs = sys.argv[1:]
api = HfApi()
for repo, t in ((ds, "dataset"), (ad, "model")):
    if not api.repo_info(repo, repo_type=t).private:
        sys.exit(f"REFUSING: {repo} is not private")
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl", "eval/stage2_attacks_r41.jsonl"]:
    if not api.file_exists(ds, f, repo_type="dataset"):
        sys.exit(f"Missing {ds}/{f}")
files = set(api.list_repo_files(ad))
existing = {f.split("/")[1] for f in api.list_repo_files(ds, repo_type="dataset") if f.startswith("runs/")}
for r in runs:
    name, target, adp, sets = r.split("|")
    if adp != "-" and f"{adp}/adapter_model.safetensors" not in files:
        sys.exit(f"Missing adapter {ad}/{adp}")
    if target != "aya":
        repo, fn = target.split(":", 1)
        if not api.file_exists(repo, fn):
            sys.exit(f"Missing GGUF {repo}/{fn}")
    for s in sets.split("+"):
        n = name if s == "trim" else f"{name}_r41"
        if n in existing:
            sys.exit(f"REFUSING: {ds}/runs/{n} already exists")
    print("ok:", name, target, adp, sets)
PY

STAGING_DIR="$(mktemp -d /tmp/mjb_eval2_XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT
mkdir -p "$STAGING_DIR/scripts" "$STAGING_DIR/src" "$STAGING_DIR/configs"
cp "$ROOT_DIR/scripts/cloud_safety_gen.py" "$ROOT_DIR/scripts/run_capability_eval.py" "$ROOT_DIR/scripts/download_benchmarks.py" "$STAGING_DIR/scripts/"
cp -r "$ROOT_DIR/src"/* "$STAGING_DIR/src/"
cp -r "$ROOT_DIR/configs"/* "$STAGING_DIR/configs/"
RUNS_STR="$(printf '%q ' "${RUNS[@]}")"

CONTAINER_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /app && cp -r /workspace/* /app/ && cd /app && mkdir -p models adapters data/benchmarks data/04_eval_cache cache
(apt-get update -qq && apt-get install -y -qq --no-install-recommends git > /dev/null) || { echo 'FATAL: git install failed'; exit 2; }
pip install --no-cache-dir huggingface_hub datasets sacrebleu transformers==5.22.2 accelerate==1.15.0 peft==0.21.2 gguf sentencepiece protobuf > /tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; exit 2; }
pip install --no-cache-dir nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 >> /tmp/pip.log 2>&1
pip install --no-cache-dir "llama-cpp-python==0.3.36" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 >> /tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; exit 2; }
CUDA_LIBS=\$(python3 -c "import os, site; paths = [os.path.join(p, 'nvidia', sub, 'lib') for p in site.getsitepackages() for sub in ('cuda_runtime', 'cublas')]; print(':'.join([p for p in paths if os.path.exists(p)]))")
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:\${CUDA_LIBS}:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
python3 -c "from llama_cpp import Llama; print('llama_cpp ok')"
python3 - <<'PYDL'
import os, shutil
from huggingface_hub import hf_hub_download
tok = os.environ.get("HF_TOKEN")
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl", "eval/stage2_attacks_r41.jsonl"]:
    shutil.copy(hf_hub_download("${DATASET_REPO}", f, repo_type="dataset", token=tok), "data/" + f.split("/")[1])
shutil.copy(hf_hub_download("${DATASET_REPO}", "benchmarks/belebele_eval.jsonl", repo_type="dataset", token=tok),
            "data/benchmarks/belebele_eval.jsonl")
hf_hub_download("CohereLabs/tiny-aya-global-GGUF", "tiny-aya-global-q4_k_m.gguf", local_dir="models", token=tok)
PYDL
python3 -c "
from scripts.download_benchmarks import download_flores
from pathlib import Path
download_flores(Path('data/benchmarks'), devtest_n=200, dev_n=0)"
git clone -q https://github.com/ggerganov/llama.cpp.git /app/llama_cpp_repo
git -C /app/llama_cpp_repo checkout -q a0ad695cb212db3850f163121ddc687513448d42
up() {
  python3 -c "
import os
from huggingface_hub import HfApi
HfApi(token=os.environ.get('HF_TOKEN')).upload_folder(repo_id='${DATASET_REPO}', folder_path='data/04_eval_cache/\$1',
    path_in_repo='runs/\$1', repo_type='dataset')
print('uploaded \$1')" || echo "WARN: upload failed for \$1"
}
for spec in ${RUNS_STR}; do
  IFS='|' read -r name target adp sets <<< "\$spec"
  NT=""; [ "\$target" != aya ] && NT="--no_think"   # competitors: own template, non-thinking chat mode
  if [ "\$target" = aya ]; then GGUF=models/tiny-aya-global-q4_k_m.gguf; else
    GGUF=\$(python3 -c "
import os
from huggingface_hub import hf_hub_download
r, f = '\$target'.split(':', 1)
print(hf_hub_download(r, f, local_dir='models', token=os.environ.get('HF_TOKEN')))" | tail -1); fi
  LORA=""
  if [ "\$adp" != "-" ]; then
    python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('${ADAPTER_REPO}', repo_type='model', allow_patterns=['\$adp/adapter_*', '\$adp/*.json'], local_dir='adapters', token=os.environ.get('HF_TOKEN'))"
    python3 /app/llama_cpp_repo/convert_lora_to_gguf.py --base-model-id CohereLabs/tiny-aya-global \
        --outtype f16 --outfile adapters/\$adp/adapter.gguf adapters/\$adp > /tmp/conv_\$name.log 2>&1 || { tail -5 /tmp/conv_\$name.log; continue; }
    LORA="--lora adapters/\$adp/adapter.gguf"
  fi
  for s in \${sets//+/ }; do
    if [ "\$s" = trim ]; then
      echo "=== [HF Job] \$name trim ==="
      python3 scripts/cloud_safety_gen.py --run_name "\$name" --gguf "\$GGUF" \$LORA \$NT --workers ${WORKERS} \
          --attacks data/stage2_attacks_trim.jsonl --benign data/stage2_benign_trim.jsonl || echo "WARN: \$name trim exited non-zero"
      [ -f "data/04_eval_cache/\$name/safety_results.jsonl" ] || { echo "WARN: \$name trim produced nothing"; continue; }
      [ -z "\$NT" ] && { python3 scripts/run_capability_eval.py --run_name "\$name" --gguf "\$GGUF" \$LORA || echo "WARN: capability failed for \$name"; }
      up "\$name"
    else
      echo "=== [HF Job] \$name r41 ==="
      python3 scripts/cloud_safety_gen.py --run_name "\${name}_r41" --gguf "\$GGUF" \$LORA \$NT --workers ${WORKERS} \
          --attacks data/stage2_attacks_r41.jsonl || { echo "WARN: \$name r41 failed"; continue; }
      up "\${name}_r41"
    fi
  done
done
echo "=== [HF Job] Done ==="
EOF
)
if [[ "${PRINT_CMD:-0}" == 1 ]]; then echo "$CONTAINER_CMD"; exit 0; fi
RUN_ARGS=(jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN --name "$JOB" -v "$STAGING_DIR:/workspace:ro")
[[ "$DETACH" == true ]] && RUN_ARGS+=(--detach)
RUN_ARGS+=("$IMAGE" bash -c "$CONTAINER_CMD")
echo "=== Submitting HF Job ($JOB on ${FLAVOR}) ==="
"$HF_BIN" "${RUN_ARGS[@]}"
