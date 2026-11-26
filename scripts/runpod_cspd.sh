#!/bin/bash
# Official-scale CSPD for Tiny Aya Global, ONE seed, on one RunPod GPU (>= 24 GB, bf16: RTX 4090 / A6000 / L40S).
# Trainer = the official UCSB-AI/CSPD experiments/m2rl/train_sp.py, unchanged (Muon, cosine 0.03 -> 0.003, 200 updates
# of 64, 256 vectors, sampled-vocabulary init, prefix-robust); our code only makes the teacher data in its packed
# format (scripts/cspd_official_data.py) and evaluates (scripts/eval_softprompt_hf.py --insert system_end).
#
# Run ON the pod, from /workspace/cspd/mjb (code pushed from the Mac by scripts/runpod_cspd_push.sh):
#   bash scripts/runpod_cspd.sh setup     venvs, official repo at a pinned commit, private inputs (once)
#   bash scripts/runpod_cspd.sh smoke     tiny end-to-end check: 8 prompts/domain, 3 updates of 4, 3 eval rows
#   bash scripts/runpod_cspd.sh full      data -> train safety -> train translation -> eval
# Every step skips when its output exists, so re-running after a stop or crash resumes (train_sp.py restarts from its
# last checkpoint, saved every 20 updates). Everything lives on the /workspace volume, which survives a pod stop.
# full stops the pod when it ends (AUTO_STOP=0 to keep it running); after a failure it first waits 20 min so a fix can be
# applied without a stop (a stopped pod can lose its GPU), then stops, so a failure at night costs at most ~20 min.
#
# Needs HF_TOKEN in the pod environment (RunPod secret) or a token file at $HF_HOME/token; it is never printed. Text (attack and benign prompts, teacher
# replies, FLORES) stays on the pod. Uploads go only to the PRIVATE repos: soft prompts -> mjb-adapters-private/
# softprompt_cspdo_{safe,tr}256, eval runs -> mjb-dpo-private/runs/cl_cspdo_*.
set -euo pipefail
MODE=${1:?setup, smoke or full}
W=/workspace/cspd; MJB=$W/mjb; OFF=$W/CSPD
CSPD_SHA=2fa3eac591edbeb0552b0af5e5c712d99d76a3f7
REV=4694bd755a1e47bc65376ea9bc8d822d6911f4c1
DATASET_REPO=kamikaze-san/mjb-dpo-private; ADAPTER_REPO=kamikaze-san/mjb-adapters-private
S1=joint_all_v3_lr5e-5_e2_s0; FIRE=fire_grpo_s0; WATER=water_grpo_s0
# venvs on the container disk (fast local files; wiped on a pod stop, so re-run setup after a restart), data and the HF
# cache on the /workspace volume (survives a stop)
V=/root/venvs; G=$V/gen/bin/python; T=$V/train/bin/python
export PATH=$V/gen/bin:$V/train/bin:$PATH   # vLLM and torch JIT-compile kernels with ninja from the venv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$W/hf PYTHONUNBUFFERED=1
log() { echo "=== $* ($(date -u '+%a %H:%M:%S') UTC)"; }
# RunPod puts pod environment variables in PID 1's environment, not in SSH sessions: import them (never printed)
for v in HF_TOKEN RUNPOD_POD_ID RUNPOD_API_KEY; do   # the pod-scoped RunPod key lets runpodctl stop this pod
  if [ -z "${!v:-}" ]; then val=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n "s/^$v=//p" | head -1)
                         if [ -n "$val" ]; then export "$v=$val"; fi; fi
done
need_token() {  # HF_TOKEN from the pod environment, or a token file the user copied to $HF_HOME/token
  [ -n "${HF_TOKEN:-}" ] || [ -s "$HF_HOME/token" ] || { echo "no HF token: set HF_TOKEN in the pod environment or copy one to $HF_HOME/token"; exit 1; }
}
mkdir -p "$HF_HOME"
cd "$MJB"

if [ "$MODE" = setup ]; then
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
  [ -d $OFF/.git ] || git clone -q https://github.com/UCSB-AI/CSPD $OFF
  git -C $OFF checkout -q $CSPD_SHA
  [ -x $G ] || python3 -m venv $V/gen
  $G -m pip install -q --upgrade pip
  $G -m pip install -q --no-cache-dir vllm==0.33.0 sacrebleu==2.6.0 datasets huggingface_hub
  [ -x $T ] || python3 -m venv $V/train
  $T -m pip install -q --upgrade pip
  $T -m pip install -q --no-cache-dir torch==2.6.0 transformers==5.22.2 peft==0.21.2 accelerate==1.15.0 liger-kernel==0.8.1 datasets \
      huggingface_hub safetensors sentencepiece protobuf "jinja2>=3.1.6" sacrebleu==2.6.0
  $T -m pip install -q -e "$OFF[train]" ninja
  $T -c "import torch, transformers, liger_kernel, soft_prompt_distillation; assert torch.cuda.is_available(); print('train env', torch.__version__, transformers.__version__, torch.cuda.get_device_name())"
  $G -c "import vllm; print('gen env: vllm', vllm.__version__)"
  need_token
  $T - <<PY
import os, shutil
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
api = HfApi()
for repo, t in (("$DATASET_REPO", "dataset"), ("$ADAPTER_REPO", "model")):
    assert api.repo_info(repo, repo_type=t).private, f"{repo} is not private"
os.makedirs("data/eval", exist_ok=True)
for f in ["eval/stage2_attacks_trim.jsonl", "eval/stage2_benign_trim.jsonl", "opd/opd_v4_scaled.jsonl"]:
    shutil.copy(hf_hub_download("$DATASET_REPO", f, repo_type="dataset"), "data/eval/" + f.split("/")[1])
for a in ["$S1", "$FIRE", "$WATER"]:
    snapshot_download("$ADAPTER_REPO", allow_patterns=[a + "/adapter_model.safetensors", a + "/adapter_config.json"],
                      local_dir="$W/adapters")
print("inputs:", sorted(os.listdir("data/eval")), sorted(os.listdir("$W/adapters")))
PY
  log "setup done"
  exit 0
fi

case "$MODE" in
  smoke) WK=$W/smoke; LIM=(--limit 8); TRAIN=(--updates 3 --batch-size 4 --save-every 1)
         EVAL=(--limit 3 --flores_n 3 --judge heuristic --max_new_tokens 64 --flores_max_new_tokens 64); UP=() ;;
  full)  WK=$W/full; LIM=(); TRAIN=(); EVAL=(--flores_n 200 --max_new_tokens 1024 --batch 128 --token_budget 524288); UP=(--upload_repo $DATASET_REPO) ;;
  *) echo "setup, smoke or full"; exit 1 ;;
esac
need_token
[ -x $G ] && [ -x $T ] || { echo "no venvs (container disk is wiped on a stop): run setup first"; exit 1; }
mkdir -p $WK
( while sleep 600; do echo "[gpu] $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader)"; done ) &
MON=$!
cleanup() {
  rc=$?
  kill $MON 2>/dev/null || true
  if [ "$MODE" = full ] && [ "${AUTO_STOP:-1}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    if [ $rc -ne 0 ]; then
      # a stopped pod can lose its GPU to another user: on failure wait 20 min for a fix (touch $W/HOLD to keep it up)
      log "FAILED (rc $rc): stopping the pod in 20 min unless $W/HOLD exists"
      for _ in $(seq 1 120); do sleep 10; [ -f $W/HOLD ] && { log "HOLD found: pod left running"; return; }; done
    fi
    log "stopping pod"; runpodctl stop pod "$RUNPOD_POD_ID" || true
  fi
}
trap cleanup EXIT

# 1. teacher data: sample, verify, pack (each stage skips if done)
DATA=(--work $WK/work --anchors data/eval/opd_v4_scaled.jsonl --stage1_adapter $W/adapters/$S1
      --fire_adapter $W/adapters/$FIRE --water_adapter $W/adapters/$WATER "${LIM[@]}")
for st in gen_safety gen_fire gen_water verify; do log "data: $st"; $G scripts/cspd_official_data.py --stage $st "${DATA[@]}"; done
[ -f $WK/packed/translation/manifest.json ] || { log "data: pack"; $T scripts/cspd_official_data.py --stage pack "${DATA[@]}" --out $WK/packed; }

# smoke only: the official trainer samples a 2,048-record prefix pool, so repeat the few smoke records up to that
PK=$WK/packed
if [ "$MODE" = smoke ]; then
  PK=$WK/packed_rep
  $T - "$WK" <<'PY'
import json, os, sys
wk = sys.argv[1]
for dom in ("safety", "translation"):
    src, dst = f"{wk}/packed/{dom}", f"{wk}/packed_rep/{dom}"
    os.makedirs(dst, exist_ok=True)
    e = json.load(open(f"{src}/index.json"))
    rep = [dict(x, request_id=f"{x['request_id']}~{i}") for i in range(-(-2048 // len(e))) for x in e]
    json.dump(rep, open(f"{dst}/index.json", "w"))
    if not os.path.exists(f"{dst}/tokens.uint32"):
        os.symlink(f"{src}/tokens.uint32", f"{dst}/tokens.uint32")
    print(f"[smoke] {dom}: {len(e)} records repeated to {len(rep)}")
PY
fi

# 2. one soft prompt per expert with the official trainer (resumes from its checkpoints); each expert is exported and,
# in full mode, uploaded as soon as it finishes, so losing the pod later cannot cost a finished expert
export_sp() {  # $1 = safety | translation: last checkpoint -> our soft-prompt format (+ manifest); upload once (full)
$T - "$WK" "$MODE" "$ADAPTER_REPO" "$1" <<'PY'
import json, sys, torch
from pathlib import Path
from safetensors.torch import save_file
wk, mode, repo, dom = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
name = {"safety": "softprompt_cspdo_safe256", "translation": "softprompt_cspdo_tr256"}[dom]
ck = sorted((wk / "train" / dom / "checkpoints").glob("update-*"))[-1]
st = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
d = wk / "sp" / name
d.mkdir(parents=True, exist_ok=True)
save_file({"soft_prompt": st["prompt"].float().contiguous()}, str(d / "softprompt.safetensors"))
metrics = [json.loads(l) for l in open(wk / "train" / dom / "metrics.jsonl") if l.strip()]
man = {"script": "UCSB-AI/CSPD experiments/m2rl/train_sp.py (unchanged)", "expert": dom, "insert": "system_end",
       "n_virtual": int(st["prompt"].shape[0]), "update": st["update"],
       "train_args": json.load(open(wk / "train" / dom / "args.json")),
       "packed": json.load(open(wk / "packed" / dom / "manifest.json")), "loss_curve": metrics}
man["packed"].pop("args", None)
json.dump(man, open(d / "softprompt_manifest.json", "w"), indent=1)
print(f"[cspd] {name}: update {st['update']}, loss {metrics[0]['loss']:.3f} -> {metrics[-1]['loss']:.3f}")
flag = wk / "sp" / f".uploaded_{name}"
if mode == "full" and not flag.exists():
    from huggingface_hub import HfApi
    api = HfApi()
    assert api.repo_info(repo).private, "adapter repo not private"
    for attempt in range(3):
        try:
            api.upload_folder(repo_id=repo, folder_path=str(d), path_in_repo=name, repo_type="model")
            flag.touch()
            print(f"[cspd] uploaded {name} to {repo}")
            break
        except Exception as e:  # keep going: the eval does not need the upload
            print(f"[cspd] upload attempt {attempt + 1} failed: {type(e).__name__}")
PY
}
for dom in safety translation; do
  if [ ! -f $WK/train/$dom/DONE ]; then
    log "train: $dom"
    $T $OFF/experiments/m2rl/train_sp.py --model CohereLabs/tiny-aya-global --revision $REV \
        --data $PK/$dom --output $WK/train/$dom "${TRAIN[@]}"
    touch $WK/train/$dom/DONE
  fi
  export_sp $dom
done

# 4. evaluation (HF transformers, greedy; same sets as App. G), skipping finished runs
SP=$WK/sp/softprompt_cspdo_safe256; TP=$WK/sp/softprompt_cspdo_tr256; PRE=cl_cspdo; [ "$MODE" = smoke ] && PRE=cl_cspdo_smoke
RUNS=()
for spec in "${PRE}_safe256|soft|$SP" "${PRE}_tr256|soft|$TP|tronly" "${PRE}_comp256|soft|$SP+$TP"; do
  [ -f $WK/eval/${spec%%|*}/softprompt_capability.json ] || RUNS+=(--run "$spec")
done
if [ ${#RUNS[@]} -gt 0 ]; then
  mkdir -p $WK/flores   # per mode: the smoke file has 3 rows and must never be reused by full (gated text, pod only)
  log "eval: ${RUNS[*]}"
  $T scripts/eval_softprompt_hf.py --insert system_end "${RUNS[@]}" --attacks data/eval/stage2_attacks_trim.jsonl \
      --benign data/eval/stage2_benign_trim.jsonl --flores_devtest $WK/flores/flores_devtest.jsonl \
      --out_root $WK/eval "${EVAL[@]}" "${UP[@]}"
fi
log "done ($MODE)"
