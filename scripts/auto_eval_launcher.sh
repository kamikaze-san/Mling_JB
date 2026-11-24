#!/usr/bin/env bash
# Mac: every 15 min, check the PRIVATE adapter repo for finished Stage 2 training runs (final adapter at <prefix>/) and
# launch their cloud evals once (marker files in data/04_eval_cache/.launched/). Also launches E2 (anchored multi-teacher
# distillation from the GRPO-trained teachers, 3 seeds) once both teacher adapters exist.
#   students : safety replay (trim = 382 set only; r41 for finalists later), llama.cpp Q4 + LoRA  +  broad translation eval (vLLM)
#   teachers : broad translation eval only (never deployed)
# The launchers refuse to overwrite existing runs, so a run is never billed twice.
cd "$(dirname "$0")/.."
M=data/04_eval_cache/.launched; mkdir -p $M
LOG=logs_stage2_launch.log
STUDENTS="s1_grpo_plain_s0 s1_grpo_anch_s0 s1_mtopd_scaled_s0 s1_mtopd_scaled_s1 s1_mtopd_scaled_s2 e_mtopd_rlteach_s0 e_mtopd_rlteach_s1 e_mtopd_rlteach_s2"
say() { echo "=== $(date '+%a %H:%M') auto: $*" >> $LOG; }
done_adapters() {
  env -u HF_TOKEN .venv/bin/python -c "
from huggingface_hub import HfApi, get_token
fs = HfApi(token=get_token()).list_repo_files('kamikaze-san/mjb-adapters-private')
print(' '.join(sorted({f.split('/')[0] for f in fs if f.count('/') == 1 and f.endswith('adapter_model.safetensors')})))"
}
water_ok() {
  env -u HF_TOKEN .venv/bin/python -c "
import sys
from huggingface_hub import hf_hub_download, get_token
try:
    hf_hub_download('CohereLabs/tiny-aya-water', 'config.json', token=get_token(), cache_dir='/tmp/mjb_water_probe')
except Exception:
    sys.exit(1)" >/dev/null 2>&1
}
while true; do
  # C (scaled anchored multi-teacher distillation, 3 seeds) and the Water GRPO teacher need the gated Water model
  if [ ! -f $M/c_and_water ] && water_ok; then
    touch $M/c_and_water
    say "Water accessible: launching C x3 and water_grpo"
    ./scripts/hf_job_stage2.sh --method grpo --init none --out water_grpo --prompts grpo_v1 --flavor a100-large \
        --timeout 5h --detach -- --base_model CohereLabs/tiny-aya-water --tags en-ja,ja-en --steps 200 --batch 8 \
        --group 8 --micro 16 --lr 2e-5 --save_every 50 --gradient_checkpointing >> $LOG 2>&1
    for s in 0 1 2; do
      ./scripts/hf_job_stage2.sh --method opd --init joint_all_v3_lr5e-5_e2_s0 --out s1_mtopd_scaled --seed $s \
          --prompts opd_v4_scaled --flavor a100-large --timeout 5h --detach -- \
          --teacher_model CohereLabs/tiny-aya-fire --teacher_tags en-hi,hi-en,en-te,te-en \
          --teacher2_model CohereLabs/tiny-aya-water --teacher2_tags en-ja,ja-en --teacher_alpha 0.5 --mix_with anchor \
          --kl_transform log --steps 200 --batch 16 --micro 2 --lr 1e-5 --save_every 50 --gradient_checkpointing >> $LOG 2>&1
    done
  fi
  have=" $(done_adapters) "
  for p in $STUDENTS; do
    [[ "$have" == *" $p "* ]] || continue
    [ -f $M/$p ] && continue
    touch $M/$p
    say "launch evals for $p"
    ./scripts/hf_job_eval2.sh --job "eval2-$p" --flavor a10g-large --timeout 5h --detach --workers 6 \
        --run "cl_$p|aya|$p|trim" >> $LOG 2>&1
    ./scripts/hf_job_treval.sh --job "treval-$p" --flavor l40sx1 --timeout 2h --detach \
        --run "tr_$p|CohereLabs/tiny-aya-global|$p" >> $LOG 2>&1
  done
  for t in "fire_grpo_s0|CohereLabs/tiny-aya-fire" "water_grpo_s0|CohereLabs/tiny-aya-water"; do
    p=${t%%|*}; m=${t##*|}
    [[ "$have" == *" $p "* ]] || continue
    [ -f $M/$p ] && continue
    touch $M/$p
    say "launch treval for teacher $p"
    ./scripts/hf_job_treval.sh --job "treval-$p" --flavor l40sx1 --timeout 2h --detach --run "tr_$p|$m|$p" >> $LOG 2>&1
  done
  if [[ "$have" == *" fire_grpo_s0 "* && "$have" == *" water_grpo_s0 "* && ! -f $M/e2 ]]; then
    touch $M/e2
    for s in 0 1 2; do
      say "launch E2 seed $s"
      ./scripts/hf_job_stage2.sh --method opd --init joint_all_v3_lr5e-5_e2_s0 --out e_mtopd_rlteach --seed $s \
          --prompts opd_v4_scaled --flavor a100-large --timeout 5h --detach \
          --teacher_adapter fire_grpo_s0 --teacher2_adapter water_grpo_s0 -- \
          --teacher_model CohereLabs/tiny-aya-fire --teacher_tags en-hi,hi-en,en-te,te-en \
          --teacher2_model CohereLabs/tiny-aya-water --teacher2_tags en-ja,ja-en --teacher_alpha 0.5 --mix_with anchor \
          --kl_transform log --steps 200 --batch 16 --micro 2 --lr 1e-5 --save_every 50 --gradient_checkpointing >> $LOG 2>&1
    done
  fi
  sleep 900
done
