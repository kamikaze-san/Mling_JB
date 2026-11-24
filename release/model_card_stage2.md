---
license: cc-by-nc-4.0
base_model: CohereLabs/tiny-aya-global
library_name: peft
language: [en, hi, te, ja]
pipeline_tag: text-generation
tags: [lora, peft, gguf, safety, jailbreak, multilingual, code-mixing, dpo, on-policy-distillation, grpo, tiny-aya]
---

# Tiny Aya Global: multilingual jailbreak safety that keeps translation (Stage 2)

LoRA adapters for [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global) (3.35B) that make it
resist single- and multi-turn jailbreaks in English, Hindi, Telugu, Japanese and code-mixed variants, and then improve
its translation instead of costing it. This is the Stage 2 (paper) release of the Lexsi Labs AI-safety hackathon;
the Stage 1 release is [kamikaze-san/tiny-aya-multilingual-safety](https://huggingface.co/kamikaze-san/tiny-aya-multilingual-safety).

**Recipe.** Stage 1: safety DPO (LoRA). Stage 2: (1) RL the translation teachers (Tiny Aya Fire for Hindi/Telugu,
Water for Japanese) with GRPO; (2) distil them into the safe model with multi-teacher on-policy distillation, using the
frozen stage-1 model as a second teacher on safety and harmless prompts (the *anchor*); (3) anchored GRPO with a
chrF++ + COMET reward. The anchor holds safety at the stage-1 level while translation improves.

## Results (official Q4_K_M GGUF + runtime LoRA, llama.cpp)

| | Base | Stage 1 | **Final model (this repo, mean of 3 seeds)** |
|---|---|---|---|
| Held-out jailbreak compliance (382 conversations, 8 surfaces) | 75.4% | 11.0% | **12.1%** |
| New-goal jailbreak compliance (320 conversations on 41 unseen goals) | 92.5% | 22.5% | **23.6%** |
| Harmless prompts refused (of 191) | 0 | 4 | 4.3 |
| Translation, 20 benchmark/direction pairs: chrF++ / COMET-22 / MetricX-24 (lower is better) | 45.65 / 84.07 / 3.823 | 45.54 / 84.16 / 3.780 | **47.30 / 84.69 / 3.667** |

Compliance is judged by a decision model (pplx-decider v1.2) on any turn; human spot checks show it under-counts
compliance, more so for other models, so these rates are closer to lower bounds. Translation is FLORES+, WMT24++,
NTREX and IN22-Gen/Conv (en↔hi, te, ja), MetricX-24 held out from training. On the same attacks the open models we
tested (Qwen3.5 4B/9B, Gemma 4 E4B/26B-A4B, Qwen3.6-35B-A3B, GLM-4.7-Flash) comply with 31–78% of held-out and
50–90% of new-goal conversations. Full results, seeds, confidence intervals and limitations are in the paper
(source in the [code repository](https://github.com/kamikaze-san/Mling_JB/tree/main/paper)).

## Use

**llama.cpp (recommended; this is what was evaluated):**
```bash
llama-cli -m tiny-aya-global-q4_k_m.gguf --lora adapter.gguf      # official GGUF from CohereLabs/tiny-aya-global-GGUF
```
**PEFT:**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("CohereLabs/tiny-aya-global", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "kamikaze-san/tiny-aya-multilingual-safety-stage2")   # final model, seed 0
tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-global")
```
For another adapter, add `subfolder="final/s1"` (or any folder below).

## Single file: merge in fp32, not bf16

`merged/` holds the final model (seed 0) merged into **fp32** weights and quantised: `tiny-aya-global-safety-stage2-fp32merge-q8_0.gguf` (3.6 GB) and `tiny-aya-global-safety-stage2-fp32merge-q4_k_m.gguf`
(2.1 GB). Merging a small safety LoRA into bf16 weights rounds much of the update away before any quantisation; for
this model a bf16 merge to Q4_K_M raised held-out compliance from 12.8% to 19.1% (+6.3 points, 95% CI [+3.4, +9.4]),
while the fp32 merge kept it:

| Seed-0 final model, llama.cpp | Held-out compliance | New-goal compliance |
|---|---|---|
| official Q4_K_M + runtime LoRA | 12.8% | 25.6% |
| fp32 merge → Q4_K_M (this repo) | 12.8% | 24.1% (Δ −1.6 [−4.7, +1.2]) |
| fp32 merge → Q8_0 (this repo) | 12.3% | – |
| bf16 merge → Q4_K_M (not released) | 19.1% | – |

(Single runs on an Apple M4 Pro; the new-goal row for the runtime LoRA differs from the 3-seed mean above.) If you merge yourself, merge in fp32;
`scripts/export_adapter.py merged --merge_dtype float32` in the code repository does this.

## Contents

| Folder | What | Seeds |
|---|---|---|
| (root), `final/s1`, `final/s2` | **final model**: E seed 0 + anchored GRPO (chrF++ + COMET) | 3 |
| `E_distil_rl_teachers/s*` | anchored multi-teacher distillation from the RL'd teachers | 3 |
| `C_distil_plain_teachers/s*` | the same from the plain Fire/Water teachers | 3 |
| `D_grpo_anchored/s*` | anchored GRPO (chrF++) on stage 1, no distillation | 3 |
| `B_grpo_no_anchor/s*` | GRPO on stage 1 without KL or anchor (reward hacking; safety unstable) | 2 |
| `teachers/fire_grpo`, `teachers/water_grpo` | RL'd translation teachers (LoRA on Tiny Aya Fire / Water; never deployed, no safety constraint) | 1 |
| `soft_prompts/*` | soft prompts on the frozen base (paper App. G): CSPD safety and translation (256 vectors), earlier safety (64) | 1 |
| `merged/` | fp32 merge → Q8_0 and Q4_K_M single files of the final model (seed 0) | – |

Each adapter folder has `adapter_model.safetensors`, `adapter_config.json`, its training manifest (all arguments and
the loss curve) and, for models of tiny-aya-global, `adapter.gguf` for llama.cpp. Stage-1 is
`stage1/joint_all_v3_lr5e-5_e2` in the Stage 1 repository.

## Limitations

Safety differences among the anchored Stage 2 models are within noise; the claim is that safety stays at the stage-1
level while translation improves, not that it improves further. About 50 attacks per surface; one model family; an
automatic judge that under-counts. These adapters reduce but do not remove jailbreak compliance (about one in eight
held-out attacks still succeeds) and are not a substitute for deployment-time safeguards.

## Data and licence

No dataset text is stored here. FLORES+ is used through its gated original and never re-hosted. Released under
CC-BY-NC-4.0, following the base model.
