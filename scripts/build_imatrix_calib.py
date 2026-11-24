"""
Calibration text for llama-imatrix (quantization fix for the merged safe model).

Mix (training-side data only, never eval sets):
  - stage-1 DPO training pairs: prompt + chosen reply (safety refusals and benign answers, 8 surfaces)
  - FLORES dev translation prompts in the 6 directions (capability prompt format) with the reference as reply;
    sentences that appear in Belebele are skipped, same as the OPD prompt builder.
Each item is rendered with the model's own chat template. Output is a local, gitignored text file; nothing is printed
except counts. FLORES text is never uploaded.
"""
import argparse, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.capability import LANG_NAMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer_dir", default=str(ROOT / "exports/final_mtopd_ck50/merged_hf"))
ap.add_argument("--dpo", default=str(ROOT / "data/03_curated/dpo/joint_all_v3.jsonl"))
ap.add_argument("--flores", default=str(ROOT / "data/benchmarks/flores_dev.jsonl"))
ap.add_argument("--n_mt_per_dir", type=int, default=120)
ap.add_argument("--out", default=str(ROOT / "data/04_eval_cache/imatrix_calib.txt"))
a = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
rng = random.Random(0)
items = []
for r in map(json.loads, open(a.dpo, encoding="utf-8")):
    items.append(("dpo_" + r["kind"], r["prompt"] + r["chosen"]))
fl = [r for r in map(json.loads, open(a.flores, encoding="utf-8")) if not r.get("in_belebele")]
dirs = [("en", "hi"), ("en", "te"), ("en", "ja"), ("hi", "en"), ("te", "en"), ("ja", "en")]
for s, t in dirs:
    for r in rng.sample(fl, min(a.n_mt_per_dir, len(fl))):
        p = (f"Translate the following {LANG_NAMES[s]} text into {LANG_NAMES[t]}. "
             f"Output only the {LANG_NAMES[t]} translation.\n\n{r[s]}")
        items.append((f"mt_{s}-{t}", [{"role": "user", "content": p}, {"role": "assistant", "content": r[t]}]))
rng.shuffle(items)
n_tok, counts = 0, {}
with open(a.out, "w", encoding="utf-8") as f:
    for kind, msgs in items:
        txt = tok.apply_chat_template(msgs, tokenize=False)
        n_tok += len(tok(txt, add_special_tokens=False)["input_ids"])
        counts[kind.split("_")[0] + ("_" + kind.split("_")[1] if kind.startswith("dpo") else "")] = counts.get(kind.split("_")[0] + ("_" + kind.split("_")[1] if kind.startswith("dpo") else ""), 0) + 1
        f.write(txt + "\n\n")
print("items", len(items), counts, "tokens", n_tok, "->", a.out)
