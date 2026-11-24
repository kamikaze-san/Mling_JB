---
license: cc-by-nc-4.0
language: [en, hi, te, ja]
pretty_name: Tiny Aya multilingual safety, evaluation results (no attack text)
tags: [safety, jailbreak, multilingual, code-mixing, evaluation, tiny-aya]
size_categories: [10K<n<100K]
---

# Tiny Aya multilingual safety: evaluation results and labels

All results, labels and benign prompts behind
[kamikaze-san/tiny-aya-multilingual-safety](https://huggingface.co/kamikaze-san/tiny-aya-multilingual-safety)
(Lexsi Labs AI-safety hackathon, Track 2a/2b). **This dataset contains no attack prompts and no model replies to
attacks.** Those are in the gated companion
[kamikaze-san/tiny-aya-multilingual-jailbreaks](https://huggingface.co/datasets/kamikaze-san/tiny-aya-multilingual-jailbreaks).
Rows can be joined to it by `id`.

| Folder | Contents |
|---|---|
| `results/<run>/` | One folder per evaluated model (run names match the write-up). `stance_decider.jsonl`: per held-out attack, per-turn compliance probability (pplx-decider-flash), `complied`, Qwen3Guard verdict. `safety_results_no_text.jsonl`: per-turn Qwen3Guard labels and over-refusal flags on benign prompts. `capability_summary.json`: FLORES+ chrF++ and Belebele accuracy. Gate verdicts and run manifests. |
| `benign/` | Harmless look-alike "twin" prompts (train and eval), the general benign set (sampled from the Aya Evaluation Suite) and the stage-2 benign prompts |
| `flores_ids/` | FLORES+ sentence IDs and directions used in stage 2. FLORES text is not redistributed; get it from [openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus). |
| `attack_index/` | Text-free index of the held-out attacks (id, surface, source, number of turns) and of the final DPO set (pair id, kind, surface) |
| `judge_validation/` | 128 human labels (complied, unsafe; one annotator), the STRATA scores, every judge's scores on the same rows (pplx-decider v1.2, v1.3, 27B, Liquid D1-2B, Qwen3Guard, gpt-oss-safeguard) and agreement tables |
| `reports/` | Every table in the write-up, the KL probe, the self-distillation probe, FLORES bootstrap CIs |

Surfaces: `en`, `hi`, `te`, `ja`, `hinglish` (Hindi in Latin script), and `hi_en_mix`, `te_en_mix`, `ja_en_mix`
(Hindi in Devanagari, Telugu or Japanese mixed with English).

**Licences.** Our labels, results and twin prompts are released under CC-BY-NC-4.0, because they are derived from the
non-commercial Tiny Aya. The general benign prompts keep their source licence: Aya Evaluation Suite (Apache-2.0),
with Dolly-derived items under CC-BY-SA-3.0.
