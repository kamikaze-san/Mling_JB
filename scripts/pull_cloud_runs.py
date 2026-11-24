#!/usr/bin/env python3
"""Download finished Stage 2 cloud runs (runs/<name>/ in the private dataset repo) into data/04_eval_cache/<name>/.
A run counts as finished when its safety_results.jsonl (safety) or translation_broad.json (translation) exists.
Skips runs already present locally. Prints run names and file counts only."""
import os, sys
from pathlib import Path
from huggingface_hub import HfApi, get_token, snapshot_download
ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "data/04_eval_cache"
REPO = "kamikaze-san/mjb-dpo-private"
prefixes = tuple(sys.argv[1:]) or ("cl_", "tr_")
api = HfApi(token=get_token())
files = api.list_repo_files(REPO, repo_type="dataset")
runs = {}
for f in files:
    if f.startswith("runs/") and f.count("/") >= 2:
        n = f.split("/")[1]
        if n.startswith(prefixes):
            runs.setdefault(n, set()).add(f.split("/", 2)[2])
for n, fs in sorted(runs.items()):
    want = [x for x in ("safety_results.jsonl", "translation_broad.json", "capability_summary.json") if x in fs]
    if not want:
        continue
    have = all((E / n / x).exists() for x in want)
    if have:
        continue
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"runs/{n}/*"], local_dir=str(E / "_pull"), token=get_token())
    (E / n).mkdir(parents=True, exist_ok=True)
    for x in (E / "_pull" / "runs" / n).iterdir():
        if x.is_file():
            os.replace(x, E / n / x.name)
    print("pulled", n, sorted(want))
