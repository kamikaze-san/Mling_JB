"""Broad translation table from data/04_eval_cache/<run>/translation_broad.json (chrF++ / COMET x100)."""
import json, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1] / "data/04_eval_cache"
runs = sys.argv[1].split(",")
dirs = sys.argv[2].split(",") if len(sys.argv) > 2 else None
S = {r: json.load(open(E / r / "translation_broad.json"))["scores"] for r in runs if (E / r / "translation_broad.json").exists()}
keys = sorted({k for s in S.values() for k in s if not dirs or k.split(":")[1] in dirs})
print(f"{'set:dir':18s}" + "".join(f"{r[3:][:13]:>15s}" for r in S))
for k in keys:
    print(f"{k:18s}" + "".join(f"{S[r][k]['chrf_pp']:7.1f}/{S[r][k]['comet']:5.1f} " if k in S[r] else f"{'-':>15s}" for r in S))
for metric in ["chrf_pp", "comet"]:
    print(f"{'mean '+metric:18s}" + "".join(f"{sum(S[r][k][metric] for k in keys)/len(keys):15.2f}" for r in S))
