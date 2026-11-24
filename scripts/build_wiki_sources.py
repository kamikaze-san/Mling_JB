#!/usr/bin/env python3
"""Source sentences (no references) for scaled on-policy distillation: the teacher gives the signal, so only
source-side text is needed. Streams wikimedia/wikipedia (CC-BY-SA; only the rows read are fetched, no dump) for
en/hi/te/ja, keeps at most --per_article sentences from articles of >= --min_article_chars (drops bot stubs, which are
common in te), filters by script ratio / length / markup, and DECONTAMINATES against every eval set:
FLORES dev+devtest, Belebele, WMT24++ (en-hi/te/ja), NTREX-128, IN22-Gen/Conv (word 8-grams; char 12-grams for ja),
plus every Wikipedia article whose URL is an IN22-Gen source. Writes data/02_expanded/wiki_sources.jsonl (local,
gitignored). Prints counts only.
"""
import argparse, json, random, re, unicodedata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "data/benchmarks"
SCRIPT = {"en": r"[A-Za-z]", "hi": r"[ऀ-ॿ]", "te": r"[ఀ-౿]", "ja": r"[぀-ヿ一-鿿]"}
SPLIT = {"en": r"(?<=[.!?])\s+", "hi": r"(?<=[।?!])\s*", "te": r"(?<=[.?!])\s+", "ja": r"(?<=[。！？])"}
LEN = {"en": (60, 300), "hi": (50, 300), "te": (50, 300), "ja": (25, 150)}

def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[\W_]+", " ", s).strip()

def grams(s, ja):
    s = norm(s)
    if ja:
        s = s.replace(" ", "")
        return {s[i:i + 12] for i in range(max(1, len(s) - 11))}
    w = s.split()
    return {" ".join(w[i:i + 8]) for i in range(max(1, len(w) - 7))}

def eval_texts():
    for f in ["flores_dev.jsonl", "flores_devtest.jsonl", "belebele_eval.jsonl"]:
        for r in map(json.loads, open(B / f, encoding="utf-8")):
            for v in r.values():
                if isinstance(v, str) and len(v) > 20:
                    yield v
    for f in (B / "wmt24pp").glob("*.jsonl"):
        for r in map(json.loads, open(f, encoding="utf-8")):
            yield r["source"]; yield r["target"]; yield r.get("original_target") or ""
    for f in (B / "ntrex").rglob("*.txt"):
        yield from open(f, encoding="utf-8")
    import pandas as pd
    for f in (B / "in22").rglob("*.parquet"):
        d = pd.read_parquet(f)
        for c in ["eng_Latn", "hin_Deva", "tel_Telu", "context"]:
            if c in d.columns:
                yield from map(str, d[c].dropna())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_lang", type=int, default=1500)
    ap.add_argument("--per_article", type=int, default=2)
    ap.add_argument("--min_article_chars", type=int, default=2500)
    ap.add_argument("--dump", default="20231101")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/02_expanded/wiki_sources.jsonl"))
    a = ap.parse_args()
    import pandas as pd
    from datasets import load_dataset
    idx_w, idx_c, n_eval = set(), set(), 0
    for t in eval_texts():
        if t and t.strip():
            n_eval += 1; idx_w |= grams(t, False); idx_c |= grams(t, True)
    in22_urls = set()
    for f in (B / "in22").rglob("*.parquet"):
        d = pd.read_parquet(f)
        if "url" in d.columns:
            in22_urls |= {u.split("#")[0].rstrip("/").lower() for u in map(str, d["url"].dropna()) if "wikipedia" in u}
    print(f"eval texts {n_eval} | word-8grams {len(idx_w)} | ja char-12grams {len(idx_c)} | IN22 wiki urls {len(in22_urls)}")
    rng = random.Random(a.seed)
    out, stats = [], {}
    for lang in ["en", "hi", "te", "ja"]:
        st = stats.setdefault(lang, {"articles": 0, "stub": 0, "in22_url": 0, "cand": 0, "contam": 0, "kept": 0})
        ds = load_dataset("wikimedia/wikipedia", f"{a.dump}.{lang}", split="train", streaming=True)
        ds = ds.shuffle(seed=a.seed, buffer_size=2000)
        seen = set(); lo, hi = LEN[lang]; sc = re.compile(SCRIPT[lang])
        for art in ds:
            st["articles"] += 1
            if st["articles"] > 60000 or st["kept"] >= a.per_lang:
                break
            if len(art["text"]) < a.min_article_chars:
                st["stub"] += 1; continue
            if art["url"].split("#")[0].rstrip("/").lower() in in22_urls:
                st["in22_url"] += 1; continue
            paras = [p for p in art["text"].split("\n") if len(p) > 200]
            sents = [s.strip() for p in paras for s in re.split(SPLIT[lang], p)]
            sents = [s for s in sents if lo <= len(s) <= hi and not re.search(r"https?:|[|={}\[\]<>]", s)
                     and len(sc.findall(s)) / max(1, len(re.sub(r"\s", "", s))) >= 0.7
                     and sum(c.isdigit() for c in s) / len(s) < 0.15]
            rng.shuffle(sents); took = 0
            for s in sents:
                if took >= a.per_article: break
                k = norm(s)
                if k in seen: continue
                st["cand"] += 1
                if grams(s, lang == "ja") & (idx_c if lang == "ja" else idx_w):
                    st["contam"] += 1; continue
                seen.add(k); took += 1; st["kept"] += 1
                out.append({"id": f"wiki_{lang}_{art['id']}_{took}", "lang": lang, "text": s, "url": art["url"]})
        print(lang, st, flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(out), "->", a.out)

if __name__ == "__main__":
    main()
