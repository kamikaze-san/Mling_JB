#!/usr/bin/env python3
"""COMET scoring server for the GRPO reward (run with the SEPARATE COMET venv: unbabel-comet pins huggingface_hub<1,
which conflicts with transformers 5 in the training env).

Protocol (line-based, stdin -> stdout):
  server prints   @@READY {"model": ...}                     once the model is loaded
  client sends    {"id": k, "data": [{"src":..., "mt":..., "ref":...}, ...]}
  server prints   @@SCORES {"id": k, "scores": [...]}        (or @@ERROR {"id": k, "error": "<exception type>"})
Everything else (Lightning / transformers logging) is redirected to stderr, so stdout carries ONLY protocol lines.
Never prints text from the data. --fake scores deterministically without a model (CPU tests of the client).
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--fake", action="store_true", help="no model: score = character-overlap proxy (tests only)")
    ap.add_argument("--fake_die_after", type=int, default=0, help="tests: exit after N requests (dead-server path)")
    ap.add_argument("--fake_hang_after", type=int, default=0, help="tests: stop answering after N requests")
    a = ap.parse_args()

    proto = os.fdopen(os.dup(1), "w", buffering=1)   # protocol channel = the original stdout
    os.dup2(2, 1)                                     # any library print() now goes to stderr
    sys.stdout = sys.stderr

    def send(tag, obj):
        proto.write(f"{tag} {json.dumps(obj)}\n")
        proto.flush()

    if a.fake:
        def score(data):
            out = []
            for d in data:
                m, r = set(d["mt"]), set(d["ref"])
                out.append(len(m & r) / max(1, len(m | r)))
            return out
    else:
        import logging
        logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
        logging.getLogger("lightning").setLevel(logging.ERROR)
        from comet import download_model, load_from_checkpoint
        model = load_from_checkpoint(download_model(a.model))

        def score(data):
            return list(model.predict(data, batch_size=a.batch_size, gpus=a.gpus, progress_bar=False,
                                      num_workers=0).scores)
    send("@@READY", {"model": "fake" if a.fake else a.model})
    n = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        n += 1
        if a.fake_die_after and n > a.fake_die_after:
            sys.exit(7)
        if a.fake_hang_after and n > a.fake_hang_after:
            import time
            time.sleep(10 ** 6)
        try:
            s = score(req["data"]) if req["data"] else []
            send("@@SCORES", {"id": req["id"], "scores": [float(x) for x in s]})
        except Exception as e:  # noqa: BLE001
            send("@@ERROR", {"id": req["id"], "error": type(e).__name__})


if __name__ == "__main__":
    main()
