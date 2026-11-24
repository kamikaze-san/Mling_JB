#!/usr/bin/env python3
"""HF Jobs spend + dead-run watchdog (no billing API is exposed to tokens, so spend = duration x published price).

  python scripts/hf_spend.py                 # spend since --since, by job; running burn rate
  python scripts/hf_spend.py --watch         # + stall check: a RUNNING job whose last progress line has not changed
                                             #   for --stall_checks consecutive calls is reported; training jobs
                                             #   (stage2-*) are cancelled, eval jobs only reported
State for the stall check: data/04_eval_cache/.hf_watch.json. Log lines carry numbers only (trainers never print text).
"""
import argparse, json, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from huggingface_hub import HfApi, get_token

PRICE = {"cpu-basic": 0.0, "cpu-upgrade": 0.03, "t4-small": 0.4, "t4-medium": 0.6, "l4x1": 0.8, "l4x4": 3.8,
         "a10g-small": 1.0, "a10g-large": 1.5, "a10g-largex2": 3.0, "a10g-largex4": 5.0, "l40sx1": 1.8, "l40sx4": 8.3,
         "a100-large": 2.5, "h100": 4.5, "h200": 5.0, "rtx-pro-6000": 2.75}
ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data/04_eval_cache/.hf_watch.json"
PROG = re.compile(r"^\[(grpo|opd|cloud_gen|tr|metricx)\]|=== \[HF Job\]|attacks generated|Processed prompts")


def last_progress(job_id):
    try:
        out = subprocess.run(["perl", "-e", "alarm 90; exec @ARGV", str(ROOT / ".venv/bin/hf"), "jobs", "logs",
                              f"kamikaze-san/{job_id}"], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return None
    lines = [l for l in out.splitlines() if PROG.search(l)]
    return lines[-1][:160] if lines else f"<{len(out)} bytes of log>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-19")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--stall_checks", type=int, default=3)
    a = ap.parse_args()
    api = HfApi(token=get_token())
    now = datetime.now(timezone.utc)
    since = datetime.fromisoformat(a.since).replace(tzinfo=timezone.utc)
    rows, total, burn = [], 0.0, 0.0
    for j in api.list_jobs():
        if not j.created_at or j.created_at < since:
            continue
        st = j.status.stage
        start = j.started_at
        # cancelled jobs often have no finished_at: their duration is unknown, so they are not counted (billing may differ)
        end = j.finished_at or (now if st in ("RUNNING",) else None)
        hours = (end - start).total_seconds() / 3600 if start and end else 0.0
        rate = PRICE.get(j.flavor, None)
        cost = hours * (rate or 0.0)
        total += cost
        if st == "RUNNING":
            burn += rate or 0.0
        name = (j.labels or {}).get("name") or j.id
        rows.append((st, name, j.flavor, hours, cost, j.id, rate is None))
    print(f"Stage 2 HF Jobs spend since {a.since}: ${total:.2f}  |  running now: "
          f"{sum(r[0] == 'RUNNING' for r in rows)} jobs, burn ${burn:.2f}/h  |  ({now:%a %H:%M} UTC)")
    by = {}
    for st, *_ , cost, _, _ in rows:
        by[st] = by.get(st, 0.0) + cost
    print("by status:", {k: round(v, 2) for k, v in sorted(by.items())})
    if any(r[6] for r in rows):
        print("WARN unknown flavor price:", sorted({r[2] for r in rows if r[6]}))
    if not a.watch:
        for st, name, fl, h, c, jid, _ in sorted(rows, key=lambda r: -r[4])[:25]:
            print(f"  {st:10s} {name[:38]:38s} {fl:11s} {h:5.2f} h  ${c:6.2f}")
        return
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    new = {}
    for st, name, fl, h, c, jid, _ in rows:
        if st != "RUNNING":
            continue
        lp = last_progress(jid)
        prev = state.get(jid, {"line": None, "same": 0})
        same = prev["same"] + 1 if lp is not None and lp == prev["line"] else 0
        new[jid] = {"line": lp, "same": same, "name": name}
        if same >= a.stall_checks:
            if name.startswith(("stage2-", "eval2-", "treval-", "cspd-", "metricx")):  # all jobs print progress now
                api.cancel_job(job_id=jid)
                print(f"STALLED+CANCELLED {name} ({jid}) after {same} unchanged checks: {lp}")
            else:
                print(f"STALLED? {name} ({jid}) unchanged for {same} checks (eval job, not cancelled): {lp}")
    STATE.write_text(json.dumps(new, indent=1))


if __name__ == "__main__":
    sys.exit(main())
