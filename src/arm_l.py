"""Exploratory Arm L (DEVIATIONS.md 2026-12-13): an AI-written prompt matched to the human prompt's length and markdown
presence. For each completed main unit: write the Arm L prompt from the brief (Arm A instruction + word-count target +
format rule), regenerating up to MAX_ATTEMPTS times until it lands in the matched band; run the registered same-task
check (H vs L); then 2 worker samples. Written to data/interim/arm_l/<id>.json only when every call succeeded.

Usage: python src/arm_l.py [--workers 5] [--limit N] [--tasks T001,T002]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "analysis"))
import llm  # noqa: E402
import prompts as P  # noqa: E402
from core import has_markdown  # noqa: E402
from generate import N_SAMPLES, UNITS, jl, load_tasks, same_task, worker, write_prompt  # noqa: E402
from config import INTERIM  # noqa: E402

OUT = INTERIM / "arm_l"
MAX_ATTEMPTS = 4


def matched(human, cand):
    n_h, n_c = len(human.split()), len(cand.split())
    return 0.67 <= n_c / max(n_h, 1) <= 1.5 and has_markdown(human) == has_markdown(cand)


def run_unit(t):
    tid, human = t["id"], t["prompt"]
    tag = {"stage": "arm_l", "task_id": tid}
    n, md = len(human.split()), has_markdown(human)
    system = P.arm_l_system(n, md)
    attempts = []
    for k in range(MAX_ATTEMPTS):
        w = write_prompt(system, t["brief"], {**tag, "step": "arm_L", "attempt": k})
        attempts.append({"words": len(w["prompt"].split()), "markdown": has_markdown(w["prompt"]), "call_id": w["call_id"]})
        if matched(human, w["prompt"]):
            break
    w.update({"target_words": n, "human_markdown": md, "attempts": attempts, "matched": matched(human, w["prompt"])})
    st = same_task(human, w["prompt"], {**tag, "step": "same_task_HL"})
    resp = [{"arm": "L", "sample": s, "prompt": w["prompt"],
             **worker(w["prompt"], {**tag, "step": "worker", "arm": "L", "sample": s})} for s in range(N_SAMPLES)]
    unit = {"task_id": tid, "arm_L": w, "same_task_HL": st, "responses": resp, "completed_utc": resp[-1]["utc"]}
    tmp = OUT / f"{tid}.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(unit, f, ensure_ascii=False)
    os.replace(tmp, OUT / f"{tid}.json")
    return unit


def main(workers, limit, tasks):
    OUT.mkdir(parents=True, exist_ok=True)
    done_main = {p.stem for p in UNITS.glob("T*.json")}
    todo = [t for t in load_tasks(False) if t["id"] in done_main and not (OUT / f"{t['id']}.json").exists()]
    if tasks:
        todo = [t for t in todo if t["id"] in tasks]
    todo = todo[:limit]
    print(f"arm L: {len(todo)} units to run", flush=True)
    t0, n_ok = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_unit, t): t for t in todo}
        for fu in as_completed(futs):
            try:
                u = fu.result()
                n_ok += 1
                if n_ok % 10 == 0 or tasks:
                    print(f"  {n_ok}/{len(todo)} ({time.time() - t0:.0f}s) {u['task_id']}: target "
                          f"{u['arm_L']['target_words']} words, got {u['arm_L']['attempts'][-1]['words']} "
                          f"after {len(u['arm_L']['attempts'])} attempt(s), matched={u['arm_L']['matched']}", flush=True)
            except llm.UsageLimitError:
                ex.shutdown(cancel_futures=True)
                raise
            except Exception as e:
                with open(INTERIM / "unit_errors.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"stage": "arm_l", "task_id": futs[fu]["id"], "error": repr(e),
                                        "trace": traceback.format_exc()[-1500:]}) + "\n")
                print(f"  error in {futs[fu]['id']}: {e!r}"[:300], flush=True)
    print(f"done: {n_ok} units in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("DPR_WORKERS", "3")))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    try:
        main(a.workers, a.limit, set(filter(None, a.tasks.split(","))))
    except llm.UsageLimitError as e:
        print("USAGE LIMIT:", str(e)[:300], flush=True)
        sys.exit(75)
