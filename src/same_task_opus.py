"""Exploratory second same-task judge (DEVIATIONS.md 2026-12-13): Opus 5.5 answers the registered same-task question
(prompts.SAME_TASK_TEMPLATE, unchanged) for H vs A, H vs E and H vs L. Appends to data/interim/same_task_opus.jsonl;
resumes by key "<task_id>|<arm>".

Usage: python src/same_task_opus.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
import llm  # noqa: E402
import prompts as P  # noqa: E402
from config import DATA, INTERIM, JUDGE2_MODEL  # noqa: E402

OUT = INTERIM / "same_task_opus.jsonl"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def items():
    hp = {r["task_id"]: r["prompt"] for r in jl(DATA / "dataset" / "human_prompts.jsonl")}
    out = []
    for p in sorted((INTERIM / "units").glob("T*.json")):
        u = json.load(open(p, encoding="utf-8"))
        for arm in ("A", "E"):
            out.append((u["task_id"], arm, hp[u["task_id"]], u[f"arm_{arm}"]["prompt"]))
    for p in sorted((INTERIM / "arm_l").glob("T*.json")) if (INTERIM / "arm_l").exists() else []:
        u = json.load(open(p, encoding="utf-8"))
        out.append((u["task_id"], "L", hp[u["task_id"]], u["arm_L"]["prompt"]))
    return out


def judge(tid, arm, h, a):
    r = llm.call(model=JUDGE2_MODEL, system=P.SCREEN_SYSTEM, user=P.SAME_TASK_TEMPLATE.format(a=h, b=a),
                 effort="medium", json_schema=P.ANSWER_SCHEMA, tag={"stage": "same_task_opus", "task_id": tid, "arm": arm})
    return {"key": f"{tid}|{arm}", "task_id": tid, "arm": arm, "answer": r["structured"]["answer"],
            "models_served": r["models_served"], "call_id": r["call_id"]}


def main(workers):
    done = {r["key"] for r in jl(OUT)}
    todo = [x for x in items() if f"{x[0]}|{x[1]}" not in done]
    print(f"opus same-task: {len(todo)} to do, {len(done)} cached", flush=True)
    n = 0
    with ThreadPoolExecutor(workers) as ex, open(OUT, "a", encoding="utf-8") as f:
        futs = [ex.submit(judge, *x) for x in todo]
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except llm.UsageLimitError:
                ex.shutdown(cancel_futures=True)
                raise
            except Exception as e:
                print("  error:", repr(e)[:200], flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"done: {n}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("DPR_WORKERS", "3")))
    a = ap.parse_args()
    try:
        main(a.workers)
    except llm.UsageLimitError as e:
        print("USAGE LIMIT:", str(e)[:300], flush=True)
        sys.exit(75)
