"""Stage 3: Arm A/E prompts (§7.2), same-task checks (§7.2) and worker responses (§7.3), one complete task
unit at a time. A unit (2 AI prompts, 2 same-task checks, 3 arms x 2 worker samples) is written to
data/interim/units/<id>.json only when every call succeeded, so any stopping point leaves balanced data.

Usage: python src/generate.py [--pilot] [--workers 6] [--limit N]
       python src/generate.py --source-b       (after the author writes data/source_b/source_b_prompts.jsonl)
       python src/generate.py --compile        (writes data/dataset/ai_prompts.jsonl, responses.jsonl, ...)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import llm  # noqa: E402
import prompts as P  # noqa: E402
from config import DATA, EXCLUDED_TASKS, INTERIM, SCREEN_MODEL, SEED, WORKER_MODEL  # noqa: E402

DATASET = DATA / "dataset"
UNITS = INTERIM / "units"
PILOT_UNITS = INTERIM / "pilot_units"
SRC_B = DATA / "source_b"
B_UNITS = INTERIM / "source_b_units"
N_SAMPLES = 2
N_FEWSHOT = 5


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def style_pool():
    return jl(INTERIM / "style_pool.jsonl")


def fewshot(task_index, pool):
    rng = np.random.default_rng(SEED + task_index)
    idx = rng.choice(len(pool), N_FEWSHOT, replace=False).tolist()
    return [pool[i] for i in idx]


def worker(prompt, tag):
    r = llm.call(model=WORKER_MODEL, system=P.WORKER_SYSTEM, user=prompt, effort="high", tag=tag)
    return {"response": r["text"], "call_id": r["call_id"], "utc": r["utc"], "models_served": r["models_served"],
            "stop_reason": r["stop_reason"], "usage": r["usage"], "wall_s": r["wall_s"]}


def same_task(a, b, tag):
    r = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM, user=P.SAME_TASK_TEMPLATE.format(a=a, b=b),
                 effort="medium", json_schema=P.ANSWER_SCHEMA, tag=tag)
    return {"answer": r["structured"]["answer"], "call_id": r["call_id"]}


def write_prompt(system, user, tag):
    r = llm.call(model=WORKER_MODEL, system=system, user=user, effort="high", tag=tag)
    return {"prompt": r["text"].strip(), "call_id": r["call_id"], "utc": r["utc"], "models_served": r["models_served"],
            "stop_reason": r["stop_reason"], "usage": r["usage"]}


def run_unit(t, pool, out_dir):
    """t: {id, task_index, prompt (human), brief}"""
    tid = t["id"]
    tag = {"stage": "generate", "task_id": tid}
    ex = fewshot(t["task_index"], pool)
    a = write_prompt(P.ARM_A_SYSTEM, t["brief"], {**tag, "step": "arm_A"})
    e = write_prompt(P.ARM_E_SYSTEM, P.arm_e_user(t["brief"], [x["prompt"] for x in ex]), {**tag, "step": "arm_E"})
    e["fewshot_ids"] = [x["id"] for x in ex]
    st = {"H_A": same_task(t["prompt"], a["prompt"], {**tag, "step": "same_task_HA"}),
          "H_E": same_task(t["prompt"], e["prompt"], {**tag, "step": "same_task_HE"})}
    prompts_by_arm = {"H": t["prompt"], "A": a["prompt"], "E": e["prompt"]}
    resp = []
    for arm, p in prompts_by_arm.items():
        for s in range(N_SAMPLES):
            resp.append({"arm": arm, "sample": s, "prompt": p,
                         **worker(p, {**tag, "step": "worker", "arm": arm, "sample": s})})
    unit = {"task_id": tid, "task_index": t["task_index"], "arm_A": a, "arm_E": e, "same_task": st,
            "responses": resp, "completed_utc": resp[-1]["utc"]}
    tmp = out_dir / f"{tid}.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(unit, f, ensure_ascii=False)
    os.replace(tmp, out_dir / f"{tid}.json")
    return unit


def run_b_unit(tid, b_prompt, a_prompt):
    tag = {"stage": "source_b", "task_id": tid}
    st = same_task(b_prompt, a_prompt, {**tag, "step": "same_task_BA"})
    resp = [{"arm": "B", "sample": s, "prompt": b_prompt,
             **worker(b_prompt, {**tag, "step": "worker", "arm": "B", "sample": s})} for s in range(N_SAMPLES)]
    unit = {"task_id": tid, "same_task_BA": st, "responses": resp}
    with open(B_UNITS / f"{tid}.json", "w", encoding="utf-8") as f:
        json.dump(unit, f, ensure_ascii=False)


def load_tasks(pilot):
    if pilot:
        return [{"id": r["id"], "task_index": 10_000 + i, "prompt": r["prompt"], "brief": r["brief"]}
                for i, r in enumerate(jl(INTERIM / "pilot.jsonl"))]
    hp = {r["task_id"]: r for r in jl(DATASET / "human_prompts.jsonl")}
    return [{"id": b["task_id"], "task_index": b["task_index"], "prompt": hp[b["task_id"]]["prompt"],
             "brief": b["brief"]} for b in jl(DATASET / "briefs.jsonl") if b["task_id"] not in EXCLUDED_TASKS]


def run(pilot, workers, limit):
    out_dir = PILOT_UNITS if pilot else UNITS
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = style_pool()
    todo = [t for t in load_tasks(pilot) if not (out_dir / f"{t['id']}.json").exists()][:limit]
    print(f"{'pilot' if pilot else 'main'}: {len(todo)} units to run", flush=True)
    t0, n_ok = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_unit, t, pool, out_dir): t for t in todo}
        for fu in as_completed(futs):
            try:
                fu.result()
                n_ok += 1
                if n_ok % 10 == 0:
                    print(f"  {n_ok}/{len(todo)} units ({time.time() - t0:.0f}s)", flush=True)
            except llm.UsageLimitError:
                ex.shutdown(cancel_futures=True)
                raise
            except Exception as e:
                with open(INTERIM / "unit_errors.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"task_id": futs[fu]["id"], "error": repr(e),
                                        "trace": traceback.format_exc()[-1500:]}) + "\n")
                print(f"  error in {futs[fu]['id']}: {e!r}"[:300], flush=True)
    print(f"done: {n_ok} units in {time.time() - t0:.0f}s", flush=True)
    return n_ok


def run_source_b(workers):
    B_UNITS.mkdir(parents=True, exist_ok=True)
    bp = {r["task_id"]: r["prompt"] for r in jl(SRC_B / "source_b_prompts.jsonl")}
    todo = []
    for tid, p in bp.items():
        u = UNITS / f"{tid}.json"
        if u.exists() and not (B_UNITS / f"{tid}.json").exists():
            todo.append((tid, p, json.load(open(u, encoding="utf-8"))["arm_A"]["prompt"]))
    print(f"source B: {len(todo)} units to run", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(run_b_unit, *x) for x in todo]):
            fu.result()


def compile_dataset():
    units = sorted((json.load(open(p, encoding="utf-8")) for p in UNITS.glob("T*.json")), key=lambda u: u["task_id"])
    with open(DATASET / "ai_prompts.jsonl", "w", encoding="utf-8") as fp, \
            open(DATASET / "responses.jsonl", "w", encoding="utf-8") as fr:
        for u in units:
            for arm in ("A", "E"):
                g = u[f"arm_{arm}"]
                fp.write(json.dumps({"task_id": u["task_id"], "arm": arm, "prompt": g["prompt"],
                                     "same_task_with_H": u["same_task"][f"H_{arm}"]["answer"],
                                     "fewshot_ids": g.get("fewshot_ids"), "call_id": g["call_id"], "utc": g["utc"],
                                     "models_served": g["models_served"], "stop_reason": g["stop_reason"]},
                                    ensure_ascii=False) + "\n")
            for r in u["responses"]:
                fr.write(json.dumps({"task_id": u["task_id"], "source": "A", **r}, ensure_ascii=False) + "\n")
        # Exploratory Arm L (src/arm_l.py); only for tasks whose main unit exists.
        main_ids = {u["task_id"] for u in units}
        for p in sorted((INTERIM / "arm_l").glob("T*.json")) if (INTERIM / "arm_l").exists() else []:
            u = json.load(open(p, encoding="utf-8"))
            if u["task_id"] not in main_ids:
                continue
            g = u["arm_L"]
            fp.write(json.dumps({"task_id": u["task_id"], "arm": "L", "prompt": g["prompt"],
                                 "same_task_with_H": u["same_task_HL"]["answer"], "matched": g["matched"],
                                 "target_words": g["target_words"], "n_attempts": len(g["attempts"]),
                                 "call_id": g["call_id"], "utc": g["utc"], "models_served": g["models_served"],
                                 "stop_reason": g["stop_reason"]}, ensure_ascii=False) + "\n")
            for r in u["responses"]:
                fr.write(json.dumps({"task_id": u["task_id"], "source": "A", **r}, ensure_ascii=False) + "\n")
        for p in sorted(B_UNITS.glob("T*.json")) if B_UNITS.exists() else []:
            u = json.load(open(p, encoding="utf-8"))
            for r in u["responses"]:
                fr.write(json.dumps({"task_id": u["task_id"], "source": "B", "same_task_with_A": u["same_task_BA"]["answer"],
                                     **r}, ensure_ascii=False) + "\n")
    if (SRC_B / "source_b_prompts.jsonl").exists():
        import shutil
        shutil.copy(SRC_B / "source_b_prompts.jsonl", DATASET / "source_b_prompts.jsonl")
    print(f"compiled {len(units)} units")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--source-b", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    try:
        if a.compile:
            compile_dataset()
        elif a.source_b:
            run_source_b(a.workers)
        else:
            run(a.pilot, a.workers, a.limit)
    except llm.UsageLimitError as e:
        print('USAGE LIMIT:', str(e)[:300], flush=True)
        sys.exit(75)
