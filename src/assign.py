"""Stage 2b: assign included prompts to roles (§5, §6; DEVIATIONS.md 2026-12-12).

Included prompts ordered by (batch, draw_rank): ranks 1–300 are tasks (T001…T300), ranks 301–320 the
Arm E style pool, ranks 321–325 the pilot (excluded from all analyses). Source B: 40 tasks drawn from the
300 with numpy default_rng(SEED).choice(300, 40, replace=False).

Writes data/dataset/human_prompts.jsonl, data/dataset/briefs.jsonl, data/interim/style_pool.jsonl,
data/interim/pilot.jsonl, and data/source_b/ (briefs only, for the author).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA, INTERIM, N_SOURCE_B, N_STYLE_POOL, N_TASKS, SEED  # noqa: E402
from screen import load_done, status  # noqa: E402

DATASET = DATA / "dataset"
SRC_B = DATA / "source_b"
N_PILOT = 5


def included():
    recs = [r for r in load_done().values() if status(r, {}) == "included"]
    return sorted(recs, key=lambda r: (r["batch"], r["draw_rank"]))


def main():
    inc = included()
    if len(inc) < N_TASKS + N_STYLE_POOL:
        raise SystemExit(f"only {len(inc)} included; need {N_TASKS + N_STYLE_POOL}")
    tasks, pool, pilot = inc[:N_TASKS], inc[N_TASKS:N_TASKS + N_STYLE_POOL], inc[N_TASKS + N_STYLE_POOL:][:N_PILOT]
    src_b = set(np.random.default_rng(SEED).choice(N_TASKS, N_SOURCE_B, replace=False).tolist())
    DATASET.mkdir(parents=True, exist_ok=True)
    SRC_B.mkdir(parents=True, exist_ok=True)
    with open(DATASET / "human_prompts.jsonl", "w", encoding="utf-8") as fh, \
            open(DATASET / "briefs.jsonl", "w", encoding="utf-8") as fb:
        for i, r in enumerate(tasks):
            tid = f"T{i + 1:03d}"
            base = {"task_id": tid, "task_index": i, "session_id": r["session_id"], "source_b": i in src_b}
            fh.write(json.dumps({**base, "batch": r["batch"], "draw_rank": r["draw_rank"],
                                 "original_first_prompt": r["original"], "prompt": r["prompt"],
                                 "stripped_injected_block": r.get("stripped_injected_block", False),
                                 "screening": r["checks"]}, ensure_ascii=False) + "\n")
            fb.write(json.dumps({**base, "brief": r["brief"], "brief_meta": r["brief_meta"],
                                 "fidelity": r["checks"]["fidelity"]}, ensure_ascii=False) + "\n")
    for name, rows, prefix in (("style_pool", pool, "S"), ("pilot", pilot, "P")):
        with open(INTERIM / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"id": f"{prefix}{i + 1:02d}", "session_id": r["session_id"], "prompt": r["prompt"],
                                    "brief": r.get("brief")}, ensure_ascii=False) + "\n")
    # Source B: briefs only. The author must not see any AI-written prompt for these tasks.
    b_tasks = [(f"T{i + 1:03d}", tasks[i]["brief"]) for i in sorted(src_b)]
    with open(SRC_B / "BRIEFS_FOR_AUTHOR.md", "w", encoding="utf-8") as f:
        f.write("# Source B: write one prompt per brief\n\nFor each task, write the message you would type to a "
                "coding assistant, using only the brief. Put your prompts in `source_b_prompts.jsonl`, one line "
                "per task: {\"task_id\": \"T001\", \"prompt\": \"...\"}.\n\n")
        for tid, brief in b_tasks:
            f.write(f"## {tid}\n\n{brief}\n\n")
    print(f"tasks {len(tasks)}, style pool {len(pool)}, pilot {len(pilot)}, source B {len(b_tasks)}")


if __name__ == "__main__":
    main()
