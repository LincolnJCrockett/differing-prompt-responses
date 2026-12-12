"""§7.4 manual verification: a random 30 items per screening check (seed 20261211), written as CSVs with a blank
`author_decision` column (yes/no). After filling them in, run with --score to report agreement.
Also writes the Pangram agreement sample (§9.4): 50 random Arm H prompts."""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA, INTERIM, SEED  # noqa: E402

OUT = DATA / "spotcheck"
N = 30


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def items():
    scr = jl(INTERIM / "screening.jsonl")
    checks = {
        "c3_coding_request": [(r["prompt"], "", r["checks"]["c3"]["is_coding_request"]) for r in scr if "c3" in r["checks"]],
        "c0c_human_typed": [(r["prompt"], "", r["checks"]["c3"]["human_typed"]) for r in scr if "c3" in r["checks"]],
        "c4_no_repo_needed": [(r["prompt"], "", r["checks"]["c4"]) for r in scr if "c4" in r["checks"]],
        "brief_fidelity": [(r["prompt"], r["brief"], r["checks"]["fidelity"]) for r in scr if "fidelity" in r["checks"]],
    }
    units = [json.load(open(p, encoding="utf-8")) for p in sorted((INTERIM / "units").glob("T*.json"))]
    hp = {r["task_id"]: r["prompt"] for r in jl(DATA / "dataset" / "human_prompts.jsonl")}
    if units:
        checks["same_task_HA"] = [(hp[u["task_id"]], u["arm_A"]["prompt"], u["same_task"]["H_A"]["answer"]) for u in units]
        checks["same_task_HE"] = [(hp[u["task_id"]], u["arm_E"]["prompt"], u["same_task"]["H_E"]["answer"]) for u in units]
    return checks


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in items().items():
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(rows), min(N, len(rows)), replace=False)
        with open(OUT / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item", "text_1", "text_2", "model_decision", "author_decision"])
            for k, i in enumerate(idx):
                w.writerow([k + 1, *rows[i], ""])
        print(f"{name}: {len(idx)} items")
    hp = jl(DATA / "dataset" / "human_prompts.jsonl")
    if hp:
        idx = np.random.default_rng(SEED).choice(len(hp), 50, replace=False)
        with open(OUT / "pangram_sample.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "prompt", "pangram_ai_likelihood", "pangram_label"])
            for i in sorted(idx):
                w.writerow([hp[i]["task_id"], hp[i]["prompt"], "", ""])
        print("pangram_sample: 50 prompts")


def score():
    for p in sorted(OUT.glob("*.csv")):
        if p.name.startswith("pangram"):
            continue
        rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["author_decision"].strip()]
        if rows:
            agree = sum(r["author_decision"].strip().lower() == r["model_decision"] for r in rows) / len(rows)
            print(f"{p.stem}: agreement {agree:.0%} on {len(rows)} items")


if __name__ == "__main__":
    score() if "--score" in sys.argv else write()
