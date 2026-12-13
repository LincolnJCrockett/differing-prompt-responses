"""Write a copy of the dataset with whole tasks removed (exploratory writer-leak sensitivity).
Usage: python src/analysis/filter_dataset.py OUT_DIR (--confirmed | --regex)
--confirmed: the 6 tasks whose AI prompts were read and judged to leak the writer's sandbox (DEVIATIONS 2026-12-13T06:30Z).
--regex: every task where an Arm A or E prompt matches the sandbox regex and the human prompt does not (the 23 counted by run_all.py), plus the 6 confirmed."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "dataset"
CONFIRMED = {"T127", "T182", "T265", "T299", "T180", "T211"}
LEAK = re.compile(r"dpr_|AppData|PowerShell|Windows 11|win32|not a git repo", re.I)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def regex_tasks():
    human = {r["task_id"]: r["original_first_prompt"] for r in jl(DS / "human_prompts.jsonl")}
    return {r["task_id"] for r in jl(DS / "ai_prompts.jsonl")
            if r["arm"] in ("A", "E") and LEAK.search(r["prompt"]) and not LEAK.search(human.get(r["task_id"], ""))}


out, mode = Path(sys.argv[1]), sys.argv[2]
drop = CONFIRMED if mode == "--confirmed" else regex_tasks() | CONFIRMED
out.mkdir(parents=True, exist_ok=True)
for f in DS.glob("*.jsonl"):
    rows = [r for r in jl(f) if r.get("task_id") not in drop]
    with open(out / f.name, "w", encoding="utf-8", newline="\n") as g:
        for r in rows:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
(out / "excluded_tasks.json").write_text(json.dumps(sorted(drop)))
print(mode, len(drop), "tasks excluded:", sorted(drop))
