"""§9.4 sensitivity: Binoculars scores for the Arm H (human) prompts. Needs a GPU (two 7B models), e.g. Google Colab.

In Colab (GPU runtime):
    !git clone https://github.com/ahans30/Binoculars && pip install -e ./Binoculars
    # upload data/dataset/human_prompts.jsonl, then:
    !python binoculars_colab.py human_prompts.jsonl binoculars.csv
Copy binoculars.csv back to data/interim/binoculars.csv and re-run src/analysis/run_analysis.py.

Uses the reference implementation's default observer/performer pair (Falcon-7B / Falcon-7B-instruct). A prompt
is flagged as AI-drafted if score < 0.8536432310785527 (low-FPR threshold); the analysis applies the threshold.
"""
import csv
import json
import sys

from binoculars import Binoculars

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
bino = Binoculars()
with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["task_id", "score"])
    for r in rows:
        w.writerow([r["task_id"], float(bino.compute_score(r["prompt"]))])
print(f"scored {len(rows)} prompts -> {dst}")
