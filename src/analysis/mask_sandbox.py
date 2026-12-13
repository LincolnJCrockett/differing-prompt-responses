"""Exploratory (not pre-registered): mask worker-sandbox strings in responses, then rerun the analysis on the copy.
Usage: python src/analysis/mask_sandbox.py SRC_DATASET_DIR DST_DATASET_DIR"""
import json, re, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.copytree(src, dst, dirs_exist_ok=True)
PATS = [r"[A-Za-z]:\\[^\s`'\"]*", r"\S*dpr_\w*\S*", r"AppData", r"\bWindows( 11)?\b", r"\bPowerShell\b", r"\bpwsh\b",
        r"\b(?:Get|Set|Select|Where|ForEach|Sort|Measure|Format|Out|New|Remove|Test|Invoke|Write|Copy|Move|Join|Split|Resolve|Import|Export|Convert(?:To|From)?)-[A-Z]\w+", r"(?<![\w-])-(?:Pattern|Recurse|Filter|Path|LiteralPath|Include|Exclude|Property|File|Directory|Force|ErrorAction|Raw|Encoding|SimpleMatch|Context|First|Last)\b", r"\bFullName\b", r"\$env:\w+", r"\bwin32\b", r"not a git repo\w*"]
RX = re.compile("|".join(PATS), re.I)
n = 0
with open(dst / "responses.jsonl", "w", encoding="utf-8") as f:
    for line in open(src / "responses.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r["response"], k = RX.subn(" SANDBOXTOKEN ", r["response"])
        r["response"] = r["response"].replace(" SANDBOXTOKEN ", " ")
        n += k
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("masked", n, "spans")
