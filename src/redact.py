"""Write a redacted copy of the dataset and raw call log for release (data/release/).
Replaces the author's account email, name, university and Windows username (which reaches worker responses via
Claude Code's injected environment block, see DEVIATIONS 2026-12-12T07:32Z). data/dataset is left
unchanged so the committed analyses stay reproducible. Usage: python src/redact.py"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = [*sorted((ROOT / "data" / "dataset").glob("*.jsonl")), ROOT / "data" / "logs" / "calls.jsonl"]
OUT = ROOT / "data" / "release"
# Terms live in data/redact_terms.json (gitignored) so the personal details are not committed:
# {"rules": [[regex, replacement], ...], "check": regex that must not match after redaction}. All case-insensitive.
TERMS = json.loads((ROOT / "data" / "redact_terms.json").read_text(encoding="utf-8"))
RULES = [(re.compile(p, re.I), r) for p, r in TERMS["rules"]]
CHECK = re.compile(TERMS["check"], re.I)

bad = 0
for src in SRC:
    dst = OUT / src.relative_to(ROOT / "data")
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8")
    counts = []
    for pat, rep in RULES:
        text, n = pat.subn(rep, text)
        counts.append(n)
    left = CHECK.findall(text)
    bad += len(left)
    dst.write_text(text, encoding="utf-8", newline="\n")
    print(f"{dst.relative_to(ROOT)}: replacements per rule {counts}; remaining {len(left)}")
sys.exit(1 if bad else 0)
