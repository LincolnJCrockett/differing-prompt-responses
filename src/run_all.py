"""Overnight driver: runs every stage in order, waits out usage limits, retries failed units, and keeps
results/STATUS.md current. Safe to re-run: every stage resumes.

Stages: screen -> assign -> pilot (gate) -> generate -> compile -> judge -> analysis -> commit results.
"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
STATUS = ROOT / "results" / "STATUS.md"
LOG = ROOT / "data" / "logs" / "run_all.log"
USAGE_EXIT = 75
W = os.environ.get("DPR_WORKERS", "3")


def leaked(unit, arm):
    """AI-written prompt mentions sandbox details that the human prompt does not."""
    h = next(r["prompt"] for r in unit["responses"] if r["arm"] == "H")
    return bool(LEAK.search(unit[f"arm_{arm}"]["prompt"])) and not LEAK.search(h)
WAIT_S = 15 * 60
MAX_WAIT_S = 14 * 3600
LEAK = re.compile(r"dpr_|AppData|PowerShell|Windows 11|win32|not a git repo", re.I)
lines = []


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def note(msg):
    lines.append(f"- {now()}: {msg}")
    STATUS.parent.mkdir(exist_ok=True)
    STATUS.write_text("# Run status\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(msg, flush=True)


def stage(name, args):
    waited = 0
    while True:
        note(f"start **{name}**")
        with open(LOG, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {now()} {name}\n")
            lf.flush()
            rc = subprocess.run([PY, "-u", *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            note(f"done **{name}**")
            return True
        if rc == USAGE_EXIT and waited < MAX_WAIT_S:
            note(f"usage limit during {name}; waiting {WAIT_S // 60} min, then resuming")
            time.sleep(WAIT_S)
            waited += WAIT_S
            continue
        note(f"**{name} FAILED** (exit {rc}); see data/logs/run_all.log")
        return False


def pilot_gate():
    units = [json.load(open(p, encoding="utf-8")) for p in (ROOT / "data/interim/pilot_units").glob("*.json")]
    resp = [r for u in units for r in u["responses"]]
    if not resp:
        note("pilot produced no complete units; stopping for review")
        return False
    trunc = sum(r["stop_reason"] == "max_tokens" for r in resp) / len(resp)
    refuse = sum(r["stop_reason"] == "refusal" for r in resp) / len(resp)
    served = sorted({m for r in resp for m in r["models_served"]})
    secs = sorted(r["wall_s"] for r in resp)
    out_tok = sorted((r["usage"] or {}).get("output_tokens", 0) for r in resp)
    note(f"pilot: {len(units)} units, {len(resp)} worker responses; truncated {trunc:.0%}, refusals {refuse:.0%}, "
         f"models served {served}, median wall {secs[len(secs) // 2]:.0f}s, median output tokens "
         f"{out_tok[len(out_tok) // 2]}")
    leaks = sum(leaked(u, a) for u in units for a in "AE")
    note(f"pilot: AI-written prompts mentioning the writer's sandbox: {leaks}/{2 * len(units)}")
    if leaks:
        note("**pilot gate failed**: writer still leaks sandbox details; stopping for review")
        return False
    if served != ["claude-sonnet-5-5"]:
        note("**pilot gate failed**: unexpected model served; stopping for review")
        return False
    if trunc > 0.25 or refuse > 0.20:
        note("**pilot gate failed**: truncation > 25% or refusals > 20%; stopping for review")
        return False
    return True


def keep_awake():
    """Ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); released on exit."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    keep_awake()
    note("driver started")
    if not stage("screening", ["src/screen.py", "--workers", W]):
        return
    if not stage("re-brief with writer guard", ["src/rebrief.py"]):
        return
    if not stage("assign tasks", ["src/assign.py"]):
        return
    if not stage("pilot (5 units, excluded from analyses)", ["src/generate.py", "--pilot", "--workers", W]):
        return
    if not pilot_gate():
        return
    for attempt in range(3):  # re-runs pick up units that failed
        if not stage(f"generate units (pass {attempt + 1})", ["src/generate.py", "--workers", W]):
            return
    for attempt in range(2):  # exploratory Arm L (DEVIATIONS.md 2026-12-13)
        if not stage(f"arm L (pass {attempt + 1})", ["src/arm_l.py", "--workers", W]):
            return
    if not stage("second same-task judge (Opus 5.5)", ["src/same_task_opus.py", "--workers", W]):
        return
    n_units = len(list((ROOT / "data/interim/units").glob("T*.json")))
    units = [json.load(open(p, encoding="utf-8")) for p in (ROOT / "data/interim/units").glob("T*.json")]
    leaks = sum(leaked(u, a) for u in units for a in "AE")
    note(f"{n_units} of 300 task units complete; AI-written prompts mentioning the writer's sandbox: {leaks}")
    stage("compile dataset", ["src/generate.py", "--compile"])
    stage("zero-shot judge (S1c)", ["src/judge.py"])
    if stage("analysis", ["src/analysis/run_analysis.py"]):
        R = json.load(open(ROOT / "results/analysis.json", encoding="utf-8"))
        mc, p = R["manipulation_check"], R["primary"]
        note(f"manipulation check AUC {mc['auc']:.3f} ({'pass' if mc['passed'] else 'FAIL'}); "
             f"primary paired accuracy {p['paired_accuracy']:.3f}, 95% CI [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}], "
             f"permutation p {p['perm_p']:.4f}, n = {p['n_tasks']} tasks -> H1 "
             f"{'SUPPORTED' if p['H1_supported'] else 'NOT supported'}")
    if stage("exploratory analyses (Arm L, Opus filter)", ["src/analysis/run_exploratory.py"]):
        X = json.load(open(ROOT / "results/exploratory.json", encoding="utf-8"))
        if "arm_L" in X and "ci95" in X["arm_L"]["H_vs_L_all"]:
            note(f"arm L: H vs L paired accuracy {X['arm_L']['H_vs_L_all']['paired_accuracy']:.3f} "
                 f"(matched only: {X['arm_L']['H_vs_L_matched_only'].get('paired_accuracy', 'n/a')})")
    n_l = len(list((ROOT / "data/interim/arm_l").glob("T*.json")))
    note(f"arm L units complete: {n_l}")
    subprocess.run(["git", "add", "results"], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", "Overnight run: results, exploratory analyses and status\n\n"
                    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=ROOT)
    subprocess.run(["git", "push", "-q"], cwd=ROOT)
    note("driver finished; waiting on: Source B prompts (author), Binoculars scores, Pangram check, spot-checks")


if __name__ == "__main__":
    main()
