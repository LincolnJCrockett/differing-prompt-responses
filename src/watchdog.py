"""Overnight watchdog: runs src/run_all.py and relaunches it (up to MAX_RESTARTS times) if it exits before the final
status line, e.g. after a crash or a failed stage. Every stage resumes, so a relaunch repeats no finished work.
Usage: python src/watchdog.py"""
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
STATUS = ROOT / "results" / "STATUS.md"
LOG = ROOT / "data" / "logs" / "watchdog.log"
MAX_RESTARTS = 3

for attempt in range(MAX_RESTARTS + 1):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC launch {attempt + 1}\n")
    rc = subprocess.run([PY, "-u", str(ROOT / "src" / "run_all.py")], cwd=ROOT).returncode
    finished = STATUS.exists() and "driver finished" in STATUS.read_text(encoding="utf-8")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC driver exited rc={rc} finished={finished}\n")
    if finished:
        sys.exit(0)
    time.sleep(60)
sys.exit(1)
