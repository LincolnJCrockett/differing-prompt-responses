"""Frozen experiment constants (pre-registration v1.1). Change only via DEVIATIONS.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
RESULTS = ROOT / "results"

SEED = 20261211

# Dataset (SWE-chat, SALT-NLP; odc-by). Pinned to the revision current at registration.
HF_REPO = "SALT-NLP/SWE-chat"
HF_REVISION = "202b071f18e03c79df5a7287565ce2ebc5ee7756"  # lastModified 2026-10-03

N_CANDIDATES = 800      # §6 candidate pool
N_TASKS = 300           # §6 target N
N_STYLE_POOL = 20       # §6 held-out style pool for Arm E
N_SOURCE_B = 40         # §5 symmetric control
MIN_WORDS, MAX_WORDS = 8, 400

WORKER_MODEL = "claude-sonnet-5-5"
SCREEN_MODEL = "claude-haiku-5-5"

# Added after registration (see DEVIATIONS.md):
JUDGE2_MODEL = "claude-opus-5-5"   # second same-task judge, all AI arms (2026-12-13, exploratory)
EXCLUDED_TASKS = {"T072"}          # worker output exceeds the 16k-token CLI limit; cannot complete (2026-12-13)
