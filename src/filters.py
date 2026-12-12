"""Deterministic inclusion steps: criterion 0 (human authorship, rule part), 1 (English), 2 (length),
and the personal-data flagger for criterion 5 (pre-registration §6 and DEVIATIONS.md 2026-12-12)."""
from __future__ import annotations

import re

from lingua import Language, LanguageDetectorBuilder

from config import MAX_WORDS, MIN_WORDS

# 0a. Delimited blocks inserted automatically by coding tools (removed; rest kept verbatim).
INJECTED_TAGS = ("environment_context", "INSTRUCTIONS", "user_instructions", "timestamp", "current_date",
                 "system-reminder")
_INJ = re.compile(r"<(" + "|".join(map(re.escape, INJECTED_TAGS)) + r")>.*?</\1>", re.S)

# 0b. Evidently not human-typed (excluded, not edited).
_PLAN = re.compile(r"^\s*Implement the following plan", re.I)
_ORCH = re.compile(r"^\s*\[(delegate|dispatch)", re.I)
_CMD = re.compile(r"<command-name>|^\s*/[\w:-]+(\s|$)")

_CODE = re.compile(r"```.*?(```|$)", re.S)
_detector = None


def strip_injected(p: str) -> str:
    return _INJ.sub("", p).strip()


def rule_exclusion(p: str) -> str | None:
    """Return the reason for exclusion under criterion 0b, or None."""
    if _PLAN.search(p):
        return "plan_mode_handover"
    if _ORCH.search(p):
        return "agent_orchestration"
    if _CMD.search(p):
        return "slash_command"
    return None


def is_english(p: str) -> bool:
    global _detector
    if _detector is None:
        _detector = LanguageDetectorBuilder.from_all_languages().build()
    text = _CODE.sub(" ", p).strip()
    if not text:
        return False
    return _detector.detect_language_of(text) == Language.ENGLISH


def word_count(p: str) -> int:
    return len(p.split())


def length_ok(p: str) -> bool:
    return MIN_WORDS <= word_count(p) <= MAX_WORDS


# 5. Personal-data flagger (flagged prompts go to the author for manual review).
PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    "url_credentials": re.compile(r"\w+://[^/\s:@]+:[^/\s@]+@"),
    "api_key": re.compile(r"\b(sk-[\w-]{16,}|sk-ant-[\w-]{16,}|ghp_\w{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|"
                          r"xox[bpas]-[\w-]{10,}|AIza[\w-]{30,}|hf_\w{20,})"),
    "high_entropy": re.compile(r"\b(?=[A-Za-z0-9+/_-]*\d)(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{40,}\b"),
    "home_path": re.compile(r"(/Users/|/home/|C:\\Users\\)[^/\\\s]+", re.I),
}


def pii_flags(p: str) -> list[str]:
    return [k for k, rx in PII_PATTERNS.items() if rx.search(p)]
