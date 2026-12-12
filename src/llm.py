"""Single-turn model calls through the Claude Code CLI in headless mode (DEVIATIONS.md, 2026-12-12).

Every call: fresh process, no tools, --safe-mode (no CLAUDE.md, skills, hooks, MCP, plugins),
Claude Code's system prompt replaced by ours, no session persistence, empty temporary working
directory, environment variables from any parent Claude Code session removed, and no
ANTHROPIC_API_KEY (so the call is billed to the subscription). Each call is appended to
data/logs/calls.jsonl.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone

from config import DATA

LOG_DIR = DATA / "logs"
CALL_LOG = LOG_DIR / "calls.jsonl"
MAX_OUTPUT_TOKENS = 16000
_PARENT_ENV_PREFIXES = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_PROJECT_DIR")
_DROP = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"}


class LLMError(RuntimeError):
    pass


class UsageLimitError(LLMError):
    """Subscription usage limit reached; the caller should stop and resume after the reset."""


def _env(raw_body_dir: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_PARENT_ENV_PREFIXES) and k not in _DROP}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
    if raw_body_dir:
        env["CLAUDE_CODE_ENABLE_TELEMETRY"] = "1"
        env["OTEL_LOG_RAW_API_BODIES"] = f"file:{raw_body_dir}"
    return env


def _claude_bin() -> str:
    path = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not path:
        raise LLMError("`claude` CLI not found")
    return path


def call(*, model: str, system: str, user: str, effort: str, json_schema: dict | None = None,
         tag: dict | None = None, raw_body_dir: str | None = None, timeout: int = 1200,
         retry_delays=(20, 90, 300)) -> dict:
    """One single-turn call. Returns a record with text, structured output, usage and metadata."""
    sandbox = tempfile.mkdtemp(prefix="dpr_")
    try:
        sp = os.path.join(sandbox, "system.md")
        with open(sp, "w", encoding="utf-8", newline="") as f:  # no \n -> \r\n translation on Windows
            f.write(system)
        args = [_claude_bin(), "-p", "--output-format", "json", "--model", model, "--effort", effort,
                "--tools", "", "--safe-mode", "--no-session-persistence", "--system-prompt-file", sp]
        if json_schema is not None:
            args += ["--json-schema", json.dumps(json_schema)]
        last = ""
        for attempt in range(len(retry_delays) + 1):
            t0 = time.time()
            # Bytes, not text mode: text mode on Windows rewrites \n as \r\n in the prompt.
            proc = subprocess.run(args, input=user.encode("utf-8"), capture_output=True, cwd=sandbox,
                                  timeout=timeout, env=_env(raw_body_dir))
            proc.stdout = proc.stdout.decode("utf-8", errors="replace")
            proc.stderr = proc.stderr.decode("utf-8", errors="replace")
            out = (proc.stdout or "").strip()
            try:
                data = json.loads(out) if out else None
            except json.JSONDecodeError:
                data = None
            msg = (str(data.get("result", "")) if isinstance(data, dict) else "") + (proc.stderr or "")
            failed = proc.returncode != 0 or not isinstance(data, dict) or data.get("is_error")
            # Only failed calls are checked: a successful reply may legitimately discuss rate limits.
            if failed and any(s in msg.lower() for s in ("usage limit", "limit reached", "hit your limit", "hour limit", "weekly limit",
                                                         "rate_limit", "rate limit")):
                raise UsageLimitError(msg[-500:])
            if not failed:
                structured = data.get("structured_output")
                if json_schema is not None and structured is None:
                    last = "structured output missing"
                else:
                    rec = {
                        "call_id": str(uuid.uuid4()),
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "model_requested": model,
                        "models_served": sorted((data.get("modelUsage") or {}).keys()),
                        "effort": effort,
                        "system": system, "user": user,
                        "text": (data.get("result") or ""),
                        "structured": structured,
                        "stop_reason": data.get("stop_reason"),
                        "subtype": data.get("subtype"),
                        "usage": data.get("usage"),
                        "model_usage": data.get("modelUsage"),
                        "duration_ms": data.get("duration_ms"),
                        "wall_s": round(time.time() - t0, 2),
                        "tag": tag or {},
                    }
                    LOG_DIR.mkdir(parents=True, exist_ok=True)
                    with open(CALL_LOG, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    return rec
            else:
                last = msg[-1500:] or f"exit {proc.returncode}"
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
        raise LLMError(f"call failed after retries: {last}")
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)
