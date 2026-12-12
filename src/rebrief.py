"""Re-run brief extraction and the brief fidelity check with WRITER_GUARD (DEVIATIONS.md, writer guard entry) for
every candidate that passed criteria 0–5 and 4. The original screening file is kept as screening_v1.jsonl; the
old brief is kept in each record as brief_v1. Resumable via data/interim/rebrief_cache.jsonl."""
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
import llm  # noqa: E402
import prompts as P  # noqa: E402
from config import INTERIM, SCREEN_MODEL, WORKER_MODEL  # noqa: E402

SCR, V1, CACHE = INTERIM / "screening.jsonl", INTERIM / "screening_v1.jsonl", INTERIM / "rebrief_cache.jsonl"
LEAK = re.compile(r"dpr_|AppData|PowerShell|Windows 11|win32|not a git repo", re.I)


def one(r):
    tag = {"stage": "rebrief", "session_id": r["session_id"]}
    b = llm.call(model=WORKER_MODEL, system=P.BRIEF_SYSTEM, user=r["prompt"], effort="high", tag={**tag, "check": "brief"})
    brief = b["text"].strip()
    f = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM, user=P.FIDELITY_TEMPLATE.format(prompt=r["prompt"], brief=brief),
                 effort="medium", json_schema=P.ANSWER_SCHEMA, tag={**tag, "check": "fidelity"})
    return {"session_id": r["session_id"], "brief": brief, "fidelity": f["structured"]["answer"],
            "brief_meta": {"call_id": b["call_id"], "stop_reason": b["stop_reason"], "models_served": b["models_served"],
                           "usage": b["usage"]}}


def main(workers=int(os.environ.get("DPR_WORKERS", "3"))):
    if not V1.exists():
        shutil.copy(SCR, V1)
    recs = [json.loads(l) for l in open(V1, encoding="utf-8")]
    cache = {c["session_id"]: c for c in map(json.loads, open(CACHE, encoding="utf-8"))} if CACHE.exists() else {}
    todo = [r for r in recs if r["checks"].get("c4") == "yes" and r["session_id"] not in cache]
    print(f"rebrief: {len(todo)} to do, {len(cache)} cached", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(one, r) for r in todo]):
            try:
                c = fu.result()
            except llm.UsageLimitError:
                ex.shutdown(cancel_futures=True)
                raise
            except Exception as e:
                print("  rebrief error:", repr(e)[:200], flush=True)
                continue
            cache[c["session_id"]] = c
            with open(CACHE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    missing = [r["session_id"] for r in recs if r["checks"].get("c4") == "yes" and r["session_id"] not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} candidates still lack a new brief; re-run")
    n_leak = 0
    with open(SCR, "w", encoding="utf-8") as out:
        for r in recs:
            if r["checks"].get("c4") == "yes":
                c = cache[r["session_id"]]
                r["brief_v1"], r["brief"], r["brief_meta"] = r.get("brief"), c["brief"], c["brief_meta"]
                r["checks"]["fidelity_v1"] = r["checks"].get("fidelity")
                r["checks"]["fidelity"] = c["fidelity"]
                r["excluded_at"] = None if c["fidelity"] == "yes" else "7.1_brief_fidelity"
                n_leak += bool(LEAK.search(c["brief"]))
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_pass = sum(c["fidelity"] == "yes" for c in cache.values())
    print(f"rebrief done: {len(cache)} briefs, {n_pass} pass fidelity, {n_leak} still mention sandbox details")


if __name__ == "__main__":
    try:
        main()
    except llm.UsageLimitError as e:
        print("USAGE LIMIT:", str(e)[:300], flush=True)
        sys.exit(75)
