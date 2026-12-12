"""Stage 1b–2a: inclusion screening (§6 criteria 0–5), brief extraction and brief fidelity check (§7.1).

One record per candidate is appended to data/interim/screening.jsonl; candidates already recorded are skipped,
so the script can be stopped and resumed. Batches are processed in order; after each batch the number of
included prompts is counted, and the next batch is screened only if fewer than 320 have passed
(DEVIATIONS.md 2026-12-12). Prompts with a personal-data flag are screened but marked pending until the
author reviews them (criterion 5); they do not count toward the 320 until cleared.

Usage: python src/screen.py [--workers 4] [--max-batches N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
import filters as F  # noqa: E402
import llm  # noqa: E402
import prompts as P  # noqa: E402
from config import INTERIM, N_STYLE_POOL, N_TASKS, SCREEN_MODEL, WORKER_MODEL  # noqa: E402

OUT = INTERIM / "screening.jsonl"
PII_REVIEW = INTERIM / "pii_review.csv"   # author fills: session_id,decision (keep|exclude)
TARGET = N_TASKS + N_STYLE_POOL
_lock = threading.Lock()


def load_candidates():
    rows = []
    for path in (INTERIM / "first_prompts.jsonl", INTERIM / "first_prompts_expansion.jsonl"):
        if path.exists():
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                r.setdefault("batch", 1)
                rows.append(r)
    return sorted(rows, key=lambda r: (r["batch"], r["draw_rank"]))


def load_done():
    if not OUT.exists():
        return {}
    return {r["session_id"]: r for r in map(json.loads, open(OUT, encoding="utf-8"))}


def pii_decisions():
    if not PII_REVIEW.exists():
        return {}
    out = {}
    for line in open(PII_REVIEW, encoding="utf-8").read().splitlines()[1:]:
        sid, _, dec = line.partition(",")
        if dec.strip() in ("keep", "exclude"):
            out[sid.strip()] = dec.strip()
    return out


def status(rec, pii):
    """included | pending_pii | excluded"""
    if rec.get("excluded_at"):
        return "excluded"
    if rec["pii_flags"]:
        d = pii.get(rec["session_id"])
        return {"keep": "included", "exclude": "excluded"}.get(d, "pending_pii")
    return "included"


def screen_one(c):
    tag = {"stage": "screening", "session_id": c["session_id"]}
    rec = {"session_id": c["session_id"], "batch": c["batch"], "draw_rank": c["draw_rank"],
           "original": c.get("prompt"), "prompt": None, "pii_flags": [], "excluded_at": None, "checks": {}}

    def out(step):
        rec["excluded_at"] = step
        return rec

    if not c.get("prompt"):
        return out("0_no_first_prompt")
    p = F.strip_injected(c["prompt"])
    rec["prompt"] = p
    rec["stripped_injected_block"] = p != c["prompt"].strip()
    why = F.rule_exclusion(p)
    if why:
        return out(f"0b_{why}")
    if not F.is_english(p):
        return out("1_not_english")
    if not F.length_ok(p):
        return out("2_length")
    rec["pii_flags"] = F.pii_flags(p)

    r3 = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM, user=P.C3_TEMPLATE.format(prompt=p),
                  effort="medium", json_schema=P.C3_SCHEMA, tag={**tag, "check": "c3"})
    rec["checks"]["c3"] = r3["structured"]
    if r3["structured"]["human_typed"] != "yes":
        return out("0c_not_human_typed")
    if r3["structured"]["is_coding_request"] != "yes":
        return out("3_not_coding_request")

    r4 = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM, user=P.C4_TEMPLATE.format(prompt=p),
                  effort="medium", json_schema=P.ANSWER_SCHEMA, tag={**tag, "check": "c4"})
    rec["checks"]["c4"] = r4["structured"]["answer"]
    if r4["structured"]["answer"] != "yes":
        return out("4_needs_repository")

    rb = llm.call(model=WORKER_MODEL, system=P.BRIEF_SYSTEM, user=p, effort="high",
                  tag={**tag, "check": "brief"})
    rec["brief"] = rb["text"].strip()
    rec["brief_meta"] = {"call_id": rb["call_id"], "stop_reason": rb["stop_reason"],
                         "models_served": rb["models_served"], "usage": rb["usage"]}
    rf = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM,
                  user=P.FIDELITY_TEMPLATE.format(prompt=p, brief=rec["brief"]),
                  effort="medium", json_schema=P.ANSWER_SCHEMA, tag={**tag, "check": "fidelity"})
    rec["checks"]["fidelity"] = rf["structured"]["answer"]
    if rf["structured"]["answer"] != "yes":
        return out("7.1_brief_fidelity")
    return rec


def write(rec):
    with _lock, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=999)
    ap.add_argument("--limit", type=int, default=None, help="screen at most N candidates (testing)")
    a = ap.parse_args()
    if not (INTERIM / "first_prompts_expansion.jsonl").exists():
        import sample
        sample.expand()
    cands, done = load_candidates(), load_done()
    batches = sorted({c["batch"] for c in cands})
    for b in batches[:a.max_batches]:
        pii = pii_decisions()
        n_inc = sum(status(r, pii) == "included" for r in done.values())
        if n_inc >= TARGET:
            print(f"target reached before batch {b}: {n_inc} included")
            break
        todo = [c for c in cands if c["batch"] == b and c["session_id"] not in done][:a.limit]
        print(f"batch {b}: {len(todo)} candidates to screen ({n_inc} included so far)", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(screen_one, c): c for c in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    rec = fu.result()
                except llm.UsageLimitError as e:
                    print(f"USAGE LIMIT reached; stopping. Re-run to resume. ({e})", flush=True)
                    ex.shutdown(cancel_futures=True)
                    return
                except Exception as e:  # recorded nowhere; candidate is retried on the next run
                    print(f"  error on {futs[fu]['session_id']}: {e}", flush=True)
                    continue
                write(rec)
                done[rec["session_id"]] = rec
                if k % 25 == 0:
                    print(f"  {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    pii = pii_decisions()
    counts = {}
    for r in done.values():
        s = status(r, pii)
        key = r["excluded_at"] if s == "excluded" and r["excluded_at"] else s
        counts[key] = counts.get(key, 0) + 1
    print("SUMMARY:", json.dumps(dict(sorted(counts.items())), indent=1))
    pend = [r for r in done.values() if status(r, pii) == "pending_pii"]
    if pend:
        with open(INTERIM / "pii_pending.jsonl", "w", encoding="utf-8") as f:
            for r in sorted(pend, key=lambda r: (r["batch"], r["draw_rank"])):
                f.write(json.dumps({"session_id": r["session_id"], "flags": r["pii_flags"], "prompt": r["prompt"]},
                                   ensure_ascii=False) + "\n")
        print(f"{len(pend)} prompts await personal-data review: data/interim/pii_pending.jsonl")


if __name__ == "__main__":
    main()
