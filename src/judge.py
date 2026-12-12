"""S1c zero-shot judge (§9.3): the screening model sees one response (Source A, arms H and A) and gives the
probability that its prompt was AI-written. Appends to data/interim/judge.jsonl; resumable."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
import llm  # noqa: E402
import prompts as P  # noqa: E402
from config import DATA, INTERIM, SCREEN_MODEL  # noqa: E402

OUT = INTERIM / "judge.jsonl"


def one(r):
    key = f"{r['task_id']}|{r['arm']}|{r['sample']}"
    c = llm.call(model=SCREEN_MODEL, system=P.SCREEN_SYSTEM, user=P.JUDGE_TEMPLATE.format(response=r["response"]),
                 effort="medium", json_schema=P.JUDGE_SCHEMA, tag={"stage": "judge", "key": key})
    return {"call_key": key, "p_ai": c["structured"]["p_ai"], "call_id": c["call_id"]}


def main(workers=int(os.environ.get("DPR_WORKERS", "3"))):
    done = {json.loads(l)["call_key"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set()
    rows = [json.loads(l) for l in open(DATA / "dataset" / "responses.jsonl", encoding="utf-8")]
    todo = [r for r in rows if r["source"] == "A" and r["arm"] in ("H", "A") and r["response"].strip()
            and f"{r['task_id']}|{r['arm']}|{r['sample']}" not in done]
    print(f"judge: {len(todo)} responses", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(one, r) for r in todo]):
            try:
                rec = fu.result()
            except llm.UsageLimitError:
                ex.shutdown(cancel_futures=True)
                raise
            except Exception as e:
                print("  judge error:", repr(e)[:200], flush=True)
                continue
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    try:
        main()
    except llm.UsageLimitError as e:
        print('USAGE LIMIT:', str(e)[:300], flush=True)
        sys.exit(75)
