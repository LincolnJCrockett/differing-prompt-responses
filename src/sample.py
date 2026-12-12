"""Stage 1a: draw the 800-session candidate pool and extract each session's first user prompt (§6).

Sampling frame: every session_id in sessions.parquet at the pinned revision, sorted lexicographically.
Draw: numpy default_rng(SEED).choice(n, 800, replace=False). The draw order is kept as the
random order used for "first 300 included tasks in random order".

Only the 37 MB sessions table is downloaded in full. The 6.4 GB conversations table is streamed:
only row groups whose session_id min/max statistics could contain a sampled session are read
(in practice ~1,070 of 1,161, because sessions are not clustered), only the needed columns, and
only matching rows are kept. Nothing else is written to disk.

First user prompt: the lowest-turn_number row with turn_type == 'user_prompt' and
is_continuation == False ("This session is being continued..." messages are harness-generated).
Sessions with no such row are counted as excluded at step 0.
"""
import bisect
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from dotenv import load_dotenv
from huggingface_hub import HfFileSystem, hf_hub_download

sys.path.insert(0, os.path.dirname(__file__))
from config import HF_REPO, HF_REVISION, INTERIM, N_CANDIDATES, RAW, ROOT, SEED  # noqa: E402

COLS = ["session_id", "turn_number", "turn_type", "is_continuation", "content", "language", "agent", "prompt_intent"]


def frame_ids(token):
    sess_path = hf_hub_download(HF_REPO, "sessions.parquet", repo_type="dataset", revision=HF_REVISION,
                                token=token, local_dir=RAW)
    return sorted(pd.read_parquet(sess_path, columns=["session_id"])["session_id"].unique())


def main():
    """Batch 1 (pre-registered draw)."""
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    RAW.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    ids = frame_ids(token)
    rng = np.random.default_rng(SEED)
    draw = rng.choice(len(ids), size=N_CANDIDATES, replace=False)
    sample = pd.DataFrame({"draw_rank": range(N_CANDIDATES), "session_id": [ids[i] for i in draw]})
    sample.to_csv(INTERIM / "sample_800.csv", index=False)
    print(f"frame: {len(ids):,} sessions; drew {len(sample)}")
    extract(sample, token, INTERIM / "first_prompts.jsonl", batch=1)


def expand():
    """Batches 2+ (DEVIATIONS.md 2026-12-12): remaining sessions, sorted, permuted with SEED + 1, in blocks
    of 800. First prompts for all remaining sessions are extracted in one streaming pass."""
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    ids = frame_ids(token)
    b1 = set(pd.read_csv(INTERIM / "sample_800.csv").session_id)
    remaining = sorted(set(ids) - b1)
    perm = np.random.default_rng(SEED + 1).permutation(len(remaining))
    order = [remaining[i] for i in perm]
    sample = pd.DataFrame({"session_id": order})
    sample["batch"] = 2 + sample.index // N_CANDIDATES
    sample["draw_rank"] = sample.index % N_CANDIDATES
    print(f"expansion frame: {len(order):,} sessions in {sample.batch.max() - 1} batches")
    extract(sample, token, INTERIM / "first_prompts_expansion.jsonl", batch=None)


def extract(sample, token, out_path, batch):
    wanted = set(sample.session_id)
    # Selective read of conversations.parquet
    fs = HfFileSystem(token=token)
    pf = pq.ParquetFile(fs.open(f"datasets/{HF_REPO}@{HF_REVISION}/conversations.parquet", "rb",
                                block_size=16 * 2**20))
    md = pf.metadata
    si = pf.schema_arrow.names.index("session_id")
    lo_hi = []
    for g in range(md.num_row_groups):
        s = md.row_group(g).column(si).statistics
        lo_hi.append((s.min, s.max) if s is not None and s.has_min_max else (None, None))
    sw = sorted(wanted)

    def may_contain(lo, hi):
        if lo is None:
            return True
        j = bisect.bisect_left(sw, lo)
        return j < len(sw) and sw[j] <= hi

    groups = [g for g, (lo, hi) in enumerate(lo_hi) if may_contain(lo, hi)]
    print(f"reading {len(groups)} of {md.num_row_groups} row groups")

    t0, parts = time.time(), []
    for k, g in enumerate(groups):
        tbl = pf.read_row_group(g, columns=COLS).to_pandas()
        tbl = tbl[tbl.session_id.isin(wanted) & (tbl.turn_type == "user_prompt")]
        if len(tbl):
            parts.append(tbl)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(groups)} row groups, {time.time() - t0:.0f}s")
    prompts = pd.concat(parts) if parts else pd.DataFrame(columns=COLS)

    # 3. First non-continuation user prompt per session
    prompts = prompts[~prompts.is_continuation.fillna(False).astype(bool)]
    first = prompts.sort_values("turn_number").groupby("session_id", as_index=False).first()
    out = sample.merge(first, on="session_id", how="left")
    if "batch" not in out:
        out["batch"] = batch
    out = out.sort_values(["batch", "draw_rank"])
    n_none = int(out.content.isna().sum())
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out.itertuples(index=False):
            f.write(json.dumps({
                "batch": int(r.batch), "draw_rank": int(r.draw_rank), "session_id": r.session_id,
                "prompt": None if pd.isna(r.content) else r.content,
                "turn_number": None if pd.isna(r.turn_number) else int(r.turn_number),
                "dataset_language": None if pd.isna(r.language) else r.language,
                "agent": None if pd.isna(r.agent) else r.agent,
                "prompt_intent": None if pd.isna(r.prompt_intent) else r.prompt_intent,
            }, ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f}s: {len(out) - n_none} sessions with a first user prompt, "
          f"{n_none} with none (excluded at step 0)")


if __name__ == "__main__":
    expand() if "--expand" in sys.argv else main()
