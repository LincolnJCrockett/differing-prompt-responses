"""Exploratory analyses added after registration (DEVIATIONS.md, 2026-12-13). Not confirmatory.
  1. Arm L (length- and format-matched AI prompts): H vs L detector (registered pipeline), on all L and on matched L;
     transfer of the H-vs-A detector to H vs L.
  2. Second same-task judge (Opus 5.5): agreement with the registered judge; primary, H-vs-E and H-vs-L re-run with the
     Opus filter.
  3. Sensitivity: primary excluding tasks whose AI prompts leaked the writer's sandbox (manual list).
Usage: python src/analysis/run_exploratory.py [--dataset DIR] [--out DIR] [--fast]"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import core as C  # noqa: E402
from run_analysis import build, log, run_tfidf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Manually classified (2026-12-13): AI prompts asserting the developer uses Windows/PowerShell, or naming the
# writer's temp folder, where the human prompt does not. Generic cross-platform mentions are not counted.
WRITER_LEAK_TASKS = {"T127", "T182", "T265", "T299", "T180", "T211"}


def transfer(d_train, d_test, fm):
    probs = np.full(len(d_test), np.nan)
    for k in range(C.N_FOLDS):
        tr = d_train[d_train.task_id.map(fm) != k]
        te = np.where(d_test.task_id.map(fm) == k)[0]
        if len(te) == 0:
            continue
        v = C.tfidf().fit(tr.response)
        probs[te] = C.lr().fit(v.transform(tr.response), tr.y).predict_proba(v.transform(d_test.response.iloc[te]))[:, 1]
    ts = C.task_scores(d_test, probs)
    wins = C.per_task_wins(ts)
    return {"paired_accuracy": float(wins.mean()), "ci95": C.bootstrap_ci(wins), "n_tasks": int(len(ts)),
            "auc": C.auc(d_test, probs)}


def arm_block(resp, same, fm, arm, perm=True, tasks=None):
    d = build(resp, same, arms=("H", arm), tasks=tasks)
    if d.task_id.nunique() < 10:
        return {"n_tasks": int(d.task_id.nunique()), "note": "too few tasks"}
    r, _ = run_tfidf(d, fm, perm=perm)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.fast:
        C.N_PERM, C.N_BOOT = 50, 500
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resp, prm, hp, same = C.load(a.dataset)
    fm = C.fold_map(sorted(resp.loc[resp.source == "A", "task_id"].unique()))
    R = {"note": "Exploratory analyses added after registration; see DEVIATIONS.md."}

    # prompt lengths and formatting by arm
    hw = hp.set_index("task_id").prompt
    lens = {"H": {"median_words": float(hw.str.split().str.len().median()),
                  "markdown_share": float(hw.map(C.has_markdown).mean())}}
    for arm, g in prm.groupby("arm"):
        lens[arm] = {"median_words": float(g.prompt.str.split().str.len().median()),
                     "markdown_share": float(g.prompt.map(C.has_markdown).mean()), "n": int(len(g))}
    R["prompt_lengths"] = lens

    # ---- 1. Arm L
    if "L" in same.columns:
        log("arm L")
        L = prm[prm.arm == "L"].set_index("task_id")
        matched = set(L.index[L.matched.astype(bool)])
        d_a = build(resp, same)
        d_l = build(resp, same, arms=("H", "L"))
        R["arm_L"] = {
            "n_generated": int(len(L)), "matched_rate": float(L.matched.mean()),
            "median_attempts": float(L.n_attempts.median()),
            "same_task_yes_rate": float((same["L"].dropna() == "yes").mean()),
            "H_vs_L_all": arm_block(resp, same, fm, "L"),
            "H_vs_L_matched_only": arm_block(resp, same, fm, "L", tasks=matched),
            "transfer_HA_to_HL": transfer(d_a, d_l, fm) if len(d_l) else None,
            "transfer_HA_to_HL_matched": transfer(d_a, d_l[d_l.task_id.isin(matched)].reset_index(drop=True), fm)
            if len(d_l) else None,
        }
        log("arm L done", R["arm_L"]["H_vs_L_all"])

    # ---- 2. Opus same-task judge
    jp = Path(a.interim) / "same_task_opus.jsonl"
    if jp.exists():
        log("opus filter")
        op = pd.DataFrame(C.jl(jp)).drop_duplicates("key", keep="last")
        same_o = op.pivot(index="task_id", columns="arm", values="answer")
        agree = {}
        for arm in same_o.columns:
            both = pd.concat([same[arm], same_o[arm]], axis=1, keys=["haiku", "opus"]).dropna()
            agree[arm] = {"n": int(len(both)), "haiku_yes": float((both.haiku == "yes").mean()),
                          "opus_yes": float((both.opus == "yes").mean()),
                          "agreement": float((both.haiku == both.opus).mean()),
                          "haiku_no_opus_yes": int(((both.haiku == "no") & (both.opus == "yes")).sum()),
                          "haiku_yes_opus_no": int(((both.haiku == "yes") & (both.opus == "no")).sum())}
        R["same_task_judges"] = agree
        R["opus_filter"] = {"H_vs_A_primary_pipeline": arm_block(resp, same_o, fm, "A")}
        if "E" in same_o.columns:
            R["opus_filter"]["H_vs_E_retrained"] = arm_block(resp, same_o, fm, "E", perm=False)
            R["opus_filter"]["transfer_HA_to_HE"] = transfer(build(resp, same_o), build(resp, same_o, arms=("H", "E")), fm)
        if "L" in same_o.columns and "L" in same.columns:
            R["opus_filter"]["H_vs_L_all"] = arm_block(resp, same_o, fm, "L")
            R["opus_filter"]["H_vs_L_matched_only"] = arm_block(resp, same_o, fm, "L", tasks=matched)
        log("opus done", R["opus_filter"]["H_vs_A_primary_pipeline"])

    # ---- 3. writer-leak sensitivity
    d = build(resp, same)
    R["exclude_writer_leak_tasks"] = arm_block(resp, same, fm, "A", perm=False,
                                               tasks=set(d.task_id) - WRITER_LEAK_TASKS)
    R["exclude_writer_leak_tasks"]["excluded"] = sorted(WRITER_LEAK_TASKS & set(d.task_id))

    with open(out / "exploratory.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=float)
    log("wrote", out / "exploratory.json")


if __name__ == "__main__":
    main()
