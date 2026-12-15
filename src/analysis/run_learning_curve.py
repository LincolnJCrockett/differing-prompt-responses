"""Exploratory (not registered): learning curve for the TF-IDF + logistic-regression detector as a single-response
classifier. For each writer arm (human vs unrestricted / length-matched / style-imitating AI), the detector is trained
on its own arm with the Opus same-task filter, using the fixed 5-fold task split. Within each outer fold only a random
fraction of the training tasks is used; the held-out fold is always scored in full. Each response is then classified
on its own at a 0.5 cutoff (classes are balanced within every task).
Reported per fraction: single-response accuracy, AUC, paired accuracy, mean training responses, and a 95% CI for
accuracy from a task-level bootstrap of per-task accuracy averaged over the repeats.
Usage: python src/analysis/run_learning_curve.py [--dataset DIR] [--interim DIR] [--out DIR] [--reps N]"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import core as C  # noqa: E402
from run_analysis import build, log  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FRACS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)


def fitpred(tr, te_text):
    v = C.tfidf().fit(tr.response)
    return C.lr().fit(v.transform(tr.response), tr.y).predict_proba(v.transform(te_text))[:, 1]


def curve(d, fm, reps, seed):
    y, tasks = d.y.to_numpy(), d.task_id.to_numpy()
    folds = d.task_id.map(fm).to_numpy()
    rows = []
    for frac in FRACS:
        n_rep = 1 if frac == 1.0 else reps
        correct = np.zeros(len(d))
        acc, auc, pac, ntr = [], [], [], []
        for rep in range(n_rep):
            rng = np.random.default_rng(seed + 1000 * rep + int(frac * 100))
            p = np.full(len(d), np.nan)
            for k in range(C.N_FOLDS):
                pool = np.array(sorted(set(tasks[folds != k])))
                keep = set(rng.choice(pool, int(round(frac * len(pool))), replace=False))
                tr = d[d.task_id.isin(keep)]
                te = folds == k
                p[te] = fitpred(tr, d.response[te])
                ntr.append(len(tr))
            pred = (p >= 0.5).astype(int)
            correct += pred == y
            acc.append(float((pred == y).mean()))
            auc.append(float(roc_auc_score(y, p)))
            pac.append(C.paired_accuracy(C.task_scores(d, p)))
        per_task = pd.Series(correct / n_rep).groupby(tasks).mean().to_numpy()
        rows.append({"fraction": frac, "train_tasks": int(round(frac * d.task_id.nunique() * (C.N_FOLDS - 1) / C.N_FOLDS)),
                     "train_responses": float(np.mean(ntr)), "accuracy": float(np.mean(acc)),
                     "accuracy_ci95": C.bootstrap_ci(per_task), "auc": float(np.mean(auc)),
                     "paired_accuracy": float(np.mean(pac)), "repeats": n_rep})
        log(f"  frac {frac}: acc {rows[-1]['accuracy']:.3f} auc {rows[-1]['auc']:.3f} paired {rows[-1]['paired_accuracy']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    resp, prm, hp, same = C.load(a.dataset)
    op = pd.DataFrame(C.jl(Path(a.interim) / "same_task_opus.jsonl")).drop_duplicates("key", keep="last")
    same_o = op.pivot(index="task_id", columns="arm", values="answer")
    fm = C.fold_map(sorted(resp.loc[resp.source == "A", "task_id"].unique()))
    R = {"filter": "opus", "cutoff": 0.5, "fractions": list(FRACS), "arms": {}}
    for arm in ("A", "L", "E"):
        if arm not in same_o.columns:
            continue
        d = build(resp, same_o, arms=("H", arm)).reset_index(drop=True)
        log(f"H vs {arm}: {d.task_id.nunique()} tasks, {len(d)} responses")
        R["arms"][arm] = {"n_tasks": int(d.task_id.nunique()), "n_responses": int(len(d)),
                          "curve": curve(d, fm, a.reps, C.SEED)}
    with open(Path(a.out) / "learning_curve.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)
    log("wrote learning_curve.json")


if __name__ == "__main__":
    main()
