"""Shared analysis machinery (pre-registration §9). All CV uses one fixed task->fold map:
GroupKFold(n_splits=5, shuffle=True, random_state=SEED) over the full list of main tasks."""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10: C -> alpha rename; C=1.0 kept as registered

SEED = 20261211
N_FOLDS = 5
N_BOOT = 10_000
N_PERM = 1_000


# ---------------------------------------------------------------- data
def jl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def load(dataset_dir):
    d = Path(dataset_dir)
    resp = pd.DataFrame(jl(d / "responses.jsonl"))
    prm = pd.DataFrame(jl(d / "ai_prompts.jsonl"))
    hp = pd.DataFrame(jl(d / "human_prompts.jsonl"))
    resp["valid"] = resp["stop_reason"].ne("refusal") & resp["response"].fillna("").str.strip().ne("")
    resp["truncated"] = resp["stop_reason"].eq("max_tokens")
    same = prm.pivot(index="task_id", columns="arm", values="same_task_with_H")
    return resp, prm, hp, same


def fold_map(task_ids):
    t = np.array(sorted(set(task_ids)))
    fm = {}
    for k, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(t, groups=t)):
        for i in te:
            fm[t[i]] = k
    return fm


# ---------------------------------------------------------------- featurizers
def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2)


def lr():
    return LogisticRegression(C=1.0, max_iter=5000)


_FENCE = re.compile(r"```.*?(```|$)", re.S)


def handcrafted(texts):
    """Appendix B features."""
    rows = []
    for t in texts:
        blocks = re.findall(r"```.*?(?:```|$)", t, re.S)
        code_chars = sum(len(b) for b in blocks)
        prose = _FENCE.sub(" ", t)
        code = "\n".join(blocks)
        first = re.split(r"(?<=[.!?])\s", prose.strip(), maxsplit=1)[0].lower() if prose.strip() else ""
        rows.append([
            len(t.split()),
            len(blocks),
            code_chars / max(len(t), 1),
            len(re.findall(r"^\s{0,3}#{1,6}\s", prose, re.M)),
            len(re.findall(r"^\s*(?:[-*+]|\d+\.)\s", prose, re.M)),
            prose.count("?"),
            int(bool(re.search(r"\bassum(e|ing|ption)|\bI'll assume", prose, re.I))),
            int(bool(re.search(r"\b(you want|you're asking|you'd like|you need|to (add|fix|create|implement|make))\b",
                               first))),
            len(re.findall(r"^\s*(#|//|--|/\*|\*)", code, re.M)),
            int(bool(re.search(r"\b(sorry|apolog|unfortunately|might|may not|I'm not sure|not certain)\b", prose,
                               re.I))),
        ])
    return np.array(rows, dtype=float)


def strip_markdown(t):
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", t, flags=re.M)
    t = re.sub(r"```[\w+-]*\n?", "", t)
    t = re.sub(r"(\*\*|__|\*|_|`)", "", t)
    return t


def has_markdown(t):
    return bool(re.search(r"^\s{0,3}#{1,6}\s|^\s*(?:[-*+]|\d+\.)\s|```", t, re.M))


# ---------------------------------------------------------------- CV with precomputed fold features
class FoldFeatures:
    """Fits the (label-independent) featurizer once per fold, so permutations only refit the classifier."""

    def __init__(self, texts, folds, kind="tfidf", X_dense=None):
        self.folds = np.asarray(folds)
        self.parts = []
        for k in range(N_FOLDS):
            tr, te = np.where(self.folds != k)[0], np.where(self.folds == k)[0]
            if kind == "tfidf":
                v = tfidf().fit([texts[i] for i in tr])
                Xtr, Xte = v.transform([texts[i] for i in tr]), v.transform([texts[i] for i in te])
            else:  # dense features (handcrafted / embeddings), standardized within fold
                s = StandardScaler().fit(X_dense[tr])
                Xtr, Xte = s.transform(X_dense[tr]), s.transform(X_dense[te])
            self.parts.append((tr, te, Xtr, Xte))

    def oof(self, y):
        y = np.asarray(y)
        p = np.full(len(y), np.nan)
        for tr, te, Xtr, Xte in self.parts:
            if len(set(y[tr])) < 2:
                continue
            p[te] = lr().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        return p


# ---------------------------------------------------------------- metrics
def task_scores(df, p):
    """Mean OOF probability per task x label (labels: 1 = AI-written prompt, 0 = human)."""
    d = df.assign(p=p).groupby(["task_id", "y"])["p"].mean().unstack()
    return d.dropna()


def paired_accuracy(ts):
    """Fraction of tasks with score(AI) > score(human); ties 0.5."""
    a, h = ts[1].to_numpy(), ts[0].to_numpy()
    return float(np.mean((a > h) + 0.5 * (a == h)))


def per_task_wins(ts):
    a, h = ts[1].to_numpy(), ts[0].to_numpy()
    return (a > h) + 0.5 * (a == h)


def bootstrap_ci(wins, n=None, seed=SEED):
    n = N_BOOT if n is None else n
    rng = np.random.default_rng(seed)
    w = np.asarray(wins, dtype=float)
    stats = w[rng.integers(0, len(w), size=(n, len(w)))].mean(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def auc(df, p):
    m = ~np.isnan(p)
    return float(roc_auc_score(df["y"].to_numpy()[m], p[m]))


def evaluate(df, ff, y=None):
    y = df["y"].to_numpy() if y is None else y
    p = ff.oof(y)
    ts = task_scores(df.assign(y=y), p)
    wins = per_task_wins(ts)
    return {"paired_accuracy": float(wins.mean()), "ci95": bootstrap_ci(wins), "n_tasks": int(len(ts)),
            "auc": auc(df.assign(y=y), p)}, p


def permutation_p(df, ff, observed, n=None, seed=SEED):
    """Swap the two labels within a random subset of task pairs, re-run the full CV, recompute paired accuracy."""
    n = N_PERM if n is None else n
    rng = np.random.default_rng(seed)
    tasks = df["task_id"].to_numpy()
    uniq = np.unique(tasks)
    y0 = df["y"].to_numpy()
    null = []
    for _ in range(n):
        flip = dict(zip(uniq, rng.random(len(uniq)) < 0.5))
        y = np.where([flip[t] for t in tasks], 1 - y0, y0)
        p = ff.oof(y)
        null.append(paired_accuracy(task_scores(df.assign(y=y), p)))
    null = np.array(null)
    return float((1 + np.sum(null >= observed)) / (1 + n)), null


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
