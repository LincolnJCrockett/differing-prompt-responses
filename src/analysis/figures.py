"""Figures for the analysis. Usage:
python src/analysis/figures.py --results results/interim_n250 [--masked results/interim_n250_masked] [--dataset data/dataset]
Writes PNG (300 dpi) and PDF to <results>/figures/. Recomputes out-of-fold scores with the registered pipeline."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import core as C  # noqa: E402
from run_analysis import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# Palette (validated: slots 1-3, all pairs, light surface). Identity is fixed across every figure.
AI, EV, HU = "#257de0", "#f47230", "#00b894"  # Arm A, Arm E, human prompt
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def fig_detectors(R, M, out):
    rows = [  # (label, result, colour)
        ("The prompts themselves", R["manipulation_check"], REF),
        ("Word n-grams (primary)", R["primary"], AI),
        ("Sentence embeddings", R["S1"].get("b_embeddings"), AI),
        ("10 style features", R["S1"]["a_handcrafted"], AI),
        ("Markdown removed", R["S2"]["iii_markdown_stripped"], AI),
        ("Sandbox strings removed", M["primary"] if M else None, AI),
        ("One sample per prompt", R["sensitivity"]["one_sample_per_prompt"], AI),
        ("Detector trained on H vs A", R["S3"]["transfer_HA_to_HE"], EV),
        ("Detector retrained on H vs E", R["S3"]["retrained_HE"], EV),
    ]
    rows = [r for r in rows if r[1] and "ci95" in r[1]]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1].astype(float)
    y[[i for i, r in enumerate(rows) if r[2] == EV]] -= 0.5  # gap before the evasion group
    y[0] += 0.5  # gap after the prompt-level reference
    for yi, (lab, r, col) in zip(y, rows):
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r["paired_accuracy"], yi, s=64, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(1.065, yi, f"{r['paired_accuracy']:.2f}", va="center", ha="right", color=INK, fontsize=9.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0.5, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(0.505, y.max() + 0.75, "chance", color=INK2, fontsize=9, va="bottom")
    ax.set_xlim(0.45, 1.07)
    ax.set_ylim(y.min() - 0.7, y.max() + 1.2)
    ax.set_xlabel("Paired accuracy (95% CI): share of tasks where the AI-prompt response scores higher")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", lw=2, markersize=7, markeredgecolor="white") for c in (AI, EV)]
    ax.legend(h, ["Human vs AI-written prompt (H vs A)", "Human vs style-imitating AI prompt (H vs E)"],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=9, handletextpad=0.4,
              columnspacing=1.2, labelcolor=INK2)
    ax.set_title("Responses reveal who wrote the prompt", pad=30)
    save(fig, out, "fig1_detectors")


def oof_scores(resp, same, fm):
    d = build(resp, same)
    ff = C.FoldFeatures(list(d.response), d.task_id.map(fm).to_numpy(), "tfidf")
    ts_a = C.task_scores(d, ff.oof(d.y.to_numpy()))
    de = build(resp, same, arms=("H", "E"))
    probs = np.full(len(de), np.nan)
    for k in range(C.N_FOLDS):
        tr = d[d.task_id.map(fm) != k]
        te = np.where(de.task_id.map(fm) == k)[0]
        v = C.tfidf().fit(tr.response)
        probs[te] = C.lr().fit(v.transform(tr.response), tr.y).predict_proba(v.transform(de.response.iloc[te]))[:, 1]
    return d, ts_a, C.task_scores(de, probs)


def fig_paired(ts_a, ts_e, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharex=True, sharey=True)
    for ax, ts, col, ttl, lab in [(axes[0], ts_a, AI, "Human vs AI-written prompt", "AI-written prompt"),
                                  (axes[1], ts_e, EV, "Human vs style-imitating AI prompt", "style-imitating prompt")]:
        h, a = ts[0].to_numpy(), ts[1].to_numpy()
        ax.fill_between([0, 1], [0, 1], [1, 1], color=col, alpha=0.06, lw=0, zorder=0)
        ax.plot([0, 1], [0, 1], color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.scatter(h, a, s=30, color=col, edgecolor="white", linewidth=0.8, alpha=0.9, zorder=2)
        acc = np.mean((a > h) + 0.5 * (a == h))
        ax.text(0.04, 0.95, f"{acc:.0%} of tasks\nabove the line", transform=ax.transAxes, va="top",
                fontsize=11, fontweight="semibold", color=INK)
        ax.set_title(ttl, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Score of response to human prompt")
        ax.set_ylabel(f"Score of response to\n{lab}" if ax is axes[0] else "")
    fig.suptitle("Each dot is one task: the detector usually ranks the AI-prompt response higher",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", y=1.02)
    fig.text(0.02, 0.955, "Score = out-of-fold probability that the prompt was AI-written (word n-gram detector)",
             color=INK2, fontsize=9)
    save(fig, out, "fig2_paired_scores")


def fig_early(R, out):
    e = R["exploratory"]["early_detection"]
    pts = [(25, e["first_25pct"]), (50, e["first_50pct"]), (75, e["first_75pct"]), (100, R["primary"])]
    x = np.array([p[0] for p in pts])
    acc = np.array([p[1]["paired_accuracy"] for p in pts])
    lo, hi = np.array([p[1]["ci95"] for p in pts]).T
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.fill_between(x, lo, hi, color=AI, alpha=0.15, lw=0)
    ax.plot(x, acc, color=AI, lw=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for xi, ai in zip(x, acc):
        ax.text(xi, ai + 0.025, f"{ai:.2f}", ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=REF, lw=1, ls=(0, (3, 3)))
    ax.text(100, 0.51, "chance", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set_xticks(x, [f"{v}%" for v in x])
    ax.set_xlim(18, 107)
    ax.set_ylim(0.45, 1.04)
    ax.set_xlabel("Share of each response the detector reads (from the start)")
    ax.set_ylabel("Paired accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("The signal appears in the first quarter of a response")
    save(fig, out, "fig3_early_detection")


SHOW = {"haven": "haven\u2019t", "ll": "\u2019ll", "don": "don\u2019t", "didn": "didn\u2019t", "isn": "isn\u2019t"}


def fig_ngrams(d, out, k=12):
    v = C.tfidf().fit(d.response)
    w = C.lr().fit(v.transform(d.response), d.y).coef_[0]
    names = np.array(v.get_feature_names_out())
    keep = np.array([not all(t in ENGLISH_STOP_WORDS for t in n.split()) and not n.isdigit() for n in names])
    names, w = names[keep], w[keep]
    o = np.argsort(w)
    sel = np.r_[o[:k], o[-k:]]
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * 2 * k + 1.2))
    y = np.arange(len(sel))
    cols = [HU if w[i] < 0 else AI for i in sel]
    ax.barh(y, w[sel], color=cols, height=0.72)
    for yi, i in zip(y, sel):
        ax.text(w[i] + (0.05 if w[i] > 0 else -0.05), yi, SHOW.get(names[i], names[i]), va="center",
                ha="left" if w[i] > 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1)
    m = np.abs(w[sel]).max() * 1.7
    ax.set_xlim(-m, m)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Detector weight")
    ax.text(0.52, 1.0, "More common after\nAI-written prompts \u2192", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="semibold", color=INK)
    ax.text(0.48, 1.0, "\u2190 More common after\nhuman prompts", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, fontweight="semibold", color=INK)
    ax.set_title("Words that give the prompt's author away", pad=44)
    fig.text(0.0, -0.02, "Stop-word-only n-grams omitted; apostrophe contractions restored. Logistic-regression weights on TF-IDF features, all tasks.",
             color=INK2, fontsize=8.5)
    save(fig, out, "fig4_ngrams")


def fig_lengths(resp, same, prm, hp, out):
    d = build(resp, same)
    t = sorted(set(d.task_id))
    h = hp.set_index("task_id").loc[t, "prompt"].str.split().str.len()
    a = prm[prm.arm == "A"].set_index("task_id").loc[t, "prompt"].str.split().str.len()
    md_h = hp.set_index("task_id").loc[t, "prompt"].map(C.has_markdown)
    md_a = prm[prm.arm == "A"].set_index("task_id").loc[t, "prompt"].map(C.has_markdown)
    r = a / h
    matched = (r >= 0.67) & (r <= 1.5) & (md_h == md_a)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    xs = np.logspace(0, 4, 50)
    ax.fill_between(xs, xs * 0.67, xs * 1.5, color=REF, alpha=0.25, lw=0, zorder=0)
    ax.plot(xs, xs, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.scatter(h, a, s=30, color=AI, edgecolor="white", linewidth=0.8, alpha=0.9, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    lim = (max(1, min(h.min(), a.min()) * 0.7), max(h.max(), a.max()) * 1.4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Human prompt (words)")
    ax.set_ylabel("AI-written prompt (words)")
    ax.text(lim[0] * 2.2, lim[0] * 2.2 * 1.25, "similar length", ha="center", va="bottom", fontsize=9, color=INK2,
            rotation=45, rotation_mode="anchor")
    ax.text(0.96, 0.04, f"Median ratio {np.median(r):.0f}×\n{int(matched.sum())} of {len(t)} tasks are matched\n"
            "on length and formatting", transform=ax.transAxes, va="bottom", ha="right", fontsize=10, color=INK)
    ax.set_title("AI-written prompts are far longer, so style\nand content cannot yet be separated")
    save(fig, out, "fig5_prompt_lengths")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "interim_n250"))
    ap.add_argument("--masked", default=None)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"))
    a = ap.parse_args()
    R = json.load(open(Path(a.results) / "analysis.json", encoding="utf-8"))
    M = json.load(open(Path(a.masked) / "analysis.json", encoding="utf-8")) if a.masked else None
    out = Path(a.results) / "figures"
    out.mkdir(exist_ok=True)
    resp, prm, hp, same = C.load(a.dataset)
    fm = C.fold_map(sorted(resp.loc[resp.source == "A", "task_id"].unique()))
    d, ts_a, ts_e = oof_scores(resp, same, fm)
    assert abs(C.paired_accuracy(ts_a) - R["primary"]["paired_accuracy"]) < 1e-9, "dataset does not match results"
    fig_detectors(R, M, out)
    fig_paired(ts_a, ts_e, out)
    fig_early(R, out)
    fig_ngrams(d, out)
    fig_lengths(resp, same, prm, hp, out)


if __name__ == "__main__":
    main()
