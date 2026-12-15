"""Figures for the analysis. Usage:
python src/analysis/figures.py [--results results] [--dataset data/dataset] [--masked DIR]
Reads <results>/analysis.json, <results>/exploratory.json and <results>/sensitivity_no_writer_leak_*/analysis.json
when present, and writes PNG (300 dpi) and PDF to <results>/figures/. Recomputes out-of-fold scores with the
registered pipeline and checks them against analysis.json before drawing anything."""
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import core as C  # noqa: E402
from run_analysis import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# Palette: the three AI-writer arms take categorical slots 1-3 (validated all-pairs, light surface); the human
# prompt is the neutral baseline. Identity is fixed across every figure.
AI, EV, LM = "#257de0", "#f47230", "#00b894"  # Arm A (unrestricted AI), Arm E (style-imitating), Arm L (length-matched)
HU = "#8a8a8a"  # human prompt
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
ARM_COL = {"H": HU, "A": AI, "L": LM, "E": EV}
ARM_SHORT = {"H": "Human", "A": "Unrestricted\nAI", "L": "Length-\nmatched AI", "E": "Style-\nimitating AI"}
ARM_NAME = {"H": "Human", "A": "Unrestricted AI", "L": "Length-matched AI", "E": "Style-imitating AI"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.pad_inches": 0.2, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, out, name, **kw):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("wrote", name)


def ok(r):
    return bool(r) and "ci95" in r


# ------------------------------------------------------------------ shared forest-plot drawing
def forest(ax, rows, xlim=(0.45, 1.07), value_x=1.065, chance_label=True):
    """rows: list of (label, result, colour, y). Draws CI whiskers, a dot and the value at the right."""
    for lab, r, col, yi in rows:
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r["paired_accuracy"], yi, s=64, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(value_x, yi, f"{r['paired_accuracy']:.2f}", va="center", ha="right", color=INK, fontsize=9.5)
    ys = np.array([r[3] for r in rows])
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.axvline(0.5, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
    if chance_label:
        ax.text(0.505, ys.max() + 0.75, "chance", color=INK2, fontsize=9, va="bottom")
    ax.set_xlim(*xlim)
    ax.set_ylim(ys.min() - 0.7, ys.max() + 1.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)


def group_label(ax, y, text):
    ax.text(-0.01, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
            fontweight="semibold", color=INK2)


XLAB = "Paired accuracy (95% CI): share of tasks where the AI-prompt response scores higher"


# ------------------------------------------------------------------ fig 1: detectors (H1, S1, S2)
def fig_detectors(R, M, out):
    groups = [
        ("Prompts", [("The prompts themselves (word n-grams)", R["manipulation_check"], REF),
                     ("Prompt length + markdown alone", R["S2"]["i_prompt_covariates_only"], REF)]),
        ("Responses", [("Word n-grams (primary)", R["primary"], AI),
                       ("Sentence embeddings", R["S1"].get("b_embeddings"), AI),
                       ("10 hand-crafted style features", R["S1"]["a_handcrafted"], AI),
                       ("Zero-shot LLM judge", R["S1"].get("c_zero_shot_judge"), AI)]),
        ("Primary, after\nremoving", [("Markdown from responses", R["S2"]["iii_markdown_stripped"], AI)]
         + ([("Sandbox strings from responses", M["primary"], AI)] if M and ok(M.get("primary")) else [])),
    ]
    rows, y, heads = [], 0.0, []
    for g, items in groups:
        items = [i for i in items if ok(i[1])]
        top = y
        for lab, r, col in items:
            rows.append((lab, r, col, -y))
            y += 1
        heads.append((-(top + y - 1) / 2, g))
        y += 0.6
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.6))
    forest(ax, rows)
    ax.set_xlabel(XLAB)
    n = R["primary"]["n_tasks"]
    ax.set_title("Responses reveal who wrote the prompt", pad=26)
    ax.text(0, 1.02, f"Human vs unrestricted-AI prompt, {n} tasks passing the registered same-task filter. "
            "Grey rows classify the prompts, not the responses.", transform=ax.transAxes, fontsize=8.5, color=INK2)
    fig.canvas.draw()
    lab_w = max(t.get_window_extent().width for t in ax.get_yticklabels()) / ax.bbox.width
    for yy, g in heads:
        ax.text(-lab_w - 0.04, yy, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="semibold", color=INK2)
    save(fig, out, "fig1_detectors")


# ------------------------------------------------------------------ out-of-fold scores (recomputed)
def transfer_scores(d_train, d_test, fm):
    probs = np.full(len(d_test), np.nan)
    for k in range(C.N_FOLDS):
        tr = d_train[d_train.task_id.map(fm) != k]
        te = np.where(d_test.task_id.map(fm) == k)[0]
        if len(te) == 0:
            continue
        v = C.tfidf().fit(tr.response)
        probs[te] = C.lr().fit(v.transform(tr.response), tr.y).predict_proba(v.transform(d_test.response.iloc[te]))[:, 1]
    return C.task_scores(d_test, probs)


def oof_scores(resp, same, fm):
    d = build(resp, same)
    ff = C.FoldFeatures(list(d.response), d.task_id.map(fm).to_numpy(), "tfidf")
    ts_a = C.task_scores(d, ff.oof(d.y.to_numpy()))
    ts_e = transfer_scores(d, build(resp, same, arms=("H", "E")), fm)
    ts_l = transfer_scores(d, build(resp, same, arms=("H", "L")), fm) if "L" in same else None
    return d, ts_a, ts_e, ts_l


# ------------------------------------------------------------------ fig 2: paired scores per task
def fig_paired(ts_a, ts_l, ts_e, out):
    panels = [(ts_a, AI, "Unrestricted AI prompt", "the detector's own task (out of fold)"),
              (ts_l, LM, "Length-matched AI prompt", "transferred, never trained on these prompts"),
              (ts_e, EV, "Style-imitating AI prompt", "transferred, never trained on these prompts")]
    panels = [p for p in panels if p[0] is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 4.6), sharex=True, sharey=True)
    for ax, (ts, col, ttl, sub) in zip(axes, panels):
        h, a = ts[0].to_numpy(), ts[1].to_numpy()
        ax.fill_between([0, 1], [0, 1], [1, 1], color=col, alpha=0.06, lw=0, zorder=0)
        ax.plot([0, 1], [0, 1], color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.scatter(h, a, s=26, color=col, edgecolor="white", linewidth=0.7, alpha=0.9, zorder=2)
        acc = np.mean((a > h) + 0.5 * (a == h))
        box = VPacker(children=[
            TextArea(f"{acc:.0%} of tasks", textprops=dict(fontsize=10.5, fontweight="semibold", color=INK)),
            TextArea("AI-prompt response\nscored higher", textprops=dict(fontsize=9, color=INK2))],
            align="left", pad=0, sep=3)
        ab = AnchoredOffsetbox(loc="upper left", child=box, bbox_to_anchor=(0.02, 0.98),
                               bbox_transform=ax.transAxes, frameon=True, pad=0.45, borderpad=0)
        ab.patch.set(facecolor="white", edgecolor="none", alpha=0.88, boxstyle="round,pad=0,rounding_size=0.3")
        ab.set_zorder(5)
        ax.add_artist(ab)
        ax.set_title(ttl, fontsize=11, pad=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Score of response to human prompt")
    axes[0].set_ylabel("Score of response to AI prompt")
    save(fig, out, "fig2_paired_scores")


# ------------------------------------------------------------------ fig 3: writer arms (H2 / H3, Arm L)
def opus_transfer_HL(resp, X, fm, interim):
    """Opus-filter transfer of the H-vs-A detector to H vs L (not stored in exploratory.json; computed here with the
    exploratory script's own function, after checking that it reproduces the stored Opus H-vs-E transfer)."""
    from run_exploratory import transfer
    jp = Path(interim) / "same_task_opus.jsonl"
    O = X.get("opus_filter", {})
    if not jp.exists() or "transfer_HA_to_HE" not in O:
        return None
    op = pd.DataFrame(C.jl(jp)).drop_duplicates("key", keep="last")
    same_o = op.pivot(index="task_id", columns="arm", values="answer")
    d_a = build(resp, same_o)
    he = transfer(d_a, build(resp, same_o, arms=("H", "E")), fm)
    assert abs(he["paired_accuracy"] - O["transfer_HA_to_HE"]["paired_accuracy"]) < 1e-9, "Opus filter mismatch"
    return transfer(d_a, build(resp, same_o, arms=("H", "L")), fm) if "L" in same_o.columns else None


def fig_arms(X, out, hl_transfer=None):
    O = X.get("opus_filter", {})
    groups = [
        ("A", [("Detector trained on this writer", O.get("H_vs_A_primary_pipeline"))]),
        ("L", [("Detector trained on this writer", O.get("H_vs_L_all")),
               ("   same, length-matched tasks only", O.get("H_vs_L_matched_only")),
               ("Unrestricted-AI detector applied", hl_transfer)]),
        ("E", [("Detector trained on this writer", O.get("H_vs_E_retrained")),
               ("Unrestricted-AI detector applied", O.get("transfer_HA_to_HE"))]),
    ]
    rows, y, present = [], 0.0, []
    for arm, items in groups:
        items = [i for i in items if ok(i[1])]
        if not items:
            continue
        present.append(arm)
        for lab, r in items:
            rows.append((lab, r, ARM_COL[arm], -y))
            y += 1
        y += 0.6
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(rows) + 1.6))
    for lab, r, col, yi in rows:
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r["paired_accuracy"], yi, s=60, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(1.075, yi, f"{r['paired_accuracy']:.0%}", va="center", ha="right", fontsize=9.5, color=INK)
    ys = np.array([r[3] for r in rows])
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.axvline(0.5, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(0.45, 1.08)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_ylim(ys.min() - 0.7, ys.max() + 1.1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("How often the detector picked out the response to the AI-written prompt\n"
                  "(% of tasks, with 95% confidence interval; 50% = guessing)")
    h = [Line2D([], [], color=ARM_COL[a], marker="o", lw=2, markersize=7, markeredgecolor="white") for a in present]
    ax.legend(h, [f"{ARM_NAME[a]} prompts" for a in present], loc="upper left", bbox_to_anchor=(0.1, 1.0),
              fontsize=9, handletextpad=0.5, labelcolor=INK, title="Human vs", title_fontsize=9,
              alignment="left")
    ax.set_title("Making AI prompts shorter or more human-like weakens the signal but does not remove it", pad=12)
    save(fig, out, "fig3_writer_arms")


# ------------------------------------------------------------------ fig 4: robustness of the primary result
def fig_robustness(R, X, S, out):
    O = X.get("opus_filter", {})
    items = [
        ("Registered analysis", R["primary"]),
        ("Opus same-task filter (more tasks kept)", O.get("H_vs_A_primary_pipeline")),
        ("One response sample per prompt", R["sensitivity"]["one_sample_per_prompt"]),
        ("Without 6 tasks with confirmed writer leak", (S.get("confirmed") or {}).get("primary")),
        ("Without all 23 tasks flagged for writer leak", (S.get("strict") or {}).get("primary")),
    ]
    rows = [(f"{lab}  (n = {r['n_tasks']})", r, AI, -i - (0.5 if i else 0)) for i, (lab, r) in enumerate(items) if ok(r)]
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.5))
    forest(ax, rows)
    ax.axhline(-0.75, color=GRID, lw=0.8)
    ax.set_xlabel(XLAB)
    ax.set_title("The primary result survives every robustness check", pad=26)
    ax.text(0, 1.02, "Primary detector (word n-grams on responses), human vs unrestricted-AI prompt; n = tasks analysed",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    save(fig, out, "fig4_robustness")


# ------------------------------------------------------------------ fig 5: early detection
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
        ax.text(xi, ai + 0.03, f"{ai:.2f}", ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=REF, lw=1, ls=(0, (3, 3)))
    ax.text(100, 0.51, "chance", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set_xticks(x, [f"{v}%" for v in x])
    ax.set_xlim(18, 107)
    ax.set_ylim(0.45, 1.04)
    ax.set_xlabel("Share of each response the detector reads (from the start)")
    ax.set_ylabel("Paired accuracy (95% CI)")
    ax.grid(axis="x", visible=False)
    ax.set_title("The signal is already present in the first quarter of a response")
    save(fig, out, "fig5_early_detection")


# ------------------------------------------------------------------ fig 6: n-grams
SHOW = {"haven": "haven’t", "ll": "’ll", "don": "don’t", "didn": "didn’t", "isn": "isn’t",
        "wasn": "wasn’t", "doesn": "doesn’t", "ve": "’ve", "re": "’re"}


def fig_ngrams(d, out, k=12):
    v = C.tfidf().fit(d.response)
    w = C.lr().fit(v.transform(d.response), d.y).coef_[0]
    names = np.array(v.get_feature_names_out())
    keep = np.array([not all(t in ENGLISH_STOP_WORDS for t in n.split()) and not n.isdigit() for n in names])
    names, w = names[keep], w[keep]
    o = np.argsort(w)
    sel = np.r_[o[:k], o[-k:]]
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * 2 * k + 1.4))
    y = np.arange(len(sel))
    cols = [HU if w[i] < 0 else AI for i in sel]
    ax.barh(y, w[sel], color=cols, height=0.72)
    for yi, i in zip(y, sel):
        lab = " ".join(SHOW.get(t, t) for t in names[i].split())
        ax.text(w[i] + (0.05 if w[i] > 0 else -0.05), yi, lab, va="center",
                ha="left" if w[i] > 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1)
    m = np.abs(w[sel]).max() * 1.7
    ax.set_xlim(-m, m)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Detector weight")
    ax.text(0.52, 1.0, "More common after\nAI-written prompts →", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="semibold", color=INK)
    ax.text(0.48, 1.0, "← More common after\nhuman prompts", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, fontweight="semibold", color=INK)
    ax.set_title("Words in the response that give the prompt's author away", pad=44)
    fig.text(0.0, -0.02, "Logistic-regression weights on TF-IDF features, fitted on all analysed tasks (human vs unrestricted AI).\n"
             "Stop-word-only n-grams omitted; contractions restored.", color=INK2, fontsize=8.5)
    save(fig, out, "fig6_ngrams")


# ------------------------------------------------------------------ fig 7: prompt and response length by arm
def _strip(ax, data, order, seed, size, alpha, md_label):
    """Jittered strip of word counts per arm, median line + label, markdown share along the bottom."""
    rng = np.random.default_rng(seed)
    for i, arm in enumerate(order):
        wc = data[arm].str.split().str.len().to_numpy()
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(wc)), wc, s=size, color=ARM_COL[arm], alpha=alpha, lw=0, zorder=2)
        med = np.median(wc)
        ax.plot([i - 0.36, i + 0.36], [med, med], color=INK, lw=2, solid_capstyle="round", zorder=3)
        ax.text(i + 0.4, med, f"{med:.0f}", va="center", ha="left", fontsize=9.5, fontweight="semibold", color=INK,
                zorder=4, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.text(i, 2.0, f"{data[arm].map(C.has_markdown).mean():.0%}", ha="center", va="center", fontsize=9.5,
                color=INK)
    ax.text((len(order) - 1) / 2, 2.9, md_label, ha="center", va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(order)), [ARM_SHORT[a] for a in order])
    ax.set_xlim(-0.45, len(order) - 0.15)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="x", visible=False)


def fig_lengths(prm, hp, resp, out, seed=C.SEED):
    tasks = sorted(set(prm.task_id))
    prompts = {"H": hp.set_index("task_id").prompt.reindex(tasks).dropna()}
    for arm in ("A", "L", "E"):
        g = prm[prm.arm == arm].set_index("task_id").prompt
        if len(g):
            prompts[arm] = g
    # human first, then AI arms by mean prompt length in characters
    order = ["H"] + sorted([a for a in prompts if a != "H"], key=lambda a: prompts[a].str.len().mean())
    r = resp[(resp.source == "A") & resp.valid & resp.task_id.isin(tasks)]
    responses = {arm: r.loc[r.arm == arm, "response"] for arm in order}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 5.0), sharey=True, gridspec_kw={"wspace": 0.3})
    _strip(ax, prompts, order, seed, size=9, alpha=0.55, md_label="Prompts with markdown")
    _strip(bx, responses, order, seed, size=5, alpha=0.4, md_label="Responses with markdown")
    top = max(max(d.str.split().str.len().max() for d in prompts.values()),
              max(d.str.split().str.len().max() for d in responses.values()))
    ax.set_yscale("log")
    ax.set_ylim(1.6, top * 1.5)
    ax.axhline(4.3, color=GRID, lw=0.8)
    bx.axhline(4.3, color=GRID, lw=0.8)
    ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.minorticks_off()
    bx.tick_params(axis="y", labelleft=True)
    ax.set_ylabel("Length (words, log scale)")
    ax.set_title("Prompts", fontsize=11, pad=10)
    bx.set_title("Responses", fontsize=11, pad=10)
    fig.subplots_adjust(left=0.075, right=0.955, top=0.92, bottom=0.13)
    save(fig, out, "fig7_lengths_by_arm", bbox_inches=fig.bbox_inches)


# ------------------------------------------------------------------ fig 8: response features
FEATS = [("words", "Words"), ("headers", "Markdown headers"), ("bullets", "Bullet points"),
         ("questions_outside_code", "Questions (outside code)"), ("apology_or_hedge", "Contains apology or hedge"),
         ("code_blocks", "Code blocks"), ("comment_lines", "Code comment lines"),
         ("assumption_statement", "States an assumption"), ("code_char_share", "Share of characters in code")]
HF_NAMES = ["words", "code_blocks", "code_char_share", "headers", "bullets", "questions_outside_code",
            "assumption_statement", "restates_request", "comment_lines", "apology_or_hedge"]


def fig_features(d, out, n_boot=4000, seed=C.SEED):
    hf = pd.DataFrame(C.handcrafted(list(d.response)), columns=HF_NAMES).assign(task_id=d.task_id.values, y=d.y.values)
    t = hf.groupby(["task_id", "y"]).mean()
    h, a = t.xs(0, level="y"), t.xs(1, level="y").loc[t.xs(0, level="y").index]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(h), size=(n_boot, len(h)))
    res = []
    for k, lab in FEATS:
        hv, av = h[k].to_numpy(), a[k].to_numpy()
        ratio = av.mean() / hv.mean()
        boot = av[idx].mean(1) / hv[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res.append((lab, ratio, lo, hi, hv.mean(), av.mean()))
    res.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(res) + 1.4))
    y = np.arange(len(res))
    for yi, (lab, r, lo, hi, hm, am) in zip(y, res):
        ax.plot([lo, hi], [yi, yi], color=AI, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r, yi, s=60, color=AI, edgecolor="white", linewidth=1.5, zorder=3)
        fmt = (lambda v: f"{v:.0f}") if hm > 20 else (lambda v: f"{v:.2f}")
        ax.text(1.17, yi, f"{fmt(hm)} → {fmt(am)}", va="center", ha="right", fontsize=9, color=INK,
                transform=ax.get_yaxis_transform())
    ax.text(1.17, len(res) - 0.3, "mean: human → AI", va="bottom", ha="right", fontsize=8.5, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.axvline(1, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set_xticks([0.75, 1, 1.5, 2, 3], ["0.75×", "1×", "1.5×", "2×", "3×"])
    ax.minorticks_off()
    ax.set_xlim(0.6, 3.2)
    ax.set_yticks(y, [r[0] for r in res])
    ax.set_ylim(-0.7, len(res) + 0.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Response to AI prompt relative to response to human prompt (ratio of means, 95% bootstrap CI)")
    ax.set_title("After AI-written prompts, responses are longer and more structured, with less code", pad=26)
    ax.text(0, 1.02, f"Same task, human vs unrestricted-AI prompt; {len(h)} tasks, 2 samples per prompt averaged",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    save(fig, out, "fig8_response_features")


# ------------------------------------------------------------------ fig 9: same-task judges
def fig_judges(X, out):
    J = X.get("same_task_judges")
    if not J:
        return
    arms = [a for a in ("A", "L", "E") if a in J]
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(arms) + 1.6))
    y = np.arange(len(arms))[::-1]
    for yi, a in zip(y, arms):
        hk, op, col = J[a]["haiku_yes"], J[a]["opus_yes"], ARM_COL[a]
        ax.plot([hk, op], [yi, yi], color=col, lw=2, alpha=0.5, zorder=1)
        ax.scatter(hk, yi, s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(op, yi, s=70, color="white", edgecolor=col, linewidth=2, zorder=3)
        lo, hi = sorted([(hk, "left"), (op, "right")])
        ax.text(min(hk, op) - 0.025, yi, f"{min(hk, op):.0%}", ha="right", va="center", fontsize=9.5, color=INK)
        ax.text(max(hk, op) + 0.025, yi, f"{max(hk, op):.0%}", ha="left", va="center", fontsize=9.5, color=INK)
        ax.text(1.17, yi, f"{J[a]['agreement']:.0%}", ha="right", va="center", fontsize=9.5, color=INK2)
    ax.text(1.17, y.max() + 0.55, "judges\nagree", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [ARM_NAME[a] for a in arms])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0.3, 1.18)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["40%", "60%", "80%", "100%"])
    ax.set_ylim(y.min() - 0.6, y.max() + 1.0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of tasks judged to ask for the same thing as the human prompt")
    h = [Line2D([], [], ls="", marker="o", color=INK2, markersize=8, markeredgecolor="white"),
         Line2D([], [], ls="", marker="o", color="white", markersize=8, markeredgecolor=INK2, markeredgewidth=2)]
    ax.legend(h, ["Registered judge (Haiku)", "Second judge (Opus, exploratory)"], loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=9, labelcolor=INK2)
    ax.set_title("The registered same-task judge rejected almost half the unrestricted-AI prompts", pad=28)
    save(fig, out, "fig9_same_task_judges")


# ------------------------------------------------------------------ fig 10: learning curve (exploratory)
def fig_learning_curve(LC, out):
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ends, starts = [], []
    for arm in ("A", "L", "E"):
        if arm not in LC["arms"]:
            continue
        c = LC["arms"][arm]["curve"]
        x = np.array([r["train_responses"] for r in c])
        yv = np.array([r["accuracy"] for r in c])
        lo, hi = np.array([r["accuracy_ci95"] for r in c]).T
        col = ARM_COL[arm]
        ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0, zorder=1)
        ax.plot(x, yv, color=col, lw=2, zorder=2)
        ax.scatter(x, yv, s=40, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        ends.append((x[-1], yv[-1], f"{ARM_NAME[arm]}  {yv[-1]:.0%}", col))
        starts.append((None, None, x[0]))
    for xe, ye, lab, col in ends:
        ax.text(xe * 1.06, ye, lab, va="center", ha="left", fontsize=9.5, color=INK, fontweight="semibold")
    ax.axhline(0.5, color=REF, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_ylim(0.48, 0.9)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9], ["50%", "60%", "70%", "80%", "90%"])
    xmin, xmax = min(e[2] for e in starts), max(e[0] for e in ends)
    ax.set_xscale("log")
    ax.set_xlim(xmin / 1.25, xmax * 2.9)
    ticks = [50, 100, 200, 500, 1000]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Responses classified correctly\n(held-out tasks, 95% CI)")
    save(fig, out, "fig10_learning_curve")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--masked", default=None, help="results dir of a sandbox-masked re-run (optional)")
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    a = ap.parse_args()
    res = Path(a.results)
    R = json.load(open(res / "analysis.json", encoding="utf-8"))
    xp = res / "exploratory.json"
    X = json.load(open(xp, encoding="utf-8")) if xp.exists() else {}
    S = {k: json.load(open(p, encoding="utf-8")) for k in ("confirmed", "strict")
         if (p := res / f"sensitivity_no_writer_leak_{k}" / "analysis.json").exists()}
    M = json.load(open(Path(a.masked) / "analysis.json", encoding="utf-8")) if a.masked else None
    out = res / "figures"
    out.mkdir(exist_ok=True)

    resp, prm, hp, same = C.load(a.dataset)
    fm = C.fold_map(sorted(resp.loc[resp.source == "A", "task_id"].unique()))
    d, ts_a, ts_e, ts_l = oof_scores(resp, same, fm)
    assert abs(C.paired_accuracy(ts_a) - R["primary"]["paired_accuracy"]) < 1e-9, "dataset does not match results"
    assert abs(C.paired_accuracy(ts_e) - R["S3"]["transfer_HA_to_HE"]["paired_accuracy"]) < 1e-9
    if ts_l is not None and X.get("arm_L"):
        assert abs(C.paired_accuracy(ts_l) - X["arm_L"]["transfer_HA_to_HL"]["paired_accuracy"]) < 1e-9

    fig_detectors(R, M, out)
    # Figure 2 uses the Opus same-task filter (as do figures 3 and 10); checked against exploratory.json.
    jp = Path(a.interim) / "same_task_opus.jsonl"
    if jp.exists() and X.get("opus_filter"):
        op = pd.DataFrame(C.jl(jp)).drop_duplicates("key", keep="last")
        same_o = op.pivot(index="task_id", columns="arm", values="answer")
        _, oa, oe, ol = oof_scores(resp, same_o, fm)
        O = X["opus_filter"]
        assert abs(C.paired_accuracy(oa) - O["H_vs_A_primary_pipeline"]["paired_accuracy"]) < 1e-9, "Opus mismatch"
        assert abs(C.paired_accuracy(oe) - O["transfer_HA_to_HE"]["paired_accuracy"]) < 1e-9, "Opus mismatch"
        fig_paired(oa, ol, oe, out)
    else:
        fig_paired(ts_a, ts_l, ts_e, out)
    if X:
        fig_arms(X, out, opus_transfer_HL(resp, X, fm, a.interim))
    fig_robustness(R, X, S, out)
    fig_early(R, out)
    fig_ngrams(d, out)
    fig_lengths(prm, hp, resp, out)
    fig_features(d, out)
    fig_judges(X, out)
    lc = res / "learning_curve.json"
    if lc.exists():
        fig_learning_curve(json.load(open(lc, encoding="utf-8")), out)


if __name__ == "__main__":
    main()
