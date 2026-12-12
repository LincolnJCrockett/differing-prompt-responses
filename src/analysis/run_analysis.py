"""Pre-registered analyses (§9). Usage: python src/analysis/run_analysis.py [--dataset DIR] [--out DIR] [--fast]
--fast uses 50 permutations / 500 bootstrap draws (code testing only; never for reported results)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import core as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BINOCULARS_THRESHOLD = 0.8536432310785527  # reference implementation, low-FPR threshold (§9.4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build(resp, same, arms=("H", "A"), source="A", sample=None, drop_truncated=False, tasks=None):
    ai = [a for a in arms if a != "H"][0]
    ok_tasks = set(same.index[same[ai] == "yes"]) if ai in same else set()
    d = resp[(resp.source == source) & resp.arm.isin(arms) & resp.valid & resp.task_id.isin(ok_tasks)].copy()
    if sample is not None:
        d = d[d["sample"] == sample]
    if drop_truncated:
        bad = set(d.loc[d.truncated, "task_id"])
        d = d[~d.task_id.isin(bad)]
    if tasks is not None:
        d = d[d.task_id.isin(tasks)]
    both = d.groupby("task_id")["arm"].nunique()
    d = d[d.task_id.isin(both.index[both == 2])]
    d["y"] = (d.arm != "H").astype(int)
    return d.reset_index(drop=True)


def run_tfidf(d, fm, texts=None, perm=False):
    texts = list(d.response) if texts is None else texts
    ff = C.FoldFeatures(texts, d.task_id.map(fm).to_numpy(), "tfidf")
    res, p = C.evaluate(d, ff)
    if perm:
        res["perm_p"], _ = C.permutation_p(d, ff, res["paired_accuracy"])
    return res, ff


def run_dense(d, fm, X, perm=False):
    ff = C.FoldFeatures(None, d.task_id.map(fm).to_numpy(), "dense", X_dense=X)
    res, _ = C.evaluate(d, ff)
    if perm:
        res["perm_p"], _ = C.permutation_p(d, ff, res["paired_accuracy"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    a = ap.parse_args()
    if a.fast:
        C.N_PERM, C.N_BOOT = 50, 500
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resp, prm, hp, same = C.load(a.dataset)
    main_tasks = sorted(resp.loc[resp.source == "A", "task_id"].unique())
    fm = C.fold_map(main_tasks)
    R = {"n_tasks_generated": len(main_tasks), "n_permutations": C.N_PERM, "n_bootstrap": C.N_BOOT,
         "same_task_yes_rate": {arm: float((same[arm] == "yes").mean()) for arm in same.columns},
         "refusals": int((resp.stop_reason == "refusal").sum()),
         "truncated_by_arm": resp[resp.source == "A"].groupby("arm")["truncated"].mean().round(4).to_dict()}

    # ---------- §9.1 manipulation check (prompts, H vs A)
    log("manipulation check")
    ok = set(same.index[same["A"] == "yes"])
    pr = pd.concat([
        pd.DataFrame({"task_id": hp.task_id, "text": hp.prompt, "y": 0}),
        pd.DataFrame({"task_id": prm.loc[prm.arm == "A", "task_id"], "text": prm.loc[prm.arm == "A", "prompt"], "y": 1}),
    ])
    pr = pr[pr.task_id.isin(ok) & pr.task_id.isin(main_tasks)].reset_index(drop=True)
    ffp = C.FoldFeatures(list(pr.text), pr.task_id.map(fm).to_numpy(), "tfidf")
    mc, _ = C.evaluate(pr, ffp)
    mc["passed"] = mc["auc"] >= 0.80
    R["manipulation_check"] = mc

    # ---------- §9.2 primary (H1)
    log("primary")
    d = build(resp, same)
    prim, ff_prim = run_tfidf(d, fm, perm=True)
    prim["H1_supported"] = bool(prim["ci95"][0] > 0.5 and prim["perm_p"] < 0.05)
    R["primary"] = prim
    log("primary done", prim)

    # ---------- S1 alternative classifiers
    log("S1")
    s1 = {"a_handcrafted": run_dense(d, fm, C.handcrafted(list(d.response)), perm=True)}
    if not a.skip_embeddings:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(
            list(d.response), batch_size=32, show_progress_bar=False)
        s1["b_embeddings"] = run_dense(d, fm, np.asarray(emb), perm=True)
    jpath = Path(a.interim) / "judge.jsonl"
    if jpath.exists():
        j = pd.DataFrame(C.jl(jpath))
        dj = d.merge(j[["call_key", "p_ai"]], left_on=d.task_id + "|" + d.arm + "|" + d["sample"].astype(str),
                     right_on="call_key", how="left")
        dj = dj.dropna(subset=["p_ai"])
        ts = C.task_scores(dj, dj.p_ai.to_numpy())
        wins = C.per_task_wins(ts)
        rng = np.random.default_rng(C.SEED)
        diff = (ts[1] - ts[0]).to_numpy()
        obs = float(wins.mean())
        null = [float(np.mean(np.where(rng.random(len(diff)) < 0.5, -diff, diff) > 0)
                      + 0.5 * np.mean(diff == 0)) for _ in range(C.N_PERM)]
        s1["c_zero_shot_judge"] = {"paired_accuracy": obs, "ci95": C.bootstrap_ci(wins), "n_tasks": int(len(ts)),
                                   "auc": C.auc(dj, dj.p_ai.to_numpy()),
                                   "perm_p": float((1 + np.sum(np.array(null) >= obs)) / (1 + C.N_PERM))}
    adj = C.holm({k: v["perm_p"] for k, v in s1.items()})
    for k in s1:
        s1[k]["perm_p_holm"] = adj[k]
    R["S1"] = s1

    # ---------- S2 mechanism (H2)
    log("S2")
    s2 = {}
    pa = pd.concat([
        pd.DataFrame({"task_id": hp.task_id, "text": hp.prompt, "y": 0}),
        pd.DataFrame({"task_id": prm.loc[prm.arm == "A", "task_id"], "text": prm.loc[prm.arm == "A", "prompt"], "y": 1})])
    pa = pa[pa.task_id.isin(set(d.task_id))].reset_index(drop=True)
    Xc = np.c_[pa.text.str.split().str.len(), pa.text.map(C.has_markdown).astype(int)]
    s2["i_prompt_covariates_only"] = run_dense(pa, fm, Xc)
    w = pa.assign(wc=pa.text.str.split().str.len(), md=pa.text.map(C.has_markdown)).pivot(index="task_id", columns="y")
    ratio = w[("wc", 1)] / w[("wc", 0)]
    matched = set(w.index[(ratio >= 0.67) & (ratio <= 1.5) & (w[("md", 1)] == w[("md", 0)])])
    dm = build(resp, same, tasks=matched)
    if dm.task_id.nunique() >= 10:
        s2["ii_matched_subset"], _ = run_tfidf(dm, fm)
    else:
        s2["ii_matched_subset"] = {"n_tasks": int(dm.task_id.nunique()), "note": "too few matched tasks"}
    s2["iii_markdown_stripped"], _ = run_tfidf(d, fm, texts=[C.strip_markdown(t) for t in d.response])
    m = s2["ii_matched_subset"]
    s2["H2_supported"] = bool("ci95" in m and m["paired_accuracy"] < prim["paired_accuracy"] and m["ci95"][0] > 0.5)
    R["S2"] = s2

    # ---------- S3 robustness (H3)
    log("S3")
    de = build(resp, same, arms=("H", "E"))
    probs = np.full(len(de), np.nan)
    for k in range(C.N_FOLDS):
        tr = d[d.task_id.map(fm) != k]
        te = np.where(de.task_id.map(fm) == k)[0]
        v = C.tfidf().fit(tr.response)
        clf = C.lr().fit(v.transform(tr.response), tr.y)
        probs[te] = clf.predict_proba(v.transform(de.response.iloc[te]))[:, 1]
    ts = C.task_scores(de, probs)
    wins = C.per_task_wins(ts)
    transfer = {"paired_accuracy": float(wins.mean()), "ci95": C.bootstrap_ci(wins), "n_tasks": int(len(ts)),
                "auc": C.auc(de, probs)}
    transfer["H3_supported"] = bool(transfer["ci95"][0] <= 0.5 <= transfer["ci95"][1])
    retrained, _ = run_tfidf(de, fm)
    R["S3"] = {"transfer_HA_to_HE": transfer, "retrained_HE": retrained}

    # ---------- S4 symmetric control (Source B)
    b = resp[(resp.source == "B") & resp.valid]
    if len(b):
        log("S4")
        bt = set(b.loc[b.same_task_with_A == "yes", "task_id"])
        train = d[~d.task_id.isin(set(b.task_id))]
        v = C.tfidf().fit(train.response)
        clf = C.lr().fit(v.transform(train.response), train.y)
        test = pd.concat([b[b.task_id.isin(bt)].assign(y=0),
                          resp[(resp.source == "A") & (resp.arm == "A") & resp.valid & resp.task_id.isin(bt)].assign(y=1)])
        pb = clf.predict_proba(v.transform(test.response))[:, 1]
        ts = C.task_scores(test, pb)
        wins = C.per_task_wins(ts)
        R["S4"] = {"paired_accuracy": float(wins.mean()), "ci95": C.bootstrap_ci(wins), "n_tasks": int(len(ts)),
                   "auc": C.auc(test, pb)}
    else:
        R["S4"] = {"note": "Source B responses not yet available"}

    # ---------- §9.4 sensitivity
    log("sensitivity")
    sens = {}
    bpath = Path(a.interim) / "binoculars.csv"
    if bpath.exists():
        bs = pd.read_csv(bpath)
        flagged = set(bs.loc[bs.score < BINOCULARS_THRESHOLD, "task_id"])
        sens["exclude_binoculars_flagged"], _ = run_tfidf(build(resp, same, tasks=set(d.task_id) - flagged), fm)
        sens["exclude_binoculars_flagged"]["n_flagged"] = len(flagged & set(d.task_id))
    else:
        sens["exclude_binoculars_flagged"] = {"note": "Binoculars scores not yet computed"}
    sens["exclude_truncated"], _ = run_tfidf(build(resp, same, drop_truncated=True), fm)
    sens["one_sample_per_prompt"], _ = run_tfidf(build(resp, same, sample=0), fm)
    R["sensitivity"] = sens

    # ---------- §9.5 exploratory
    log("exploratory")
    v = C.tfidf().fit(d.response)
    clf = C.lr().fit(v.transform(d.response), d.y)
    names = np.array(v.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    names_hf = ["words", "code_blocks", "code_char_share", "headers", "bullets", "questions_outside_code",
                "assumption_statement", "restates_request", "comment_lines", "apology_or_hedge"]
    hf = pd.DataFrame(C.handcrafted(list(d.response)), columns=names_hf).assign(arm=d.arm.values)
    early = {}
    for frac in (0.25, 0.5, 0.75):
        cut = [" ".join(t.split()[:max(1, int(len(t.split()) * frac))]) for t in d.response]
        early[f"first_{int(frac * 100)}pct"], _ = run_tfidf(d, fm, texts=cut)
    R["exploratory"] = {"top_ngrams_ai_prompt": names[order[::-1][:30]].tolist(),
                        "top_ngrams_human_prompt": names[order[:30]].tolist(),
                        "feature_means_by_arm": hf.groupby("arm").mean().round(3).to_dict(),
                        "early_detection": early}

    with open(out / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=float)
    log("wrote", out / "analysis.json")


if __name__ == "__main__":
    main()
