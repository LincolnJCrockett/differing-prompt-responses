# Results summary: do model outputs carry a signature of who wrote the prompt?

Complete run, 2026-12-13. Worker model `claude-sonnet-5-5` (all responses). 298 of 300 task units completed (T072 and T228 could not be run: the response exceeded the CLI's output limit). 0 refusals, 0 truncated responses.

Sources: `results/analysis.json` (registered analyses), `results/exploratory.json`, `results/sensitivity_no_writer_leak_{confirmed,strict}/analysis.json`. Deviations from the plan are in `DEVIATIONS.md`.

## Headline

- **H1 (confirmatory): supported.** A classifier given only the response text tells apart the response to an AI-written prompt from the response to the human-written prompt for the same task in **97.0%** of tasks (95% CI [0.940, 0.994], p < 0.001, n = 166).
- **H2: could not be tested as registered.** AI prompts were far longer than human prompts (median 576 vs 31 words), and only 2 tasks fell in the registered matching band. In the exploratory length- and format-matched Arm L, the signal mostly survives (0.896).
- **H3: not supported, in the robust direction.** Prompts written to imitate human style (Arm E) are still detected by the plain-AI detector (0.799, CI excludes 0.50).
- The result holds with a stronger same-task judge (0.972, n = 287) and after excluding tasks where the AI writer leaked its sandbox details (0.976 and 0.987).

## How to read the tables

- **Paired acc.:** fraction of tasks where the response to the AI prompt scores as more AI-like than the response to the human prompt (ties 0.5); chance = 0.50.
- **95% CI:** bootstrap confidence interval for paired accuracy.
- **AUC:** response-level, unpaired, so lower than paired accuracy.
- **p:** permutation test, 1,000 permutations, so the smallest possible value is 0.001; Holm-corrected within S1.
- **Tasks:** tasks passing the same-task filter for that comparison.

Arms: **H** human-written prompt (from SWE-chat); **A** AI-written from a neutral brief; **E** AI-written, instructed to imitate human prompting style; **L** (exploratory) AI-written, matched to the human prompt's length and markdown use.

## 1. Confirmatory: H1 (registered same-task filter)

| Analysis | Paired acc. | 95% CI | AUC | Tasks | p |
|---|---|---|---|---|---|
| Manipulation check (prompts, H vs A); pass if AUC ≥ 0.80 | 0.994 | [0.982, 1.000] | 0.994 | 166 | — |
| **Primary: TF-IDF on responses, H vs A** | **0.970** | **[0.940, 0.994]** | 0.884 | 166 | **<0.001** |

Decision rule: CI lower bound > 0.50 and p < 0.05. Both hold, so **H1 is supported**.

## 2. S1: other detectors (Holm-corrected)

| Detector | Paired acc. | 95% CI | AUC | Tasks | p |
|---|---|---|---|---|---|
| (a) Hand-crafted style features | 0.819 | [0.759, 0.873] | 0.720 | 166 | 0.003 |
| (b) Sentence embeddings (MiniLM) | 0.910 | [0.861, 0.952] | 0.837 | 166 | 0.003 |
| (c) Zero-shot LLM judge | 0.759 | [0.696, 0.819] | 0.674 | 166 | 0.003 |

## 3. S2: mechanism (H2)

| Analysis | Paired acc. | 95% CI | AUC | Tasks |
|---|---|---|---|---|
| (i) Prompt length and markdown only (reference) | 1.000 | [1.000, 1.000] | 0.997 | 166 |
| (ii) Length- and markdown-matched subset | — | — | — | 2 (too few) |
| (iii) Markdown stripped from responses | 0.970 | [0.940, 0.994] | 0.884 | 166 |

**H2: not supported** (not testable; see Arm L in section 6).

## 4. S3: robustness to a style-imitating writer (H3)

| Analysis | Paired acc. | 95% CI | AUC | Tasks |
|---|---|---|---|---|
| Detector trained on H vs A, applied to H vs E | 0.799 | [0.732, 0.859] | 0.636 | 149 |
| Detector retrained on H vs E | 0.745 | [0.671, 0.812] | 0.635 | 149 |

**H3: not supported.** H3 predicted the transfer CI would include 0.50; it does not, so Arm E prompts are still detected.

## 5. Registered sensitivity analyses

| Analysis | Paired acc. | 95% CI | AUC | Tasks |
|---|---|---|---|---|
| Truncated responses excluded (none exist) | 0.970 | [0.940, 0.994] | 0.884 | 166 |
| One sample per prompt | 0.940 | [0.904, 0.970] | 0.876 | 166 |
| Binoculars-flagged prompts excluded | — | — | — | not computed yet |
| S4 (Source B prompts) | — | — | — | not available yet |

## 6. Exploratory: Arm L (length- and format-matched AI prompts)

| Analysis | Paired acc. | 95% CI | AUC | Tasks | p |
|---|---|---|---|---|---|
| H vs L, all tasks | 0.896 | [0.855, 0.932] | 0.719 | 221 | <0.001 |
| H vs L, only tasks that matched | 0.906 | [0.855, 0.950] | 0.696 | 159 | <0.001 |
| H-vs-A detector applied to H vs L | 0.882 | [0.837, 0.923] | 0.681 | 221 | — |
| Same, matched tasks only | 0.887 | [0.836, 0.931] | 0.673 | 159 | — |

## 7. Exploratory: second same-task judge (Opus 5.5 filter)

| Analysis | Paired acc. | 95% CI | AUC | Tasks | p |
|---|---|---|---|---|---|
| Primary pipeline, H vs A | 0.972 | [0.951, 0.990] | 0.897 | 287 | <0.001 |
| H-vs-A detector applied to H vs E | 0.804 | [0.745, 0.859] | 0.666 | 184 | — |
| Retrained on H vs E | 0.810 | [0.750, 0.864] | 0.660 | 184 | — |
| H vs L, all tasks | 0.898 | [0.860, 0.932] | 0.745 | 265 | <0.001 |
| H vs L, matched tasks only | 0.906 | [0.865, 0.943] | 0.724 | 192 | <0.001 |

## 8. Exploratory: writer-leak exclusions

Whole tasks removed from every arm. "Confirmed": 6 tasks whose AI prompts were read and judged to leak the writer's sandbox. "Strict": all 23 tasks with a regex-flagged Arm A or E prompt, plus the 6 confirmed.

| Analysis | All tasks | Without the 6 confirmed | Without all 23 flagged |
|---|---|---|---|
| Manipulation check | 0.994 (166) | 0.994 (165) | 0.994 (157) |
| **Primary** | 0.970 [0.940, 0.994] | 0.976 [0.952, 0.994] | 0.987 [0.968, 1.000] |
| S1a hand-crafted | 0.819 | 0.818 | 0.783 |
| S1b embeddings | 0.910 | 0.915 | 0.924 |
| S1c zero-shot judge | 0.759 | 0.758 | 0.771 |
| S3 H-vs-A detector applied to H vs E | 0.799 (149) | 0.779 (145) | 0.796 (137) |

All p-values stay below 0.001 (0.003 for the Holm-corrected S1 rows).

## 9. Exploratory: early detection (truncated responses)

| Part of response used | Paired acc. | 95% CI | AUC |
|---|---|---|---|
| First 25% | 0.946 | [0.910, 0.976] | 0.930 |
| First 50% | 0.952 | [0.916, 0.982] | 0.898 |
| First 75% | 0.967 | [0.937, 0.991] | 0.870 |
| Full response (primary) | 0.970 | [0.940, 0.994] | 0.884 |

## 10. Descriptives

**Prompts and same-task pass rates**

| Arm | Median words | Markdown share | Same-task pass (Haiku, registered) | Same-task pass (Opus) |
|---|---|---|---|---|
| H (human) | 31 | 12% | — | — |
| A (plain AI) | 576 | 99.7% | 55.7% | 96.3% |
| E (style-imitating AI) | 76 | 25.8% | 50.0% | 61.7% |
| L (length- and format-matched AI) | 42 | 10.1% | 74.2% | 88.9% |

Arm L met its length target for 73.5% of tasks. Judge agreement: 57% (A), 77% (E), 81% (L).

**Response features (means, H vs A)**

| Feature | Human prompt | AI prompt |
|---|---|---|
| Words | 511 | 640 |
| Headers | 2.54 | 3.92 |
| Bullets | 7.84 | 11.27 |
| Code blocks | 2.51 | 2.49 |
| Code share of characters | 0.37 | 0.29 |
| Questions outside code | 0.78 | 1.13 |
| Assumption statements | 0.80 | 0.62 |
| Apologies or hedges | 0.08 | 0.13 |
| Comment lines | 3.31 | 2.86 |

## Figures

Full dataset, in `results/figures/` (PNG and PDF; regenerate with `python src/analysis/figures.py`). The script recomputes out-of-fold scores and checks them against `analysis.json` and `exploratory.json` before drawing.

| Figure | Shows |
|---|---|
| `fig1_detectors` | H1 and S1: every detector beats chance; prompt length + markdown alone separates the prompts perfectly |
| `fig2_paired_scores` | Per-task scores from the H-vs-A detector on A, L and E, Opus same-task filter (97%, 89%, 80% of tasks above the diagonal; 287, 265, 184 tasks) |
| `fig3_writer_arms` | H2/H3 and Arm L: shorter or human-styled AI prompts weaken the signal but stay well above chance (Opus same-task filter; 0.80–0.97) |
| `fig4_robustness` | Primary result under the Opus filter, one sample per prompt, and the writer-leak exclusions |
| `fig5_early_detection` | Accuracy from the first 25/50/75% of each response |
| `fig6_ngrams` | Most informative n-grams for each prompt author |
| `fig7_lengths_by_arm` | Prompt and response length and markdown use by arm: prompts differ ~19× in median length, responses only 1.3×; 97–99% of responses use markdown in every arm |
| `fig8_response_features` | Response features, AI-prompt vs human-prompt responses (ratio of means, bootstrap CI) |
| `fig9_same_task_judges` | Same-task pass rates, registered (Haiku) vs Opus judge |
| `fig10_learning_curve` | Exploratory: single-response accuracy (0.5 cutoff, held-out tasks, Opus filter) vs number of training responses; unrestricted AI 70% → 82%, length-matched 60% → 68%, style-imitating ~57% → 59%. From `src/analysis/run_learning_curve.py` → `results/learning_curve.json` |

## Caveats

- The registered same-task judge passed only about half of H–A and H–E pairs, so the confirmatory analysis uses 166 of 298 tasks. The stronger Opus judge passes 287 with the same result.
- Calls went through Claude Code in headless mode, which adds the same context (including sandbox details) to every arm. Worker responses mention the sandbox path more often for AI prompts (36%) than for human prompts (18%). In an exploratory check on the interim data (145 tasks), removing these strings from responses left the primary result unchanged (0.972 unmasked, 0.979 masked). This check has not been re-run on the full dataset.
- Single worker model, single-turn tasks, no repository context.

## Still outstanding

- S4 (needs the author-written Source B prompts).
- Binoculars sensitivity analysis and the Pangram agreement check.
- Manual spot-checks.
