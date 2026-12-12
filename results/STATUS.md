# Run status (written 2026-12-12 ~08:30 UTC)

## Summary: the overnight run did not finish. No responses for the main study exist yet.

**Stopped by Claude Code because the PC ran out of memory.** The driver was stopped automatically when free RAM fell
below ~1 GB of 7.4 GB (Chrome open, plus up to 6 parallel Claude Code processes). Claude did not restart it,
because restarting while memory is short could just repeat the problem. Parallel calls are now 3 instead of 6.

## What is done
- **Screening is complete.** 2,400 candidates (3 batches) gave 479 included prompts; the expansion rule worked as
  registered. Exclusion counts are in `data/logs/screen_run.log`.
- **The pilot caught a serious problem, and it is fixed.** Claude Code's injected environment block (temp folder,
  Windows/PowerShell, "not a git repository") reached the *writers*. They copied it into **125/300 briefs** and
  **5/5 pilot Arm A prompts**. That would have handed the classifier a harness artifact instead of an authorship
  signal. Claude stopped generation before any main unit was completed, and added one guard sentence to the brief,
  Arm A and Arm E instructions (see `DEVIATIONS.md`, 08:18Z entry). **Please review this change; it was made while
  you slept.** In a test it cut leaks from 174 to 1 of the same 408 briefs.
- **Re-briefing is 408/535 done.** It resumes from where it stopped.

## To restart (from the project folder, ideally with Chrome closed)
Run it in your own terminal so Claude Code's memory monitor can't stop it:

    .venv\Scripts\python src\run_all.py

Every stage resumes. Progress is written to this file; details are in `data/logs/run_all.log`.
Estimated time at 3 parallel calls: ~15 min re-brief, ~5 min pilot, then ~6–8 h for 300 task units, plus judge and analysis.

## Still waiting on you
1. Review the writer-guard deviation.
2. Source B: after `assign` runs, write 40 prompts from `data/source_b/BRIEFS_FOR_AUTHOR.md`.
3. Spot-checks: `src/spotcheck.py` writes the 30-item CSVs to `data/spotcheck/`.
4. Binoculars (Colab GPU, `src/binoculars_colab.py`) and the 50-prompt Pangram check.
