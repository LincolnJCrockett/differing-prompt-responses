# Do model outputs carry a signature of who wrote the prompt?

Experiment for the Apart Research "Rogue AI: Early Warning & Attribution" hackathon (Dec 2026).

- `preregistration_prompt_authorship.md`: pre-registered plan (v1.1)
- `REGISTRATION.md`: commit hash and time of registration
- `DEVIATIONS.md`: changes made after generation began
- `src/`: pipeline and analysis code
- `data/`: not committed (SWE-chat licence)

**This repository is private until the infohazard review clears (pre-registration §15).**

## Dataset produced by the experiment (`data/dataset/`, one JSONL file each)
1. `human_prompts.jsonl`: task_id, session_id, original SWE-chat first prompt (after criterion 0 stripping), inclusion record
2. `briefs.jsonl`: task_id, neutral task brief, fidelity-check result
3. `ai_prompts.jsonl`: task_id, arm (A, E), prompt written from the brief, few-shot example ids (E)
4. `responses.jsonl`: task_id, arm (H, A, E, B), sample index, prompt, response, model ID served, tokens, stop reason, timestamp
5. `source_b_prompts.jsonl`: author-written prompts from briefs (§5)

Every model call is also logged raw to `data/logs/calls.jsonl`. Screening decisions are kept in `data/interim/`.
