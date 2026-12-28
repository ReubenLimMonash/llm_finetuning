# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is
A non-commercial feasibility study: can a LoRA fine-tune of Gemma 4 E2B write good enough SQL against a manufacturing PostgreSQL database while running on a Raspberry Pi 5 with LiteRT-LM? The result informs a recommendation to clients. `README.md` has the step-by-step run order, success criteria and scoring options.

## Constraints
- **Never fine-tune on this PC** (the Windows laptop). `train/` and `export/` run only on a separate GPU PC, inside WSL2.
- `eval/test.txt` is sealed: use it only for the final baseline and final model, never for tuning. `dev` and `test` must never enter training data.
- `.env` holds the GLM API key. Keep it out of anything copied to another machine.
- `data/generate.py` may be running in the user's terminal and appending to `data/pairs.jsonl`. Do not start a second copy or rewrite that file without checking.

## Commands
There is no build step, linter or unit test suite. Checking means the harness self-tests and validators below. All need the database up.

```powershell
docker compose -f db/docker-compose.yml up -d
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python db/seed.py                                  # (re)creates mfg_a and mfg_b

.venv\Scripts\python eval/eval.py --backend gold --set dev       # must be 100%
.venv\Scripts\python eval/eval.py --backend broken --set dev     # must be 0%
.venv\Scripts\python eval/check_sets.py                          # after editing dev.txt or test.txt; rewrites the .jsonl
.venv\Scripts\python data/validate.py                            # checks train.jsonl and val.jsonl

.venv\Scripts\python eval/eval.py --backend litert --model gemma-4-E2B-it.litertlm --set dev --prompt best --name stock-best
.venv\Scripts\python eval/report.py reports/a-dev.json reports/b-dev.json
.venv\Scripts\python eval/failures.py reports/a-dev.json         # wrong answers beside the gold SQL
```

One gold query (there is no single-question option in `eval.py`, only `--limit N` for the first N):

```powershell
.venv\Scripts\python -c "from common import db, items; q={i['id']:i for i in items.load('dev')}['dev-011']; print(q['question'], db.run(q['sql']))"
```

`eval.py` overwrites `reports/<name>-<set>.json`, so give each run its own `--name`.

## Architecture
Pipeline across three machines: mock database and test sets → GLM writes training pairs (laptop) → Unsloth LoRA, merge, convert to `.litertlm` (GPU PC) → score and time (`serve/`, Pi).

- **One prompt, everywhere.** `common/prompt.py` is the only definition used by training, data generation, evaluation and serving. The schema text in it is hand-written, not derived from `db/schema.sql`, so change both together. Changing the `deploy` variant invalidates trained models and earlier scores. `plain` and `best` are the stock baselines.
- **Execution accuracy.** A reply is correct if its rows match the gold query's on both `mfg_a` and `mfg_b` (same schema and names, different seeds), which catches queries that match by accident. The data is "as of" 2026-06-30 (`prompt.TODAY`), so SQL must not use `CURRENT_DATE` or `now()`.
- **All SQL runs through `common/db.run`**: read-only role, `SELECT`/`WITH` only, one statement, timeout and row cap. Model output goes through `db.extract_sql` first. `CANNOT_ANSWER` is the expected reply for unanswerable questions.
- **Backends** in `common/llm.py` are all `messages -> reply text` functions (`glm`, OpenAI-compatible, `litert`, `hf`). Only the final answer is kept, never model reasoning.
- **Questions are authored** in `eval/*.txt` (blank-line separated: `@category [ordered]`, question, SQL). The `.jsonl` files are generated; do not edit them.
- **Anti-leakage and anti-repetition** rest on `common/sqlnorm.py`: a "skeleton" is SQL with literals and aliases removed. Generated pairs may not share a skeleton or question with `dev`/`test`, at most 3 pairs share one skeleton, and the train/val split is by skeleton.

### Data generator (`data/generate.py`)
- Category quotas are weighted by the stock model's failures: `0.05 + (1 - accuracy)` from the `--baseline` report.
- GLM writes templates; code fills placeholders from `mfg_a`, rejects queries that do not fit the category (`FITS`), return nothing, or lose fractions through integer division (`db.integer_division`); a second GLM call judges the rest.
- `run()` keeps `--workers` requests in flight. Only API calls run on threads; database work and file writes stay on the main thread.
- `--total` is the running total including saved pairs, so batches and restarts resume. `train.jsonl` and `val.jsonl` are rewritten only when a run finishes.
- To test it without API cost, replace `llm.glm` with a fake and point `generate.PAIRS` and `generate.ROOT` at a scratch folder.

### Training and export
- `train/train.py` renders examples through the chat template exactly as at inference, with loss on the reply only. Keep `use_cache=True` on the saved model: E2B gives garbage output without it.
- Unsloth and litert-torch live in separate environments (`.venv-train`, `.venv-export`, built by `train/setup.sh`) because their dependencies can clash.
- For int4, only the blockwise recipe (`dynamic_wi4b32_afp32`). Conversion of a fine-tuned model is the unproven step, so compare `hf` and `litert` results on the same questions.

## Not yet run
`train/`, `export/convert.py`, `serve/`, the `hf` backend and the WSL2 setup.
