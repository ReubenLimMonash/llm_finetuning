# Gemma 4 E2B text-to-SQL for manufacturing

Feasibility study: does fine-tuning make a small model good enough to query a manufacturing database on a Raspberry Pi 5?

| Machine | Does |
|---|---|
| This PC (Windows) | database, test sets, GLM data generation, validation. **No fine-tuning.** |
| Training PC (Windows with WSL2) | fine-tune, convert, score |
| Raspberry Pi 5 | run and time the model |

## Database (any PC)
```
docker compose -f db/docker-compose.yml up -d
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Linux: .venv/bin/python
.venv\Scripts\python db/seed.py
.venv\Scripts\python eval/eval.py --backend gold --set dev   # must print 100%
```

## Step 1: teacher check (this PC)
Copy `.env.example` to `.env`, add your key, then:
```
.venv\Scripts\python eval/eval.py --backend glm --set dev --name teacher
```
Go on if accuracy is above 85%. Result: 95.5% with `reasoning_effort=max` (the default), 84.5% without.

## Step 2: pilot data (this PC)
```
.venv\Scripts\python data/generate.py --pilot 100
.venv\Scripts\python data/validate.py
```
It prints the token use for the full run.

## Step 3: set up the training PC (Windows)
Everything there runs inside WSL2 (Ubuntu), because the converter is built for Linux.

On Windows:
1. Install or update the NVIDIA driver. Do **not** install a driver inside Ubuntu.
2. In an administrator PowerShell run `wsl --install -d Ubuntu-24.04`, restart, and create the Ubuntu user.
3. Install Docker Desktop and turn on Settings > Resources > WSL integration for Ubuntu-24.04.
4. Copy `llm_finetuning-handover.zip` over (it has no `.env` or `.venv`), for example to `Downloads`.

In the Ubuntu terminal (keep the project in the Linux home folder; `/mnt/c` is slow):
```
nvidia-smi                      # must list the GPU
sudo apt update && sudo apt install -y python3-venv unzip
unzip "/mnt/c/Users/<windows-user>/Downloads/llm_finetuning-handover.zip" -d ~/llm_finetuning
cd ~/llm_finetuning
bash train/setup.sh
docker compose -f db/docker-compose.yml up -d
.venv-train/bin/python db/seed.py
.venv-train/bin/python eval/eval.py --backend gold --set dev   # must print 100%
```
If conversion is killed for lack of memory, raise the WSL2 limit: put `[wsl2]` and `memory=24GB` (less than the PC's RAM) on two lines in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`.

## Step 4: round trip first (training PC, then Pi)
```
.venv-train/bin/python train/train.py --smoke
.venv-export/bin/python export/convert.py --model train/out/merged --out export/out/smoke-wi8
.venv-train/bin/python  eval/eval.py --backend hf     --model train/out/merged --set dev --limit 20 --name smoke-hf
.venv-export/bin/python eval/eval.py --backend litert --model export/out/smoke-wi8/model.litertlm --set dev --limit 20 --name smoke-litert
.venv-train/bin/python  eval/report.py reports/smoke-hf-dev.json reports/smoke-litert-dev.json
```
Also try `--recipe dynamic_wi4b32_afp32` and `--template checkpoint`, and keep what matches the unconverted model best.

On the Pi (`pip install litert-lm-api` in a venv, copy the `.litertlm` file and the project):
```
python3 serve/bench.py model.litertlm
```
**Gate:** converted replies match closely, and response time is acceptable (60 s or less). If not, use GGUF with Ollama instead; `eval.py --backend openai` scores it.

## Step 5: baseline (training PC)
```
.venv-export/bin/python export/convert.py --model unsloth/gemma-4-E2B-it --out export/out/stock
.venv-export/bin/python eval/eval.py --backend litert --model export/out/stock/model.litertlm --set dev --prompt plain --name stock-plain
.venv-export/bin/python eval/eval.py --backend litert --model export/out/stock/model.litertlm --set dev --prompt best  --name stock-best
```

## Step 6: full data (this PC)
Copy `reports/stock-best-dev.json` back, then:
```
.venv\Scripts\python data/generate.py --total 4000 --baseline reports/stock-best-dev.json
.venv\Scripts\python data/validate.py --sample 200
```
Review `data/review.csv`. Over 5% wrong: fix and regenerate. Pilot pairs stay in `data/pairs.jsonl`; delete it to start clean.

## Step 7: train and evaluate (training PC)
```
.venv-train/bin/python train/train.py --rank 16 --epochs 3
.venv-export/bin/python export/convert.py --model train/out/merged --out export/out/ft
.venv-export/bin/python eval/eval.py --backend litert --model export/out/ft/model.litertlm --set dev --name ft
.venv-train/bin/python eval/report.py reports/stock-best-dev.json reports/ft-dev.json
```
Tune on `dev`. When finished, run `--set test` once for `stock-best` and the final model.

**Success:** test accuracy at least 80% and 20 points above `stock-best`; no category down more than 5 points; conversion costs at most 3 points.

## Scoring options (`eval/eval.py`)
The script puts each question to a "backend", runs the returned SQL on both mock databases, and compares the rows with those of the correct ("gold") query. The result is saved as `reports/<name>-<set>.json`.

### `--backend`: who answers
| Value | Answers come from | Use |
|---|---|---|
| `gold` | the correct SQL stored with each question; **no model is called** | self-test of the database and scoring. Must print 100%. It says nothing about any model. |
| `broken` | the same wrong query, `SELECT 'broken'`, every time; no model | self-test the other way. Must print 0%. |
| `glm` | GLM through your API key | teacher check |
| `hf` | a model folder in Hugging Face format (`--model`) | fine-tuned model before conversion |
| `litert` | a `.litertlm` file (`--model`) | converted model, as it runs on the Pi |
| `openai` | any OpenAI-compatible server (`--base-url`, `--model`) | for example Ollama |

If `gold` scores below 100%, fix that first (database not seeded, not running, or a faulty test question). Other scores can't be trusted until it passes.

### `--prompt`: how much the model is told
This picks the system prompt sent before each question. The questions and the scoring stay the same.

| Value | The model gets | Use |
|---|---|---|
| `plain` | instruction, today's date, table and column names | stock baseline 1: the model with little help |
| `best` | instruction, tables, meaning of codes and keys, business rules, 3 worked examples | stock baseline 2: the best result without fine-tuning, which the fine-tune must beat |
| `deploy` (default) | the same as `best` without the examples | training, the fine-tuned model and the app on the Pi. Shorter, so faster on the Pi. |

`plain` against `best` shows how much better prompting alone helps. `best` against the fine-tuned model shows what fine-tuning adds. `--prompt` has no effect on `gold` and `broken`.

### Other options
- `--set dev|test`: which 200 questions. Keep `test` for the final baseline and final model only.
- `--name`: report name (default: the backend).
- `--limit N`: only the first N questions.
- `--workers N`: parallel requests, for `glm` and `openai` only (default 4).

## Files
- `common/prompt.py`: the one prompt used by training, scoring and serving. Changing it means retraining.
- `eval/dev.txt`, `eval/test.txt`: questions and gold SQL. After editing, run `eval/check_sets.py`.
- `db/schema.sql`, `db/seed.py`: the mock database (`mfg_a`, `mfg_b`), dated as of 2026-06-30.

## Not yet verified
- The data generator has only been run at pilot size (about 100 pairs), not at 4,000.
- The WSL2 setup in step 3 has not been tried.
- `train.py`, `convert.py`, `serve/` and the `hf` backend have never been run. They follow the current Unsloth, litert-torch and LiteRT-LM documentation.
- The `litert` backend has been run on the Windows laptop with the ready-made model, not yet with a model converted here.
- The test questions and gold SQL were written by Claude. All queries run, but a person should check that each matches its question.
