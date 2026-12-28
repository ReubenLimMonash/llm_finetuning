"""Score a model on a question set by execution accuracy.

  python eval/eval.py --backend gold   --set dev                 (harness self-test, expect 100%)
  python eval/eval.py --backend broken --set dev                 (harness self-test, expect 0%)
  python eval/eval.py --backend glm    --set dev --name teacher
  python eval/eval.py --backend litert --model export/out/model.litertlm --set dev --name stock-best --prompt best
  python eval/eval.py --backend hf     --model train/out/merged --set dev --name ft-unconverted
  python eval/eval.py --backend openai --base-url http://localhost:11434/v1 --model NAME --set dev --name ollama
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import db, items, llm, prompt  # noqa: E402


def tables(sql):
    return set(re.findall(r"\b(?:from|join)\s+([a-z_]+)", sql.lower())) & set(re.findall(r"^(\w+)\(", prompt.SCHEMA, re.M))


def score(item, reply):
    """Return (correct, error type or None)."""
    pred = db.extract_sql(reply)
    gold = item["sql"]
    if gold == prompt.REFUSE:
        return (True, None) if pred == prompt.REFUSE else (False, "answered_unanswerable")
    if pred == prompt.REFUSE:
        return False, "wrong_refusal"
    for name in db.DBS:
        _, expected = db.run(gold, name)
        try:
            _, got = db.run(pred, name)
        except Exception as e:
            state = getattr(e, "sqlstate", None)
            return False, "unknown_table_or_column" if state in ("42P01", "42703") else "timeout" if state == "57014" else "not_executable"
        if not db.same_result(expected, got, item["ordered"]):
            if tables(pred) != tables(gold):
                return False, "different_tables"
            return False, "wrong_rows" if len(expected) != len(got) else "wrong_columns_or_values"
    return True, None


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"


def progress(results, total, elapsed, item_id, error):
    """One line per finished question. A line each, because model libraries log between them."""
    done = len(results)
    filled = 20 * done // total
    accuracy = sum(r["correct"] for r in results) / done
    left = elapsed / done * (total - done)
    return (f"[{'#' * filled}{'-' * (20 - filled)}] {done:>3}/{total}  {item_id} {'NO' if error else 'ok'}  "
            f"accuracy {accuracy:4.0%}  elapsed {clock(elapsed)}  left ~{clock(left)}  {error or ''}").rstrip()


def backend(a):
    if a.backend == "glm":
        return llm.glm()
    if a.backend == "openai":
        chat = llm.Chat(a.base_url, a.model, temperature=0)
        return chat
    if a.backend == "litert":
        return llm.litert(a.model)
    if a.backend == "hf":
        return llm.hf(a.model)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True, choices=["gold", "broken", "glm", "openai", "litert", "hf"])
    p.add_argument("--set", default="dev", choices=["dev", "test"])
    p.add_argument("--prompt", default="deploy", choices=prompt.VARIANTS)
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--name", help="report name (default: backend)")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4, help="parallel requests for glm and openai")
    a = p.parse_args()

    if a.set == "test" and a.backend not in ("gold", "broken"):
        print("Note: 'test' is the sealed set. Use it for baseline and final runs only, never for tuning.")
    if a.backend not in ("gold", "broken"):
        print(f"Loading the {a.backend} backend...", flush=True)
    ask = backend(a)

    def answer(item):
        started = time.time()
        if a.backend == "gold":
            reply = item["sql"]
        elif a.backend == "broken":
            reply = "SELECT 'broken'"
        else:
            reply = ask(prompt.messages(item["question"], a.prompt))
        return item, reply, time.time() - started

    # Only remote APIs can take several requests at once. Scoring stays on this thread.
    remote = a.backend in ("glm", "openai")
    pool = ThreadPoolExecutor(a.workers if remote else 1)
    selected = items.load(a.set)[: a.limit]
    results = []
    print(f"Running {len(selected)} questions. A line appears after each answer.", flush=True)
    began = time.time()
    for item, reply, seconds in pool.map(answer, selected) if remote else map(answer, selected):
        ok, error = score(item, reply)
        results.append({"id": item["id"], "category": item["category"], "correct": ok, "error": error,
                        "seconds": round(seconds, 2), "question": item["question"], "reply": reply})
        print(progress(results, len(selected), time.time() - began, item["id"], error), flush=True)
    if a.backend == "glm":
        print(f"tokens {ask.tokens}")

    out = ROOT / "reports" / f"{a.name or a.backend}-{a.set}.json"
    out.write_text(json.dumps({"name": a.name or a.backend, "set": a.set, "prompt": a.prompt, "results": results}, indent=1), encoding="utf-8")
    print(f"\naccuracy {sum(r['correct'] for r in results) / len(results):.1%} on {len(results)} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
