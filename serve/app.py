"""Ask a question, get SQL, run it read-only. Runs on the Pi or a PC.

  python serve/app.py --model model.litertlm "How many machines are under maintenance?"
  python serve/app.py --model model.litertlm --no-run "..."     # print SQL only (no database needed)

Set PGHOST / PGPORT to reach the database.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import llm, prompt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--model", required=True)
    p.add_argument("--no-run", action="store_true")
    a = p.parse_args()

    ask = llm.litert(a.model)
    started = time.time()
    reply = ask(prompt.messages(a.question))
    seconds = time.time() - started

    from common import db  # needs psycopg, so imported after the model has answered

    sql = db.extract_sql(reply)
    print(f"{sql}\n({seconds:.1f} s)")
    if a.no_run or sql == prompt.REFUSE:
        return
    names, rows = db.run(sql)
    print(" | ".join(names))
    for row in rows[:50]:
        print(" | ".join(str(v) for v in row))
    print(f"{len(rows)} row(s)")


if __name__ == "__main__":
    main()
