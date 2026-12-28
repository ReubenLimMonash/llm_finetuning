"""Check train.jsonl and val.jsonl, and draw a sample for human review.

  python data/validate.py               # checks
  python data/validate.py --sample 200  # also writes data/review.csv (mark wrong rows with x)
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import db, items, prompt, sqlnorm  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int)
    a = p.parse_args()
    held_out = [i for name in ("dev", "test") for i in items.load(name)]
    blocked_q = {sqlnorm.question(i["question"]) for i in held_out}
    blocked_sql = {sqlnorm.skeleton(i["sql"]) for i in held_out if i["sql"] != prompt.REFUSE}

    failures, rows = [], []
    for name in ("train", "val"):
        path = ROOT / "data" / f"{name}.jsonl"
        data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for n, x in enumerate(data, 1):
            if sqlnorm.question(x["question"]) in blocked_q:
                failures.append(f"{name}:{n} question is in dev/test")
            if x["sql"] == prompt.REFUSE:
                continue
            if sqlnorm.skeleton(x["sql"]) in blocked_sql:
                failures.append(f"{name}:{n} SQL structure is in dev/test")
            try:
                for d in db.DBS:
                    db.run(x["sql"], d)
                if db.integer_division(x["sql"]):
                    failures.append(f"{name}:{n} integer division loses the fraction")
            except Exception as e:
                failures.append(f"{name}:{n} {str(e).splitlines()[0]}")
        print(name, len(data), dict(Counter(x["category"] for x in data)))
        rows += data

    print("\n".join(failures[:50]))
    print(f"{len(failures)} failures")
    if a.sample:
        with (ROOT / "data" / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["wrong", "category", "question", "sql"])
            for x in random.Random(1).sample(rows, min(a.sample, len(rows))):
                w.writerow(["", x["category"], x["question"], x["sql"]])
        print("wrote data/review.csv; more than 5% wrong means fix the generator and regenerate")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
