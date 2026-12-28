"""Run every SQL answer and record what it returns, so it can be checked against its question.

  python data/run_sql.py                        # train.jsonl and val.jsonl -> data/results.jsonl
  python data/run_sql.py data/pairs.jsonl --out data/pairs_results.jsonl
  python data/run_sql.py --max-rows 0           # keep every row (default: first 20)
"""
import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import db, prompt  # noqa: E402


def plain(v):
    """Make a database value JSON friendly. Dates, times and intervals become text."""
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def record(x, database, max_rows):
    out = {"question": x["question"], "sql": x["sql"], "category": x.get("category"),
           "columns": None, "rows": None, "row_count": None, "error": None}
    if x["sql"] == prompt.REFUSE:
        return out
    try:
        columns, rows = db.run(x["sql"], database)
    except Exception as e:
        out["error"] = str(e).splitlines()[0]
        return out
    out["columns"] = columns
    out["rows"] = [[plain(v) for v in r] for r in rows[:max_rows or None]]
    out["row_count"] = len(rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", type=Path, default=[ROOT / "data" / "train.jsonl", ROOT / "data" / "val.jsonl"])
    p.add_argument("--out", type=Path, default=ROOT / "data" / "results.jsonl")
    p.add_argument("--db", choices=db.DBS, default=db.DBS[0])
    p.add_argument("--max-rows", type=int, default=20)
    a = p.parse_args()
    if a.out.resolve() in [f.resolve() for f in a.files]:
        p.error("--out must not be one of the input files")

    total = refused = failed = empty = 0
    db._connect(a.db)  # fail now, not on every row, if the database is down
    with a.out.open("w", encoding="utf-8") as f:
        for path in a.files:
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                r = {"source": f"{path.name}:{n}", **record(json.loads(line), a.db, a.max_rows)}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                total += 1
                refused += r["sql"] == prompt.REFUSE
                failed += r["error"] is not None
                empty += r["row_count"] == 0
    print(f"wrote {a.out}: {total} pairs, {refused} refusals (not run), {failed} errors, {empty} with no rows")


if __name__ == "__main__":
    main()
