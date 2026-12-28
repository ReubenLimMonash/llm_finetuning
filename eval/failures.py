"""Show each wrong answer beside the gold query.

  python eval/failures.py reports/teacher-dev.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import items  # noqa: E402


def main(path):
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    gold = {i["id"]: i for i in items.load(run["set"])}
    for r in run["results"]:
        if not r["correct"]:
            print(f"## {r['id']} {r['category']} {r['error']}\nQ: {r['question']}\nGOLD: {gold[r['id']]['sql']}")
            print(f"MODEL: {' '.join(r['reply'].split())}\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
