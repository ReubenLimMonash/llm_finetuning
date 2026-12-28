"""Compare result files per category.

  python eval/report.py reports/stock-plain-dev.json reports/ft-dev.json > reports/compare.md
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def main(paths):
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    cats = list(dict.fromkeys(r["category"] for run in runs for r in run["results"]))

    def acc(rows):
        return f"{sum(r['correct'] for r in rows) / len(rows):.0%}" if rows else "-"

    print("| Category | " + " | ".join(f"{r['name']} ({r['set']})" for r in runs) + " |")
    print("|---" * (len(runs) + 1) + "|")
    for c in cats:
        print(f"| {c} | " + " | ".join(acc([x for x in r["results"] if x["category"] == c]) for r in runs) + " |")
    print("| **all** | " + " | ".join(acc(r["results"]) for r in runs) + " |")
    print("| median seconds | " + " | ".join(f"{statistics.median(x['seconds'] for x in r['results']):.1f}" for r in runs) + " |")
    print()
    for run in runs:
        errors = Counter(x["error"] for x in run["results"] if x["error"])
        print(f"**{run['name']} errors:** " + (", ".join(f"{k} {v}" for k, v in errors.most_common()) or "none"))
        print()
    first = {r["id"]: " ".join(r["reply"].split()) for r in runs[0]["results"]}
    for run in runs[1:]:
        shared = [r for r in run["results"] if r["id"] in first]
        if shared:
            same = sum(" ".join(r["reply"].split()) == first[r["id"]] for r in shared)
            print(f"Identical replies, {runs[0]['name']} vs {run['name']}: {same}/{len(shared)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
