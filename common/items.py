"""Read the authored question files and the JSONL built from them."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["filter", "join2", "join4", "having", "date", "subquery", "window", "bom", "terms", "nulls", "unanswerable"]


def parse(path):
    """Blocks are separated by blank lines: '@category [ordered]', the question, then SQL."""
    items = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8").strip()):
        head, question, *sql = block.strip().split("\n")
        tag = head.lstrip("@").split()
        items.append({"id": f"{Path(path).stem}-{len(items) + 1:03d}", "category": tag[0],
                      "ordered": "ordered" in tag[1:], "question": question.strip(), "sql": "\n".join(sql).strip()})
    return items


def load(name):
    path = ROOT / "eval" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
