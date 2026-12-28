"""Run every gold query on both databases, check dev/test are disjoint, and write the JSONL files."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import db, items, prompt, sqlnorm  # noqa: E402

failures, warnings, sets = [], [], {}
for name in ("dev", "test"):
    sets[name] = items.parse(ROOT / "eval" / f"{name}.txt")
    for it in sets[name]:
        if it["category"] not in items.CATEGORIES:
            failures.append(f"{it['id']}: unknown category {it['category']}")
        if it["sql"] == prompt.REFUSE:
            continue
        for d in db.DBS:
            try:
                _, rows = db.run(it["sql"], d)
                if not rows or all(v is None for r in rows for v in r):
                    warnings.append(f"{it['id']} {d}: empty result")
            except Exception as e:
                failures.append(f"{it['id']} {d}: {str(e).splitlines()[0]}")

questions = Counter(sqlnorm.question(i["question"]) for s in sets.values() for i in s)
failures += [f"duplicate question: {q}" for q, n in questions.items() if n > 1]
dev_sql = {sqlnorm.skeleton(i["sql"]): i["id"] for i in sets["dev"] if i["sql"] != prompt.REFUSE}
for it in sets["test"]:
    key = sqlnorm.skeleton(it["sql"])
    if key in dev_sql:
        failures.append(f"{it['id']} has the same SQL structure as {dev_sql[key]}")

print("\n".join(failures + warnings))
for name, s in sets.items():
    print(name, len(s), dict(Counter(i["category"] for i in s)))
print(f"{len(failures)} failures, {len(warnings)} empty-result warnings")
if failures:
    sys.exit(1)
for name, s in sets.items():
    (ROOT / "eval" / f"{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in s), encoding="utf-8")
