"""Generate training pairs with GLM, weighted towards the categories the stock model fails.

  python data/generate.py --pilot 100                                  # small run, shows token use
  python data/generate.py --total 4000 --baseline reports/stock-best-dev.json

Appends to data/pairs.jsonl (safe to stop and rerun), then rewrites train.jsonl and val.jsonl.
Only the model's final answer is kept, never its reasoning.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import db, items, llm, prompt, sqlnorm  # noqa: E402

PAIRS = ROOT / "data" / "pairs.jsonl"
MAX_PER_SKELETON = 3  # low, so the model sees many query shapes rather than one with swapped values
SHOWN = 30  # earlier questions quoted back to GLM so it writes something else
EXPECTED = 10  # pairs one request is counted on to give, so a nearly full category is not over-asked
STALLS = 6  # give a category up after this many requests in a row add nothing

GUIDE = {
    "filter": "filters and counts on ONE table: no joins and no subqueries",
    "join2": "joins of 2 or 3 tables",
    "join4": "joins of 4 or more tables",
    "having": "aggregation with GROUP BY and HAVING",
    "date": "date ranges, relative dates, shifts, months, differences between dates and timestamps",
    "subquery": "subqueries, NOT EXISTS, CTEs, comparisons against averages, top-per-group",
    "window": "window functions: ranking, running totals, LAG, moving averages, top N per group",
    "bom": "bill of materials and routing, including recursive CTEs over multiple BOM levels and unit conversion",
    "terms": "business terms from the business rules (scrap rate, yield, OEE, on-time delivery, reject rate, available stock)",
    "nulls": "NULL handling, LEFT JOINs that must keep zero rows, and soft-deleted rows",
    "unanswerable": "requests the database cannot answer, or that ask to change data",
}

# Each request is pointed at one of these, so parallel and repeated calls do not ask for the same thing.
AREAS = [
    "plants, work centers and machines (capacity, age, cycle times, status)",
    "operators, shifts, skills and hiring",
    "items, units of measure and standard cost",
    "bills of materials and routing operations",
    "customers, sales orders and order lines",
    "suppliers, purchase orders and goods receipts",
    "production orders (planned against actual, priority, lateness)",
    "production runs (output, scrap, rework by operator, shift, machine or item)",
    "downtime events and reasons",
    "maintenance orders and cost",
    "inspections and defects",
    "inventory lots and inventory transactions",
]
FOCUS = {
    "bom": [
        "multi-level explosion of one item", "where-used: which parents contain a component, at any depth",
        "material cost rolled up from component std_cost", "scrap_pct and gross quantities", "routing time per unit or per batch",
        "routing operations by work center", "stock on hand against what a build needs", "BOM changes over time (eff_from, eff_to)",
        "raw materials only at the bottom of the tree", "open production orders and the components they require",
    ],
    "terms": [
        "scrap rate", "first pass yield", "OEE", "on-time delivery", "overdue order lines", "supplier reject rate",
        "available stock", "revenue", "unplanned downtime",
    ],
}

def joins(sql):
    return len(re.findall(r"\bjoin\b", sql, flags=re.I))


def has(pattern, sql):
    return re.search(pattern, sql, flags=re.I) is not None


# GLM drifts from the requested kind when steered to a topic, so check what code can check.
FITS = {
    "filter": lambda q: joins(q) == 0 and len(re.findall(r"\bselect\b", q, flags=re.I)) == 1,
    "join2": lambda q: joins(q) in (1, 2),
    "join4": lambda q: joins(q) >= 3,
    "having": lambda q: has(r"\bhaving\b", q),
    "date": lambda q: has(r"\w_(dt|ts|tm)\b", q),
    "window": lambda q: has(r"\bover\s*\(", q),
    "bom": lambda q: has(r"\b(bom|routing_op)\b", q),
}

ASK = """Write {n} different training examples of this kind: {guide}.
Vary the tables, wording (terse shop-floor phrasing as well as full sentences) and difficulty.
Take the subject from: {focus}. The kind above comes first: drop the subject where it does not suit the kind.
Each of the {n} must need a differently built query (different tables, joins, filters, grouping or output), not one query with other values.{done}
Each example is a template. Return JSON only:
{{"templates": [{{
 "question": "... {{name}} ...",
 "rephrasings": ["same meaning, different words, same placeholders", "another"],
 "sql": "one SELECT statement, with placeholders like '{{name}}'",
 "params_sql": "SELECT DISTINCT col AS name FROM table  -- supplies real values; empty string if no placeholder",
 "ordered": false
}}]}}
Rules: each question states which columns to show; with LIMIT, state how ties break; SQL follows the business rules exactly; do not use CURRENT_DATE or now(); cast to numeric before dividing integers."""

ASK_UNANSWERABLE = """Write {n} different questions a factory user might ask that this database cannot answer, or that ask to insert, update or delete data.
Make many of them sound close to the schema (they mention real tables' subjects but need a missing field).
Centre this set on: {focus}.{done}
Return JSON only: {{"questions": ["...", "..."]}}"""

JUDGE = """For each numbered pair, decide whether the SQL answers the question exactly under the business rules: right filters, joins, grouping, columns, and nothing missing.
Return JSON only: {{"verdicts": [true, false, ...]}} with one entry per pair, in order.

{pairs}"""


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


def ask_json(chat, user):
    system = prompt.system_prompt("deploy").replace(prompt.TASK, "You create training data for a text-to-SQL model on this PostgreSQL database.")
    for attempt in range(3):
        try:
            return parse_json(chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   response_format={"type": "json_object"}))
        except (ValueError, KeyError) as e:
            error = e
        except RuntimeError as e:  # already retried inside the client; skip this call
            error = e
            break
    print(f"  call skipped: {error}")
    return {}


def already(pairs, category, rng):
    """Some earlier questions of this category, one per query shape, for GLM to steer away from."""
    shapes = {}
    for x in pairs:
        if x["category"] == category:
            key = x["question"] if x["sql"] == prompt.REFUSE else sqlnorm.skeleton(x["sql"])
            shapes[key] = x["question"]
    if not shapes:
        return ""
    shown = rng.sample(list(shapes.values()), min(SHOWN, len(shapes)))
    return "\nAlready written, so do not repeat these or close variants:\n" + "\n".join(f"- {q}" for q in shown)


def answers(sql):
    """True when the query runs on both databases and returns something on at least one."""
    found = False
    for name in db.DBS:
        _, rows = db.run(sql, name)
        found = found or any(v is not None for r in rows for v in r)
    return found


def fill(text, values):
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def instances(template, rng):
    """Turn one template into up to MAX_PER_SKELETON concrete (question, sql, ordered) rows."""
    phrasings = [template["question"], *template.get("rephrasings", [])]
    if template.get("params_sql", "").strip():
        names, rows = db.run(template["params_sql"])
        rng.shuffle(rows)
        rows = rows[:MAX_PER_SKELETON]
    else:
        names, rows = [], [()] * min(len(phrasings), MAX_PER_SKELETON)
    out = []
    for i, row in enumerate(rows):
        values = dict(zip(names, map(str, row)))
        question = fill(phrasings[i % len(phrasings)], values)
        sql = fill(template["sql"], {k: v.replace("'", "''") for k, v in values.items()}).strip().rstrip(";")
        if "{" not in question and "{" not in sql and answers(sql) and not db.integer_division(sql):
            out.append((question, sql, bool(template.get("ordered"))))
    return out


def judged(chat, rows):
    """Second pass: check one instance of each phrasing and drop the whole template if most fail."""
    sample = rows[:3]
    pairs = "\n\n".join(f"{i + 1}. Q: {q}\nSQL: {s}" for i, (q, s, _) in enumerate(sample))
    verdicts = ask_json(chat, JUDGE.format(pairs=pairs)).get("verdicts", [])
    return len(verdicts) == len(sample) and all(v is True for v in verdicts)


def quotas(total, baseline):
    accuracy = {c: 0.5 for c in items.CATEGORIES}
    if baseline:
        results = json.loads(Path(baseline).read_text(encoding="utf-8"))["results"]
        for c in items.CATEGORIES:
            rows = [r["correct"] for r in results if r["category"] == c]
            accuracy[c] = sum(rows) / len(rows) if rows else 0.5
    else:
        print("No --baseline given: every category gets the same share.")
    weight = {c: 0.05 + (1 - a) for c, a in accuracy.items()}
    return {c: round(total * w / sum(weight.values())) for c, w in weight.items()}


def read_pairs():
    if not PAIRS.exists():
        return []
    return [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]


def split(pairs, rng):
    """90/10 split by SQL structure, so validation queries are not copies of training ones."""
    groups = {}
    for p in pairs:
        key = p["question"] if p["sql"] == prompt.REFUSE else sqlnorm.skeleton(p["sql"])
        groups.setdefault(key, []).append(p)
    keys = sorted(groups)
    rng.shuffle(keys)
    val, train = [], []
    for key in keys:
        (val if len(val) < len(pairs) * 0.1 else train).extend(groups[key])
    rng.shuffle(train)
    for name, rows in (("train", train), ("val", val)):
        (ROOT / "data" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"train {len(train)}, val {len(val)}")


def run(chat, rng, workers, pairs, have, target, keep):
    """Keep `workers` requests in flight until every category is full.

    Only the API calls run on other threads. Queries and saving stay on this one.
    A "batch" is one generation request together with the checks of its templates.
    """
    stalls = {c: 0 for c in items.CATEGORIES}
    expected = {c: 0 for c in items.CATEGORIES}  # pairs that open batches may still add
    focus_left = {c: [] for c in items.CATEGORIES}
    checks, flying = deque(), {}

    def neediest():
        short = {c: (target[c] - have[c] - expected[c]) / target[c] for c in items.CATEGORIES
                 if have[c] < target[c] and stalls[c] < STALLS}
        best = max(short, key=short.get, default=None)
        return best if best and short[best] > 0 else None

    def request(category):
        if not focus_left[category]:
            focus = FOCUS.get(category, AREAS)
            focus_left[category] = rng.sample(focus, len(focus))
        focus, done = focus_left[category].pop(), already(pairs, category, rng)
        if category == "unanswerable":
            return ASK_UNANSWERABLE.format(n=min(25, target[category] - have[category] + 3), focus=focus, done=done)
        return ASK.format(n=5, guide=GUIDE[category], focus=focus, done=done)

    def close(batch):
        category = batch["category"]
        expected[category] -= batch["expected"]
        stalls[category] = 0 if batch["kept"] else stalls[category] + 1
        print(f"{category}: {have[category]}/{target[category]}  total {sum(have.values())}  "
              f"in flight {len(flying)}  tokens {chat.tokens}", flush=True)
        if stalls[category] == STALLS:
            print(f"  giving up on {category}: {STALLS} requests in a row added nothing")

    def generated(batch, reply):
        category, candidates = batch["category"], []
        if category == "unanswerable":
            for question in reply.get("questions", []):
                batch["kept"] += keep(question, prompt.REFUSE, category, False)
        for template in reply.get("templates", []) if category != "unanswerable" else []:
            try:
                if not FITS.get(category, bool)(template["sql"]):
                    print(f"  dropped template: not a {category} query")
                    continue
                rows = instances(template, rng)
            except Exception as e:  # bad SQL from the teacher is expected
                print(f"  dropped template: {str(e).splitlines()[0][:100]}")
                continue
            if rows:
                candidates.append(rows)
        expected[category] -= batch["expected"]
        batch["expected"] = sum(map(len, candidates))
        expected[category] += batch["expected"]
        batch["open"] = len(candidates)
        checks.extend((batch, rows) for rows in candidates)
        if not candidates:
            close(batch)

    with ThreadPoolExecutor(workers) as pool:
        while True:
            while len(flying) < workers:
                if checks:  # checks first: they turn finished templates into saved pairs
                    batch, rows = checks.popleft()
                    flying[pool.submit(judged, chat, rows)] = (batch, rows)
                    continue
                category = neediest()
                if category is None:
                    break
                batch = {"category": category, "expected": EXPECTED, "open": 0, "kept": 0}
                expected[category] += EXPECTED
                flying[pool.submit(ask_json, chat, request(category))] = (batch, None)
            if not flying:
                break
            # the timeout lets Ctrl+C through on Windows
            for future in wait(flying, timeout=1, return_when=FIRST_COMPLETED).done:
                batch, rows = flying.pop(future)
                if rows is None:
                    generated(batch, future.result())
                    continue
                if future.result():
                    for question, sql, ordered in rows:
                        batch["kept"] += keep(question, sql, batch["category"], ordered)
                batch["open"] -= 1
                if not batch["open"]:
                    close(batch)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--total", type=int, default=4000)
    p.add_argument("--pilot", type=int, help="generate about this many pairs and report token use")
    p.add_argument("--baseline", help="eval report of the stock model on dev, for weighting")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    chat, rng, started = llm.glm(), random.Random(a.seed), time.time()
    held_out = [i for name in ("dev", "test") for i in items.load(name)]
    blocked_q = {sqlnorm.question(i["question"]) for i in held_out}
    blocked_sql = {sqlnorm.skeleton(i["sql"]) for i in held_out if i["sql"] != prompt.REFUSE}

    pairs = read_pairs()
    seen_q = {sqlnorm.question(x["question"]) for x in pairs}
    per_skeleton, have = {}, {c: 0 for c in items.CATEGORIES}
    for x in pairs:
        have[x["category"]] += 1
        key = sqlnorm.skeleton(x["sql"])
        per_skeleton[key] = per_skeleton.get(key, 0) + 1
    start_count = len(pairs)
    target = quotas(a.pilot or a.total, a.baseline)
    if a.pilot:
        target = {c: have[c] + n for c, n in target.items()}

    def keep(question, sql, category, ordered):
        q = sqlnorm.question(question)
        if q in seen_q or q in blocked_q or have[category] >= target[category]:
            return False
        if sql != prompt.REFUSE:
            key = sqlnorm.skeleton(sql)
            if key in blocked_sql or per_skeleton.get(key, 0) >= MAX_PER_SKELETON:
                return False
            per_skeleton[key] = per_skeleton.get(key, 0) + 1
        record = {"question": question, "sql": sql, "category": category, "ordered": ordered}
        seen_q.add(q)
        have[category] += 1
        pairs.append(record)
        with PAIRS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return True

    run(chat, rng, a.workers, pairs, have, target, keep)

    made = len(pairs) - start_count
    split(pairs, rng)
    shapes = {sqlnorm.skeleton(x["sql"]) for x in pairs if x["sql"] != prompt.REFUSE}
    print(f"new pairs {made}, tokens {chat.tokens}")
    print(f"{len(shapes)} query shapes, {(time.time() - started) / 60:.0f} minutes")
    if a.pilot and made:
        total = sum(chat.tokens.values())
        print(f"about {total / made:.0f} tokens per pair, so {a.total} pairs need about {total / made * a.total / 1e6:.1f} million tokens")


if __name__ == "__main__":
    main()
