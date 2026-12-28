"""Read-only query execution and result comparison."""
import os
import re
from datetime import date, datetime
from decimal import Decimal
from itertools import permutations

import psycopg

from common.prompt import REFUSE

DBS = ("mfg_a", "mfg_b")
MAX_ROWS = 5000


def dsn(db):
    host = os.getenv("PGHOST", "127.0.0.1")
    port = os.getenv("PGPORT", "5433")
    return f"host={host} port={port} dbname={db} user=reader password=reader"


def extract_sql(text):
    """Return the statement (or REFUSE) from a model reply."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1)
    text = text.strip()
    if REFUSE in text:
        return REFUSE
    return text.rstrip("; \n")


def run(sql, db="mfg_a", timeout_ms=5000):
    """Run one SELECT/WITH statement as the read-only role. Raises on anything else."""
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";")
    if not re.match(r"\(*\s*(select|with)\b", body, flags=re.I):
        raise ValueError("only SELECT statements are allowed")
    conn = _connect(db)
    try:
        conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
        # prepare=True uses the extended protocol, which rejects multiple statements
        cur = conn.execute(body, prepare=True)
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            raise ValueError("too many rows")
        return [d.name for d in cur.description], rows
    finally:
        conn.rollback()


_connections = {}


def _connect(db):
    """One read-only connection per database, reused because connecting is slow."""
    conn = _connections.get(db)
    if conn is None or conn.closed:
        conn = _connections[db] = psycopg.connect(dsn(db), autocommit=False, prepare_threshold=None)
        conn.read_only = True
    return conn


def integer_division(sql):
    """True when a "/" loses the fraction: the result changes if each dividend is made non-integer."""
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S)
    if "/" not in body:
        return False
    exact = body.replace("/", "* 1.0 /")
    return any(not same_result(run(body, d)[1], run(exact, d)[1], False) for d in DBS)


def norm(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float, Decimal)):
        return f"{float(v):.4f}"
    if isinstance(v, datetime):
        return v.date().isoformat() if v.time().isoformat() == "00:00:00" else v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return str(v).strip()


def same_result(gold, pred, ordered):
    """Same rows, allowing the columns to be in a different order."""
    g = [tuple(map(norm, r)) for r in gold]
    p = [tuple(map(norm, r)) for r in pred]
    if len(g) != len(p):
        return False
    if not g:
        return True
    n = len(g[0])
    if len(p[0]) != n:
        return False
    gcols = [sorted(r[i] for r in g) for i in range(n)]
    pcols = [sorted(r[i] for r in p) for i in range(n)]
    orders = permutations(range(n)) if n <= 7 else [tuple(range(n))]
    for order in orders:
        if any(gcols[i] != pcols[order[i]] for i in range(n)):
            continue
        q = [tuple(r[j] for j in order) for r in p]
        if (q == g) if ordered else (sorted(q) == sorted(g)):
            return True
    return False
