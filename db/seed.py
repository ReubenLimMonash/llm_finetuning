"""Create and fill two differently seeded databases (mfg_a, mfg_b) plus a read-only role.

Names and codes are the same in both, so literals in questions exist in both.
Quantities, dates and links differ, which catches queries that match by accident.
"""
import os
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path

import psycopg

ASOF = date(2026, 6, 30)
START = date(2025, 7, 1)
HOST = os.getenv("PGHOST", "127.0.0.1")
PORT = os.getenv("PGPORT", "5433")
ADMIN = f"host={HOST} port={PORT} user=postgres password=postgres"
SEEDS = {"mfg_a": 11, "mfg_b": 97}


def rday(r, lo=START, hi=ASOF):
    return lo + timedelta(days=r.randint(0, (hi - lo).days))


def at(d, hour, minute=0):
    return datetime.combine(d, time(hour, minute))


def build(r):
    t = {}
    t["plant"] = [(1, "SG1", "Woodlands Plant", "APAC"), (2, "MY1", "Johor Plant", "APAC"), (3, "DE1", "Dresden Plant", "EMEA")]

    kinds = [("MCH", "Machining", "CNC"), ("PRS", "Press Shop", "PRESS"), ("ASM", "Assembly", "ASSY"), ("PNT", "Paint Line", "PAINT")]
    t["work_center"], t["machine"] = [], []
    counters = {}
    for p in t["plant"]:
        for code, desc, mtype in kinds:
            wc = len(t["work_center"]) + 1
            t["work_center"].append((wc, p[0], f"{p[1]}-{code}", desc, r.choice([16, 20, 24])))
            for _ in range(3):
                counters[mtype] = counters.get(mtype, 0) + 1
                i = len(t["machine"]) + 1
                stat = "M" if i % 11 == 0 else "R" if i % 17 == 0 else "A"
                t["machine"].append((i, wc, f"{mtype}-{counters[mtype]:02d}", mtype, rday(r, date(2015, 1, 1), date(2025, 6, 1)),
                                     round(r.uniform(20, 120), 2), stat, i % 17 == 0))

    t["shift"] = [(1, "D", time(6), time(14)), (2, "E", time(14), time(22)), (3, "N", time(22), time(6))]

    first = ["Aisha", "Ben", "Chen", "Divya", "Erik", "Farid", "Grace", "Hana", "Ivan", "Jia Hui", "Kumar", "Lena"]
    last = ["Tan", "Lim", "Rahman", "Schmidt", "Ng", "Fischer", "Wong", "Ismail", "Lee", "Weber"]
    t["operator"] = []
    for i in range(1, 61):
        term = rday(r, date(2025, 9, 1)) if i % 13 == 0 else None
        t["operator"].append((i, f"B{1000 + i}", f"{first[i % 12]} {last[(i * 7) % 10]}", rday(r, date(2012, 1, 1), date(2026, 5, 1)),
                              (i - 1) % 3 + 1, r.randint(1, 3), r.randint(1, 5), term))

    t["uom"] = [("EA", "Each", "EA", 1), ("BOX", "Box of 100", "EA", 100), ("KG", "Kilogram", "KG", 1),
                ("G", "Gram", "KG", 0.001), ("M", "Metre", "M", 1), ("MM", "Millimetre", "M", 0.001), ("L", "Litre", "L", 1)]

    fg = ["Gear Pump", "Hydraulic Valve", "Drive Unit", "Conveyor Roller", "Pneumatic Cylinder", "Motor Housing Assy"]
    sa = ["Rotor Subassembly", "Housing Subassembly", "Shaft Subassembly", "Seal Kit", "Cover Subassembly", "Gear Set", "Piston Subassembly", "Bracket Weldment"]
    rm = [("Steel Bar 20mm", "M"), ("Aluminium Billet", "KG"), ("Cast Iron Blank", "EA"), ("O-Ring", "EA"), ("Hex Bolt M8", "EA"),
          ("Bearing 6204", "EA"), ("Copper Wire", "M"), ("Epoxy Paint", "L"), ("Steel Sheet 2mm", "KG"), ("Grease", "KG"),
          ("Gasket Sheet", "M"), ("Spring", "EA"), ("Washer", "EA"), ("Bronze Bushing", "EA"), ("Label", "EA"), ("Hydraulic Oil", "L")]
    t["item"] = []
    for n, name in enumerate(fg, 1):
        t["item"].append((len(t["item"]) + 1, f"FG-{n:03d}", name, "FG", "EA", round(r.uniform(150, 600), 4), False))
    for n, name in enumerate(sa, 1):
        t["item"].append((len(t["item"]) + 1, f"SA-{n:03d}", name, "SA", "EA", round(r.uniform(30, 140), 4), n == 8))
    for n, (name, u) in enumerate(rm, 1):
        t["item"].append((len(t["item"]) + 1, f"RM-{n:03d}", name, "RM", u, round(r.uniform(0.2, 25), 4), n == 15))

    fg_ids, sa_ids, rm_items = range(1, 7), range(7, 15), t["item"][14:]
    small = {"KG": "G", "M": "MM", "EA": "EA", "L": "L"}
    t["bom"] = []

    def add_bom(parent, child, base):
        uom = small[base] if r.random() < 0.6 else base
        qty = r.randint(1, 6) if uom in ("EA", "L") else r.randint(50, 900) if uom in ("G", "MM") else round(r.uniform(0.2, 3), 2)
        t["bom"].append((parent, child, qty, uom, r.choice([0, 0, 1, 2, 5]), date(2025, 1, 1), None))

    for p in fg_ids:
        for c in r.sample(list(sa_ids), 3):
            add_bom(p, c, "EA")
        for it in r.sample(rm_items, 3):
            add_bom(p, it[0], it[4])
    for p in sa_ids:
        picks = r.sample(rm_items, 4)
        for it in picks[:3]:
            add_bom(p, it[0], it[4])
        # superseded line: must be excluded when asking for the current BOM
        old = picks[3]
        t["bom"].append((p, old[0], 2, old[4], 0, date(2024, 1, 1), date(2024, 12, 31)))
    for p, c in [(9, 7), (12, 8), (13, 10)]:  # second-level subassemblies
        if not any(b[0] == p and b[1] == c for b in t["bom"]):
            add_bom(p, c, "EA")

    t["routing_op"] = []
    ops = ["Cut and machine", "Form", "Assemble", "Coat"]
    for item_id in range(1, 15):
        wcs = [1 + 4 * r.randint(0, 2) + k for k in range(4)]
        for k in sorted(r.sample(range(4), r.randint(2, 4))):
            t["routing_op"].append((item_id, (k + 1) * 10, wcs[k], ops[k], r.randint(10, 90), round(r.uniform(0.5, 8), 3)))

    custs = [("Apex Industrial", "Singapore"), ("Borneo Marine", "Malaysia"), ("Cobalt Engineering", "Germany"),
             ("Delta Agritech", "Thailand"), ("Everest Mining", "Australia"), ("Falcon Aerospace", "Singapore"),
             ("Granite Construction", "Malaysia"), ("Helios Energy", "Germany"), ("Ionic Systems", "Japan"),
             ("Juniper Foods", "Vietnam"), ("Krait Automation", "India"), ("Lumen Rail", "Germany"),
             ("Meridian Water", "Australia"), ("Nimbus Robotics", "Japan"), ("Orchid Medical", "Singapore")]
    t["customer"] = [(i, n, c, "ABC"[i % 3]) for i, (n, c) in enumerate(custs, 1)]

    t["sales_order"], t["sales_order_line"] = [], []
    for so in range(1, 241):
        od = rday(r)
        req = od + timedelta(days=r.randint(14, 60))
        stat = "X" if r.random() < 0.06 else "H" if r.random() < 0.04 else "S" if req < ASOF - timedelta(days=10) else "O"
        # customers 14 and 15 never order, so "customers with no orders" has an answer
        t["sales_order"].append((so, f"SO-{so:05d}", r.randint(1, 13), od, req, stat))
        for ln in range(1, r.randint(1, 4) + 1):
            prom = req + timedelta(days=r.choice([0, 0, 0, 3, 7]))
            ship = None
            if stat == "S" or (stat == "O" and prom < ASOF and r.random() < 0.4):
                ship = min(ASOF, prom + timedelta(days=r.choice([-5, -2, -1, 0, 0, 1, 4, 12])))
                ship = max(ship, od)
            t["sales_order_line"].append((so, ln, r.choice(list(fg_ids)), r.randint(1, 80), round(r.uniform(200, 900), 2), prom, ship))

    sups = [("Ace Metals", "Singapore"), ("Bright Fasteners", "China"), ("Cardinal Castings", "India"), ("Dynaseal", "Germany"),
            ("Eastern Bearings", "Japan"), ("Ferrum Supply", "Malaysia"), ("Gamma Coatings", "Germany"), ("Harbor Polymers", "Thailand"),
            ("Iris Lubricants", "Singapore"), ("Jade Wire", "China")]
    t["supplier"] = [(i, n, c, "AABBC"[r.randint(0, 4)]) for i, (n, c) in enumerate(sups, 1)]

    t["purchase_order"], t["purchase_order_line"], t["goods_receipt"] = [], [], []
    for po in range(1, 181):
        od = rday(r)
        stat = "X" if r.random() < 0.05 else "C" if od < ASOF - timedelta(days=45) else "O"
        t["purchase_order"].append((po, f"PO-{po:05d}", r.randint(1, 9), r.randint(1, 3), od, stat))  # supplier 10 never used
        for ln in range(1, r.randint(1, 3) + 1):
            it = r.choice(rm_items)
            uom = "BOX" if it[4] == "EA" and r.random() < 0.3 else it[4]
            qty = r.randint(1, 20) if uom == "BOX" else r.randint(50, 2000)
            due = od + timedelta(days=r.randint(7, 40))
            price = round(float(it[5]) * (100 if uom == "BOX" else 1) * r.uniform(0.9, 1.2), 4)
            t["purchase_order_line"].append((po, ln, it[0], qty, uom, price, due))
            if stat == "C" or (stat == "O" and due < ASOF and r.random() < 0.3):
                parts = [qty] if r.random() < 0.8 else [qty // 2 or 1, qty - (qty // 2 or 1)]
                for k, q in enumerate(q for q in parts if q > 0):
                    recv = min(ASOF, due + timedelta(days=r.choice([-4, -1, 0, 0, 2, 6]) + k * 5))
                    rej = r.choice([0, 0, 0, 0, max(1, q // 20)])
                    t["goods_receipt"].append((len(t["goods_receipt"]) + 1, po, ln, recv, q, rej))

    so_cust = [s for s in t["sales_order"] if s[5] in "OS"]
    t["production_order"], t["production_run"] = [], []
    routes = {}
    for row in t["routing_op"]:
        routes.setdefault(row[0], []).append(row)
    machines_by_wc = {}
    for m in t["machine"]:
        if not m[7]:
            machines_by_wc.setdefault(m[1], []).append(m)
    plant_of_wc = {w[0]: w[1] for w in t["work_center"]}
    for wo in range(1, 401):
        item_id = r.randint(1, 14)
        plant = plant_of_wc[routes[item_id][0][2]]
        ps = rday(r, START, ASOF + timedelta(days=20))
        pe = ps + timedelta(days=r.randint(2, 14))
        if ps > ASOF:
            stat = r.choice(["PL", "RL"])
        elif r.random() < 0.05:
            stat = "CN"
        elif pe < ASOF - timedelta(days=5):
            stat = "CP" if r.random() < 0.93 else "IP"
        else:
            stat = r.choice(["RL", "IP", "IP", "CP"])
        astart = aend = None
        if stat in ("IP", "CP"):
            astart = at(min(ASOF, ps + timedelta(days=r.choice([0, 0, 1, 3]))), 6)
        if stat == "CP":
            aend = at(min(ASOF, max(astart.date(), pe + timedelta(days=r.choice([-2, -1, 0, 0, 1, 3, 8])))), 21)
        so = r.choice(so_cust)[0] if item_id <= 6 and r.random() < 0.6 else None
        qty = r.randint(20, 400)
        t["production_order"].append((wo, f"WO-{wo:05d}", item_id, plant, so, qty, stat, ps, pe, astart, aend, r.randint(1, 5)))
        if not astart:
            continue
        for op in routes[item_id]:
            if stat == "IP" and op[1] > routes[item_id][0][1] and r.random() < 0.4:
                break
            d = min(ASOF, astart.date() + timedelta(days=r.randint(0, 3)))
            sh = r.randint(1, 3)
            mach = r.choice(machines_by_wc[op[2]])
            oper = r.choice([o[0] for o in t["operator"] if o[4] == plant and (o[7] is None or o[7] > d)])
            good = int(qty * r.uniform(0.85, 1.0))
            scrap = r.choice([0, 0, r.randint(1, max(2, qty // 15))])
            rework = r.choice([0, 0, 0, r.randint(1, 8)])
            start = at(d, {1: 6, 2: 14, 3: 22}[sh], r.randint(0, 45))
            seconds = float(mach[5]) * (good + scrap) / r.uniform(0.55, 0.95)
            t["production_run"].append((len(t["production_run"]) + 1, wo, op[1], mach[0], oper, sh, d, start,
                                        start + timedelta(seconds=int(seconds)), good, scrap, rework))

    t["downtime_reason"] = [("BRK", "Mechanical breakdown", False), ("ELC", "Electrical fault", False), ("MAT", "Material shortage", False),
                            ("SET", "Setup and changeover", True), ("PM", "Preventive maintenance", True),
                            ("NOP", "No operator", False), ("QLT", "Quality stop", False), ("TRN", "Training", True)]
    t["downtime_event"] = []
    reasons = [x[0] for x in t["downtime_reason"][:7]]  # TRN never occurs
    for i in range(1, 901):
        m = r.choice(t["machine"])
        start = at(rday(r), r.randint(0, 23), r.randint(0, 59))
        ongoing = i > 894
        if ongoing:
            start = at(ASOF, r.randint(0, 20))
        end = None if ongoing else start + timedelta(minutes=r.choice([10, 15, 25, 40, 60, 95, 180, 420]) + r.randint(0, 9))
        t["downtime_event"].append((i, m[0], r.choice(reasons), start, end, r.randint(1, 60)))

    t["maintenance_order"] = []
    for i in range(1, 221):
        sched = rday(r, START, ASOF + timedelta(days=45))
        done = None
        if sched < ASOF and r.random() < 0.85:
            done = min(ASOF, sched + timedelta(days=r.choice([-1, 0, 0, 2, 9])))
        typ = "PM" if r.random() < 0.65 else "CM"
        t["maintenance_order"].append((i, r.randint(1, 33), typ, sched, done, round(r.uniform(80, 4000), 2) if done else None, r.randint(1, 60)))

    t["defect_type"] = [("SCR", "Surface scratch", 1), ("DIM", "Dimension out of tolerance", 3), ("BUR", "Burr", 1),
                        ("POR", "Porosity", 2), ("CRK", "Crack", 3), ("PNT", "Paint blemish", 1), ("LEK", "Leak test failure", 3),
                        ("MIS", "Missing part", 2), ("CON", "Contamination", 2)]
    codes = [d[0] for d in t["defect_type"][:8]]  # CON never occurs
    t["inspection"], t["inspection_defect"] = [], []
    for run in t["production_run"]:
        if r.random() > 0.6:
            continue
        i = len(t["inspection"]) + 1
        res = r.choices(["P", "F", "C"], [80, 12, 8])[0]
        t["inspection"].append((i, run[0], run[8] + timedelta(minutes=r.randint(5, 120)), r.randint(1, 60), r.choice([5, 10, 20, 32]), res))
        if res != "P":
            for c in r.sample(codes, r.randint(1, 3)):
                t["inspection_defect"].append((i, c, r.randint(1, 6)))

    t["inv_lot"], t["inv_txn"] = [], []

    def txn(lot, kind, qty, ts, wo=None):
        t["inv_txn"].append((len(t["inv_txn"]) + 1, lot, kind, qty, ts, wo))

    def add_lot(item_id, plant, mfg, uom, qty, wo, grn):
        lot = len(t["inv_lot"]) + 1
        exp = mfg + timedelta(days=r.choice([90, 180, 365, 730])) if item_id > 14 and r.random() < 0.6 else None
        used = r.choice([0, 0.25, 0.5, 1]) * qty
        t["inv_lot"].append((lot, f"LOT-{lot:06d}", item_id, plant, mfg, exp, round(qty - used, 3), uom, r.random() < 0.07, wo, grn))
        txn(lot, "RCV", qty, at(mfg, 9))
        if used:
            later = at(min(ASOF, mfg + timedelta(days=r.randint(1, 40))), 15)
            kind = "SHP" if item_id <= 6 else "ISS"
            txn(lot, kind, -used, later, r.randint(1, 400) if kind == "ISS" else None)
        if r.random() < 0.05:
            txn(lot, "ADJ", r.choice([-3, -1, 1, 2]), at(min(ASOF, mfg + timedelta(days=20)), 11))

    pol = {(x[0], x[1]): x for x in t["purchase_order_line"]}
    poh = {x[0]: x for x in t["purchase_order"]}
    for g in t["goods_receipt"]:
        line = pol[(g[1], g[2])]
        if g[4] - g[5] > 0:
            add_lot(line[2], poh[g[1]][3], g[3], line[4], g[4] - g[5], None, g[0])
    for w in t["production_order"]:
        if w[6] == "CP":
            add_lot(w[2], w[3], w[10].date(), "EA", w[5], w[0], None)
    return t


def main():
    schema = Path(__file__).with_name("schema.sql").read_text()
    with psycopg.connect(ADMIN + " dbname=postgres", autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_roles WHERE rolname='reader'").fetchone():
            c.execute("CREATE ROLE reader LOGIN PASSWORD 'reader'")
        for db in SEEDS:
            c.execute(f"DROP DATABASE IF EXISTS {db} WITH (FORCE)")
            c.execute(f"CREATE DATABASE {db}")
    for db, seed in SEEDS.items():
        data = build(random.Random(seed))
        with psycopg.connect(f"{ADMIN} dbname={db}") as c:
            c.execute(schema)
            for table, rows in data.items():  # dict order respects foreign keys
                marks = ",".join(["%s"] * len(rows[0]))
                c.cursor().executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
            c.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO reader")
        print(db, {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
