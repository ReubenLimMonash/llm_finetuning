"""The single definition of the prompt. Training, evaluation and serving all use this."""

REFUSE = "CANNOT_ANSWER"
TODAY = "2026-06-30"
VARIANTS = ("plain", "best", "deploy")

SCHEMA = """plant(plant_id, plant_cd, plant_nm, region)
work_center(wc_id, plant_id, wc_cd, wc_desc, cap_hrs_day)
machine(mach_id, wc_id, mach_tag, mach_type, install_dt, ideal_cycle_s, stat_cd, del_flg bool)
shift(shift_id, shift_cd, start_tm, end_tm)
operator(op_id, badge_no, full_nm, hire_dt, plant_id, default_shift_id, skill_lvl, term_dt)
uom(uom_cd, uom_desc, base_uom, to_base_factor)
item(item_id, item_no, item_desc, item_type, base_uom, std_cost, del_flg bool)
bom(parent_item_id, comp_item_id, qty_per, uom_cd, scrap_pct, eff_from, eff_to)
routing_op(item_id, op_seq, wc_id, op_desc, setup_min, run_min_per_unit)
customer(cust_id, cust_nm, country, tier)
sales_order(so_id, so_no, cust_id, order_dt, req_dt, stat_cd)
sales_order_line(so_id, line_no, item_id, qty, unit_price, promised_dt, ship_dt)
supplier(sup_id, sup_nm, country, rating)
purchase_order(po_id, po_no, sup_id, plant_id, order_dt, stat_cd)
purchase_order_line(po_id, line_no, item_id, qty_ord, uom_cd, unit_price, due_dt)
goods_receipt(grn_id, po_id, line_no, recv_dt, qty_recv, qty_rej)
production_order(wo_id, wo_no, item_id, plant_id, so_id, qty_plan, stat_cd, plan_start_dt, plan_end_dt, act_start_ts, act_end_ts, priority)
production_run(run_id, wo_id, op_seq, mach_id, op_id, shift_id, prod_dt, start_ts, end_ts, qty_good, qty_scrap, qty_rework)
downtime_reason(rsn_cd, rsn_desc, planned_flg bool)
downtime_event(dt_id, mach_id, rsn_cd, start_ts, end_ts, rpt_by)
maintenance_order(mo_id, mach_id, mo_type, sched_dt, done_dt, cost, tech_op_id)
defect_type(defect_cd, defect_desc, severity)
inspection(insp_id, run_id, insp_ts, inspector_id, sample_qty, result_cd)
inspection_defect(insp_id, defect_cd, qty)
inv_lot(lot_id, lot_no, item_id, plant_id, mfg_dt, exp_dt, qty_on_hand, uom_cd, qa_hold_flg bool, src_wo_id, src_grn_id)
inv_txn(txn_id, lot_id, txn_type, qty, txn_ts, wo_id)"""

NOTES = """Codes:
machine.mach_type: CNC, PRESS, ASSY, PAINT
machine.stat_cd: A active, M under maintenance, R retired
shift.shift_cd: D day, E evening, N night
item.item_type: FG finished good, SA subassembly, RM raw material
customer.tier and supplier.rating: A best, C worst
sales_order.stat_cd: O open, S shipped, H on hold, X cancelled
purchase_order.stat_cd: O open, C closed, X cancelled
production_order.stat_cd: PL planned, RL released, IP in progress, CP completed, CN cancelled
maintenance_order.mo_type: PM preventive, CM corrective
inspection.result_cd: P pass, F fail, C conditional
inv_txn.txn_type: RCV receipt, ISS issue to production, ADJ adjustment, SHP shipment (issues and shipments are negative)
plant.plant_cd: SG1 Singapore, MY1 Johor, DE1 Dresden
defect_type.defect_cd: SCR scratch, DIM dimension, BUR burr, POR porosity, CRK crack, PNT paint, LEK leak, MIS missing part, CON contamination
downtime_reason.rsn_cd: BRK breakdown, ELC electrical, MAT material shortage, SET setup, PM preventive maintenance, NOP no operator, QLT quality stop, TRN training
Keys: operator ids appear as op_id, tech_op_id, inspector_id and rpt_by. goods_receipt joins purchase_order_line on (po_id, line_no). machine reaches plant through work_center."""

GLOSSARY = f"""Business rules:
- Today is {TODAY}. This month is June 2026 and last month is May 2026. "Last N days" means dates > DATE '{TODAY}' - N.
- Rates and yields are fractions between 0 and 1, not rounded.
- Scrap rate = SUM(qty_scrap) / SUM(qty_good + qty_scrap).
- First pass yield = SUM(qty_good) / SUM(qty_good + qty_scrap + qty_rework).
- OEE = SUM(ideal_cycle_s * qty_good) / SUM(run duration in seconds).
- The production date of a run is prod_dt (night shifts cross midnight).
- Downtime duration counts finished events only. end_ts IS NULL means still down. Unplanned means planned_flg = false.
- Leave out del_flg = true only when listing or counting items or machines from their own master list. BOM, routing, stock, order, run, downtime and maintenance records keep them.
- Current operators have term_dt IS NULL.
- Revenue = qty * unit_price, leaving out cancelled sales orders.
- A shipped line is on time when ship_dt <= promised_dt. An overdue line has ship_dt IS NULL, promised_dt before today, and its order is not cancelled.
- Quantities in uom_cd convert to the base unit with qty * uom.to_base_factor.
- Supplier reject rate = SUM(qty_rej) / SUM(qty_recv).
- The current BOM has eff_to IS NULL.
- Available stock leaves out lots on QA hold and lots with exp_dt before today."""

EXAMPLES = """Examples:
Q: How many machines are there of each type?
SELECT mach_type, COUNT(*) FROM machine WHERE NOT del_flg GROUP BY mach_type;
Q: What is the total planned quantity of released production orders at plant MY1?
SELECT SUM(w.qty_plan) FROM production_order w JOIN plant p ON p.plant_id = w.plant_id WHERE p.plant_cd = 'MY1' AND w.stat_cd = 'RL';
Q: What is the profit margin of customer Apex Industrial's last order in US dollars after tax?
CANNOT_ANSWER"""

TASK = (f"You write PostgreSQL queries for a manufacturing database. Reply with one SELECT statement only, "
        f"with no explanation. If the database does not hold the information needed, reply {REFUSE}.")


def system_prompt(variant="deploy"):
    if variant == "plain":
        return f"{TASK}\nToday is {TODAY}.\n\nTables:\n{SCHEMA}"
    parts = [TASK, "Tables:\n" + SCHEMA, NOTES, GLOSSARY]
    if variant == "best":
        parts.append(EXAMPLES)
    return "\n\n".join(parts)


def messages(question, variant="deploy"):
    return [{"role": "system", "content": system_prompt(variant)}, {"role": "user", "content": question}]
