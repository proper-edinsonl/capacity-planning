"""
Hours Distribution Model — proposed work distribution with today's model
========================================================================
No hybrid, no invoice goals: pure hours. Takes the Capacity Projection export
and the Actual HC file, rebuilds who does what, proposes a redistribution that
respects each task's ideal role and each person's capacity, organizes the Sr
reporting lines with the span of control you choose, and ends with the verdict:
do we need people (company-wide and per POD), and who could be released.

  GUI :  python hours_distribution.py
  CLI :  python hours_distribution.py --cli --export <xlsx> --hc <xlsx>
                                      [--month 1] [--span-min 7 --span-max 9 --span-stretch 15]
                                      [--sr-shed] [--out <folder>] [--xlsx]
"""

import argparse
import base64
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import traceback
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.getLogger("streamlit").setLevel(logging.ERROR)

from hybrid_transition import (  # noqa: E402  (shared, battle-tested logic)
    ABOVE_SR_ROLES, FTE_HOURS_PER_DAY, PROD_ROLES, Params,
    active_fraction, canon_pod, capacity_hours, consolidate_surplus,
    fte_div_of, month_period, ops_by_pod, ops_rhythm_hours, parse_months,
    rebalance_hour_tasks, required_hc, sr_detail, sr_reorg,
)

ROLE_ORDER = PROD_ROLES + ["Sr. Accountant"] + sorted(ABOVE_SR_ROLES)
SETTINGS_FILE = Path(__file__).with_name(".hours_distribution_gui.json")
DEFAULTS = {
    "export": "", "hc": "", "out": "",
    "working_days": 21, "month_idx": 1,
    "sr_span_min": 7, "sr_span_max": 9, "sr_span_stretch": 15,
    "sr_shed": False, "save_xlsx": False,
}


def _norm(s: str) -> str:
    """Accent/case-insensitive key for name matching."""
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).strip().lower()


# --------------------------------------------------------------------------- #
# Core — built from the export + HC only                                      #
# --------------------------------------------------------------------------- #
def build_core_hours(export_path: str, hc_path: str) -> dict:
    ba = pd.read_excel(export_path, sheet_name="Baseline_Audit")
    crd = pd.read_excel(export_path, sheet_name="Client_Role_Detail")
    el = pd.read_excel(export_path, sheet_name="Employee_Level")
    hc = pd.read_excel(hc_path, sheet_name="Weekly Report")

    months = parse_months(crd)
    wd_export = (float(ba["Working Days (M1)"].mode().iloc[0])
                 if "Working Days (M1)" in ba else 22.0)

    # ---- HC ---------------------------------------------------------------- #
    hc_act = hc[(hc["Worker Status"] == "Active")
                & hc["Department unit"].astype(str).str.strip().str.lower().str.startswith("pod")]
    hc_people = pd.DataFrame({
        "email": hc_act["Work Email"].astype(str).str.strip().str.lower(),
        "name": hc_act["Full name"].astype(str).str.strip(),
        "role": hc_act["Job title"].astype(str).str.strip(),
        "pod": hc_act["Department unit"].map(canon_pod),
        "manager": hc_act["Manager email"].astype(str).str.strip().str.lower(),
    }).drop_duplicates("email").reset_index(drop=True)
    name2mail = {_norm(n): e for n, e in zip(hc_people["name"], hc_people["email"])}
    hc_by_role = hc_people["role"].value_counts().to_dict()
    hc_pod_role = hc_people.groupby(["pod", "role"]).size().to_dict()
    manager_by_email = dict(zip(hc_people["email"], hc_people["manager"]))

    def to_email(v):
        s = str(v).strip()
        if "@" in s:
            return s.lower()
        return name2mail.get(_norm(s), s)          # keep the name if unknown

    # ---- client master + monthly ramp/churn factor ------------------------- #
    cm = (ba.groupby("Client").agg(pod=("POD", "first"), sr=("Sr. Accountant", "first"),
                                   pms=("PMS", "first"), mrr=("MRR ($)", "first"),
                                   go_live=("Go Live", "first"),
                                   final_service=("Final Service Date", "first"))
          .reset_index().rename(columns={"Client": "client"}))
    cm["pod"] = cm["pod"].map(canon_pod)
    cm["sr"] = cm["sr"].map(lambda v: to_email(v) if pd.notna(v) else v)
    factors = pd.DataFrame({r["client"]: {i: active_fraction(r["go_live"], r["final_service"], lbl)
                                          for i, lbl in months}
                            for _, r in cm.iterrows()}).T
    factors.index.name = "client"

    # ---- capacity uplift per role/activity (utilization x absenteeism) ----- #
    def _ratio(df, num, den, by):
        g = df.groupby(by).agg(n=(num, "sum"), d=(den, "sum"))
        return (g["n"] / g["d"].replace(0, np.nan)).dropna().to_dict()

    up_proc = _ratio(ba, "Total Hrs Proc w/ Shrinkage", "Prod Hrs Proc (M1)", "Processor Role")
    up_rev = _ratio(ba[ba["Prod Hrs Rev (M1)"] > 0], "Total Hrs Rev w/ Shrinkage",
                    "Prod Hrs Rev (M1)", "Reviewer Role")
    med_up = float(np.median(list(up_proc.values()))) if up_proc else 1.33

    def uplift_for(role, activity):
        return (up_proc if activity == "Processing" else up_rev).get(role, med_up)

    # ---- task detail straight from the export ------------------------------ #
    base = pd.DataFrame({
        "pod": ba["POD"].map(canon_pod), "client": ba["Client"].astype(str).str.strip(),
        "type": ba["Process"], "subtype": ba["Sub-process"], "pms": ba["PMS"],
    })
    proc = base.assign(email=ba["Processor"].map(to_email), role=ba["Processor Role"],
                       tickets=ba["Closed Tix (Proc)"], aht_min=ba["AHT Proc (min)"],
                       activity="Processing")
    proc["hours"] = proc["tickets"].fillna(0) * proc["aht_min"].fillna(0) / 60.0
    rev = base.assign(email=ba["Reviewer"].map(to_email), role=ba["Reviewer Role"],
                      tickets=ba["Closed Tix (Rev)"], aht_min=ba["AHT Rev (min)"],
                      activity="Review")
    rev["hours"] = rev["tickets"].fillna(0) * rev["aht_min"].fillna(0) / 60.0
    et = pd.concat([proc, rev], ignore_index=True)
    et = et[(et["hours"].fillna(0) > 0) | (et["tickets"].fillna(0) > 0)].copy()
    et["uplift"] = [uplift_for(r, a) for r, a in zip(et["role"], et["activity"])]
    et["hours_shr"] = et["hours"].fillna(0) * et["uplift"]
    et["is_invoice_proc"] = False           # hours-only model: no invoice goals

    # people the export knows but the HC does not (left the company, etc.)
    known = set(hc_people["email"])
    et["email"] = np.where(et["email"].isin(known) | et["email"].astype(str).str.contains("@"),
                           et["email"], "UNASSIGNED " + et["pod"].astype(str))
    unknown_people = sorted(set(et.loc[~et["email"].isin(known), "email"])
                            - {f"UNASSIGNED {p}" for p in et["pod"].unique()})

    # ---- ideal role per task: the role that does most of it at Proper ------ #
    def _cap_sr(r):
        return "Sr. Accountant" if r in ABOVE_SR_ROLES else r

    rep = et.assign(role_c=et["role"].map(_cap_sr), h=et["hours"].fillna(0))

    def _top(keys):
        g = rep.groupby(keys + ["role_c"])["h"].sum().reset_index()
        g = g.sort_values("h").drop_duplicates(keys, keep="last")
        if len(keys) == 1:
            return dict(zip(g[keys[0]], g["role_c"]))
        return {tuple(r): v for r, v in zip(g[keys].itertuples(index=False, name=None), g["role_c"])}

    m3, m2, m1 = _top(["type", "subtype", "activity"]), _top(["type", "subtype"]), _top(["type"])
    glob = rep.groupby("role_c")["h"].sum().idxmax()
    et["ideal_role"] = [m3.get((t, s, a), m2.get((t, s), m1.get(t, glob)))
                        for t, s, a in zip(et["type"], et["subtype"], et["activity"])]
    ideal_map = (et.groupby(["type", "subtype", "activity", "ideal_role"])
                 .agg(rows=("hours", "size"), hours=("hours", "sum"))
                 .reset_index().sort_values("hours", ascending=False))

    # ---- employees (capacity per month) ------------------------------------ #
    el = el.copy()
    el["role_clean"] = el["Role"].str.replace(" - Alert Relocate", "", regex=False)
    emp = el[["Email", "role_clean", "POD"]].rename(
        columns={"Email": "email", "role_clean": "role", "POD": "pod"})
    emp["pod"] = emp["pod"].map(canon_pod)
    emp["email"] = emp["email"].astype(str).str.strip().str.lower()
    for i, lbl in months:
        emp[f"busy_M{i}"] = el[f"{lbl} Busy Hrs"]
        emp[f"cap_M{i}"] = el[f"{lbl} Busy Hrs"].fillna(0) + el[f"{lbl} Hrs Left"].fillna(0)
    role_cap_m1 = emp.groupby("role")["cap_M1"].median().to_dict()

    # ---- Sr bench ---------------------------------------------------------- #
    sr_roster = hc_people[hc_people["role"] == "Sr. Accountant"][["pod", "email"]].copy()
    sr_emails = set(sr_roster["email"])
    sr_direct_reports = hc_people.loc[hc_people["manager"].isin(sr_emails),
                                      "manager"].value_counts().to_dict()
    sr_mrr = cm.assign(srl=cm["sr"].astype(str).str.strip().str.lower()).groupby(
        "srl")["mrr"].sum().to_dict()

    crd_d = crd[crd["Required Role"] != ">>> CLIENT TOTAL"]
    return {
        "months": months, "client_master": cm, "factors": factors, "emp_task": et,
        "employees": emp, "role_cap_m1": role_cap_m1, "wd_export": wd_export,
        "hc_by_role": hc_by_role, "hc_pod_role": hc_pod_role, "hc_people": hc_people,
        "manager_by_email": manager_by_email, "sr_roster": sr_roster,
        "sr_direct_reports": sr_direct_reports, "sr_mrr": sr_mrr,
        "crd_totals": {i: crd_d[f"{lbl} - Final Hours"].sum() for i, lbl in months},
        "ideal_map": ideal_map, "unknown_people": unknown_people,
    }


# --------------------------------------------------------------------------- #
# Task detail: today vs proposed                                              #
# --------------------------------------------------------------------------- #
def task_detail(core: dict, p: Params, month_idx: int, sr_shed: bool = False):
    months = core["months"]
    et = core["emp_task"].merge(core["factors"], left_on="client", right_index=True, how="left")

    def month_cols(df):
        out = df.copy()
        for i, lbl in months:
            f = out[i].fillna(1.0)
            out[f"Vol {lbl}"] = (out["tickets"].fillna(0) * f).round(1)
            out[f"Hrs {lbl}"] = (out["hours"].fillna(0) * f).round(1)
        out["uplift"] = out["uplift"].fillna(1.0).round(3)
        keep = ["pod", "email", "role", "ideal_role", "client", "type", "subtype", "pms",
                "activity", "aht_min", "uplift"] + [c for c in out.columns
                                                    if str(c).startswith(("Vol ", "Hrs "))]
        return out[keep]

    base = month_cols(et)
    # today: only work with no owner is placed (nothing else moves)
    current, cur_moves, _ = rebalance_hour_tasks(base, core, p, month_idx, only_unassigned=True)
    current = current.sort_values(["pod", "email", "client", "type", "subtype"])
    # proposal: fix overloads, place unowned work, optional Sr+ shed, consolidate
    proposed, moves, nj_roster = rebalance_hour_tasks(base, core, p, month_idx, sr_shed=sr_shed)
    proposed, freed, free_moves = consolidate_surplus(proposed, core, p, month_idx)
    if len(free_moves):
        moves = pd.concat([moves, free_moves], ignore_index=True)
    proposed = proposed.sort_values(["pod", "email", "client", "type", "subtype"])
    return current, proposed, moves, nj_roster, freed, cur_moves


def staffing_plan(core: dict, p: Params, month_idx: int, nj_roster, freed, sr_extra):
    """Hire vs release by role (company) and by pod."""
    hire, release, hire_pods, rel_pods = {}, {}, {}, {}
    if nj_roster is not None and len(nj_roster):
        for _, r in nj_roster.iterrows():
            hire[r["role"]] = hire.get(r["role"], 0) + int(r["nj_count"])
            hire_pods.setdefault(r["role"], []).append(f'{r["pod"]}×{int(r["nj_count"])}')
    if sr_extra is not None and len(sr_extra):
        for pod_k, n in sr_extra.groupby("pod").size().items():
            hire["Sr. Accountant"] = hire.get("Sr. Accountant", 0) + int(n)
            hire_pods.setdefault("Sr. Accountant", []).append(f"{pod_k}×{int(n)}")
    if freed is not None and len(freed):
        for role_k, g in freed.groupby("role"):
            release[role_k] = int(len(g))
            rel_pods[role_k] = [f"{pk}×{n}" for pk, n in g.groupby("pod").size().items()]
    rows = [[r, hire.get(r, 0), ", ".join(hire_pods.get(r, [])) or "—",
             release.get(r, 0), ", ".join(rel_pods.get(r, [])) or "—",
             hire.get(r, 0) - release.get(r, 0)]
            for r in ROLE_ORDER if hire.get(r, 0) or release.get(r, 0)]
    return {"rows": rows, "hire_total": int(sum(hire.values())),
            "release_total": int(sum(release.values())),
            "net": int(sum(hire.values()) - sum(release.values()))}


# --------------------------------------------------------------------------- #
# Excel                                                                       #
# --------------------------------------------------------------------------- #
def build_excel(p, month_idx, core, current, proposed, moves, nj_roster, freed,
                sr_det, sr_sug, sr_after, sr_cli, pod_role, client_req, plan) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        pd.DataFrame([vars(p) | {"focus_month": dict(core["months"])[month_idx]}]).to_excel(
            xl, sheet_name="Params", index=False)
        pd.DataFrame(plan["rows"], columns=["Role", "Hire", "Hire where", "Release",
                                            "Release where", "Net"]).to_excel(
            xl, sheet_name="Staffing_Plan", index=False)
        pod_role.to_excel(xl, sheet_name="HC_by_POD_Role", index=False)
        client_req.to_excel(xl, sheet_name="Req_HC_by_Client")
        current.to_excel(xl, sheet_name="Task_Detail_Today", index=False)
        proposed.to_excel(xl, sheet_name="Task_Detail_Proposed", index=False)
        if len(moves):
            moves.to_excel(xl, sheet_name="Reassignment_Log", index=False)
        if len(nj_roster):
            nj_roster.to_excel(xl, sheet_name="NJ_Roster", index=False)
        if len(freed):
            freed.to_excel(xl, sheet_name="People_Freed", index=False)
        sr_det.to_excel(xl, sheet_name="Sr_Accountants", index=False)
        sr_sug.to_excel(xl, sheet_name="Sr_Reorg_Employees", index=False)
        sr_after.to_excel(xl, sheet_name="Sr_Reorg_Result", index=False)
        if len(sr_cli):
            sr_cli.to_excel(xl, sheet_name="Sr_Client_Transfers", index=False)
        core["ideal_map"].to_excel(xl, sheet_name="Ideal_Role_Derivation", index=False)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #
def build_report(core, p, month_idx, sr_shed, current, proposed, moves, nj_roster,
                 freed, sr_det, sr_sug, sr_after, sr_extra, sr_cli, plan, xls) -> str:
    months = core["months"]
    labels = [lbl for _, lbl in months]
    sel = dict(months)[month_idx]
    hrs_cols = [f"Hrs {l}" for l in labels]
    fd = fte_div_of(p)
    opb = ops_by_pod(core, p)
    sel_c = f"Hrs {sel}"

    req_now = required_hc(current, hrs_cols, p, by=["pod", "role"], ops_by_pod_map=opb)
    req_new = required_hc(proposed, hrs_cols, p, by=["pod", "role"], ops_by_pod_map=opb)
    hc_prod = sum(core["hc_by_role"].get(r, 0) for r in PROD_ROLES)
    hc_sr = core["hc_by_role"].get("Sr. Accountant", 0)
    hc_above = sum(core["hc_by_role"].get(r, 0) for r in ABOVE_SR_ROLES)

    def split(df):
        prod = float(df.loc[df["role"].isin(PROD_ROLES), sel_c].sum())
        sr = float(df.loc[df["role"] == "Sr. Accountant", sel_c].sum())
        return round(prod, 1), round(sr, 1)
    prod_now, sr_now = split(req_now)
    prod_new, sr_new = split(req_new)

    role_rows = []
    for r in ROLE_ORDER:
        hc_r = int(core["hc_by_role"].get(r, 0))
        a = float(req_now.loc[req_now["role"] == r, sel_c].sum())
        b = float(req_new.loc[req_new["role"] == r, sel_c].sum())
        if not (hc_r or a or b):
            continue
        role_rows.append([r, hc_r, round(a, 1), round(b, 1), round(hc_r - b, 1)])
    prod_i = [i for i, r in enumerate(role_rows) if r[0] in PROD_ROLES]
    if prod_i:
        sub = [">>> SUBTOTAL AC1–GA II"] + [round(sum(role_rows[i][k] for i in prod_i), 1)
                                            for k in range(1, 5)]
        role_rows.insert(max(prod_i) + 1, sub)
    role_rows.append([">>> TOTAL (incl. Sr+)"] + [round(sum(r[k] for r in role_rows
                                                            if not str(r[0]).startswith(">>>")), 1)
                                                  for k in range(1, 5)])

    pods = {}
    caph = capacity_hours(proposed, hrs_cols)
    for pod, g in proposed.groupby("pod"):
        rr = caph.loc[g.index].groupby(g["role"]).sum()
        rows = []
        for role in [r for r in ROLE_ORDER if r in rr.index]:
            add = opb.get(pod, 0.0) if role == "Sr. Accountant" else 0.0
            rows.append([role, int(core["hc_pod_role"].get((pod, role), 0))]
                        + [round((float(rr.loc[role, c]) + add) / fd, 2) for c in hrs_cols])
        cl = (caph.loc[g.index].groupby(g["client"]).sum() / fd).sort_values(sel_c, ascending=False)
        fr = [[r["employee"], r["role"], round(float(r["hours_released"]), 1), r["receivers"]]
              for _, r in freed[freed["pod"] == pod].iterrows()] if len(freed) else []
        srp = sr_det[sr_det["pod"] == pod]
        p_hire = {}
        if len(nj_roster):
            for _, r in nj_roster[nj_roster["pod"] == pod].iterrows():
                p_hire[r["role"]] = p_hire.get(r["role"], 0) + int(r["nj_count"])
        if len(sr_extra):
            n = int((sr_extra["pod"] == pod).sum())
            if n:
                p_hire["Sr. Accountant"] = p_hire.get("Sr. Accountant", 0) + n
        p_rel = ({k: int(v) for k, v in freed[freed["pod"] == pod].groupby("role").size().items()}
                 if len(freed) else {})
        pods[pod] = {
            "roles": rows,
            "plan": [[r, p_hire.get(r, 0), p_rel.get(r, 0), p_hire.get(r, 0) - p_rel.get(r, 0)]
                     for r in ROLE_ORDER if p_hire.get(r, 0) or p_rel.get(r, 0)],
            "clients": [[ix] + [round(float(cl.loc[ix, c]), 2) for c in hrs_cols] for ix in cl.index],
            "freed": fr, "moves": int((moves["pod"] == pod).sum()) if len(moves) else 0,
            "srs": [[r["sr"], int(r["direct_reports"]), r["span_status"],
                     round(float(r["ops_rhythm_hrs"]), 1), round(float(r["kept_task_hrs"]), 1),
                     round(float(r["room_hrs"]), 1), r["status"], int(r["clients_assigned"])]
                    for _, r in srp.iterrows()],
        }

    # task rows (compressed)
    lut = {}
    def sid(v):
        v = str(v)
        if v not in lut:
            lut[v] = len(lut)
        return lut[v]
    def pack(df):
        mgr = df["email"].astype(str).str.strip().str.lower().map(core["manager_by_email"]).fillna("")
        return [[sid(a), sid(b), sid(c), sid(d), sid(e), sid(f), sid(g), sid(h)]
                + [round(float(x), 1) for x in row]
                for a, b, c, d, e, f, g, h, *row in zip(
                    df["pod"], df["email"], mgr, df["role"], df["ideal_role"], df["client"],
                    df["type"], df["subtype"], *[df[c].fillna(0) for c in hrs_cols])]
    tasks_now, tasks_new = pack(current), pack(proposed)
    strings = [""] * len(lut)
    for s, i in lut.items():
        strings[i] = s

    payload = {
        "meta": {"month": sel, "months": labels, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "wd": p.working_days, "fte_hrs": round(fd, 1), "sr_shed": bool(sr_shed),
                 "span": [p.sr_span_min, p.sr_span_max, p.sr_span_stretch]},
        "hc": {"prod": hc_prod, "sr": hc_sr, "above": hc_above,
               "rows": [[r, int(n)] for r, n in
                        sorted(core["hc_by_role"].items(), key=lambda x: ROLE_ORDER.index(x[0])
                               if x[0] in ROLE_ORDER else 99)]},
        "req": {"now": [prod_now, sr_now], "new": [prod_new, sr_new]},
        "role_rows": role_rows, "plan": plan, "pods": pods,
        "sr": {"n": int(len(sr_det)),
               "avail": int((sr_det["status"] == "🟢 Available").sum()),
               "free_hrs": round(float(sr_det.loc[sr_det["room_hrs"] > 0, "room_hrs"].sum()), 0),
               "extra": int(len(sr_extra)),
               "moves": [[r["pod"], r["employee"], r["role"], r["current_manager"],
                          r["suggested_sr"], r["action"]] for _, r in sr_sug.iterrows()
                         if not str(r["action"]).startswith("✅")]},
        "freed": [[r["pod"], r["employee"], r["role"], round(float(r["hours_released"]), 1),
                   int(r["tasks_moved"]), r["receivers"]] for _, r in freed.iterrows()] if len(freed) else [],
        "moves_n": int(len(moves)), "moves_hrs": round(float(moves["hours_month"].sum()), 0) if len(moves) else 0,
        "unknown": core["unknown_people"][:20],
        "strings": strings, "tasks_now": tasks_now, "tasks_new": tasks_new,
    }
    return (_TPL.replace("__DATA__", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"))
            .replace("__EXCEL__", base64.b64encode(xls).decode()))


_TPL = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Hours Distribution — Proposal</title><style>
:root{--bg:#0f1116;--card:#181b23;--tx:#e8eaf0;--mut:#9aa1b0;--acc:#4da3ff;--good:#3ddc84;--bad:#ff6b6b;--bd:#2a2f3a}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--tx)}
header{padding:18px 28px;border-bottom:1px solid var(--bd);display:flex;flex-wrap:wrap;gap:12px;align-items:center}
h1{font-size:20px;margin:0}h2{font-size:17px;margin:26px 0 6px}h3{font-size:15px;margin:18px 0 4px}
.badge{background:#22304a;color:var(--acc);border:1px solid #33507a;border-radius:14px;padding:3px 12px;font-size:12px}
nav{display:flex;gap:4px;padding:12px 28px 0;border-bottom:1px solid var(--bd)}
nav button{background:none;border:none;color:var(--mut);padding:10px 16px;font-size:14px;cursor:pointer;border-bottom:2px solid transparent}
nav button.on{color:var(--tx);border-color:var(--acc)}
main{padding:20px 28px 60px}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 18px;min-width:170px}
.card .v{font-size:26px;font-weight:700}.card .l{font-size:12px;color:var(--mut);margin-top:2px}.card .d{font-size:12px;margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 18px}
th,td{border:1px solid var(--bd);padding:6px 10px;text-align:right;white-space:nowrap}
th{background:#1c2029;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
.neg{color:var(--bad);font-weight:600}.pos{color:var(--good)}
.wrap{overflow-x:auto;max-height:560px;overflow-y:auto;border:1px solid var(--bd);border-radius:8px}
p,li{font-size:14px;line-height:1.55;color:#c9cedb;max-width:1000px}
select{background:var(--card);color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:7px 10px;font-size:13px}
label{font-size:12px;color:var(--mut)}.fbar{display:flex;flex-wrap:wrap;gap:16px;margin:10px 0}
.f{display:flex;flex-direction:column;min-width:170px}.f label{margin-bottom:3px}
.btn{background:#1d3a5f;color:#cfe6ff;border:1px solid #33507a;border-radius:8px;padding:10px 18px;font-size:14px;text-decoration:none}
.note{font-size:12px;color:var(--mut)}dt{font-weight:700;margin-top:12px}dd{margin:2px 0 0 0;font-size:13.5px;color:#c9cedb}
</style></head><body>
<header><h1>Hours Distribution — proposed work distribution</h1>
<span class="badge" id="b1"></span><span class="badge" id="b2"></span><span class="badge" id="b3"></span>
<a class="btn" id="dl" download="Hours_Distribution.xlsx" style="margin-left:auto">&#11015; Download Excel</a></header>
<nav><button data-t="ov" class="on">Verdict &amp; Overview</button><button data-t="pod">POD Insights</button>
<button data-t="sr">Sr. Accountants</button><button data-t="td">Task Detail</button><button data-t="dic">How to read it</button></nav>
<main><section id="t-ov"></section><section id="t-pod" style="display:none"></section>
<section id="t-sr" style="display:none"></section><section id="t-td" style="display:none"></section>
<section id="t-dic" style="display:none"></section></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),M=D.meta.months,S=D.strings;
const fmt=(x,d=1)=>Number(x).toLocaleString('en-US',{maximumFractionDigits:d});
document.getElementById('b1').textContent='Focus month: '+D.meta.month;
document.getElementById('b2').textContent='Span '+D.meta.span[0]+'–'+D.meta.span[1]+' (stretch '+D.meta.span[2]+')';
document.getElementById('b3').textContent=(D.meta.sr_shed?'Sr+ hand-down ON':'Sr+ keep their work')+' · generated '+D.meta.generated;
document.getElementById('dl').href='data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,__EXCEL__';
function tbl(h,rows,cls){let o='<div class="wrap"><table><thead><tr>'+h.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>';
 for(const r of rows)o+='<tr>'+r.map((c,i)=>'<td class="'+((cls&&cls(c,i,r))||'')+'">'+c+'</td>').join('')+'</tr>';
 return o+'</tbody></table></div>'}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));
 b.classList.add('on');['ov','pod','sr','td','dic'].forEach(t=>document.getElementById('t-'+t).style.display=(t===b.dataset.t)?'':'none')});
/* ---------- verdict ---------- */
const P=D.plan,H=D.hc,R=D.req,netOps=(H.prod+H.sr)-(R.new[0]+R.new[1]);
let v='<h2>Verdict</h2><p>With today\'s model (hours only) and the work redistributed by ideal role inside each POD: '
+'<b class="'+(netOps>=0?'pos':'neg')+'">'+(netOps>=0?'we have '+fmt(netOps)+' HC more than needed':'we are short '+fmt(-netOps)+' HC')+'</b> '
+'across AC1–Sr — payroll <b>'+fmt(H.prod+H.sr+H.above,0)+' ('+fmt(H.prod+H.sr,0)+' up to Sr + '+H.above+' Sr+)</b>, '
+'so <b>'+fmt(H.prod+H.sr,0)+'</b> operating people vs <b>'+fmt(R.new[0]+R.new[1])+'</b> required in '+D.meta.month+'. '
+'Even so the plan needs <b class="neg">'+P.hire_total+' hire(s)</b> where a POD/role runs out of eligible capacity, and frees '
+'<b class="pos">'+P.release_total+' person(s)</b> whose work fits in colleagues with room — net <b>'+(P.net>=0?'+':'')+P.net+' people</b>.</p>';
v+='<div class="cards">'
+'<div class="card"><div class="v">'+fmt(H.prod+H.sr+H.above,0)+' <span style="font-size:15px;color:var(--mut)">('
+fmt(H.prod+H.sr,0)+' up to Sr + '+H.above+' Sr+)</span></div><div class="l">People on payroll (delivery)</div><div class="d">'
+H.rows.map(r=>r[0].replace('General Accountant II','GA II').replace('General Accountant','GA').replace('Accountant II','AC2').replace('Accountant I','AC1').replace('Sr. Accountant','Sr')+' '+r[1]).join(' · ')+'</div>'
+'<div class="d"><b>AC1–GA II '+H.prod+'</b> · Sr '+H.sr+' · above-Sr '+H.above+'</div></div>'
+'<div class="card"><div class="v">'+fmt(R.now[0]+R.now[1])+'</div><div class="l">Required today (as assigned)</div><div class="d">AC1–GA II '+fmt(R.now[0])+' · Sr '+fmt(R.now[1])+'</div></div>'
+'<div class="card"><div class="v">'+fmt(R.new[0]+R.new[1])+'</div><div class="l">Required with the proposal</div><div class="d">AC1–GA II '+fmt(R.new[0])+' · Sr '+fmt(R.new[1])+'</div></div>'
+'<div class="card"><div class="v '+(netOps>=0?'pos':'neg')+'">'+(netOps>=0?'+':'')+fmt(netOps)+'</div><div class="l">Net balance AC1 → Sr</div><div class="d">excludes '+H.above+' above-Sr (supervision)</div></div>'
+'<div class="card"><div class="v neg">'+P.hire_total+'</div><div class="l">To hire</div><div class="d">'+(P.rows.filter(r=>r[1]>0).map(r=>r[0]+' '+r[1]).join(' · ')||'none')+'</div></div>'
+'<div class="card"><div class="v pos">'+P.release_total+'</div><div class="l">Freed / to redeploy</div><div class="d">'+(P.rows.filter(r=>r[3]>0).map(r=>r[0]+' '+r[3]).join(' · ')||'none')+'</div></div>'
+'<div class="card"><div class="v">'+fmt(D.moves_n,0)+'</div><div class="l">Tasks reassigned</div><div class="d">'+fmt(D.moves_hrs,0)+' hrs/month</div></div>'
+'</div>';
v+='<h2>Staffing plan by role</h2>'+tbl(['Role','Hire','Where','Release / redeploy','Where','Net'],
  P.rows.map(r=>[r[0],r[1],r[2],r[3],r[4],(r[5]>=0?'+':'')+r[5]]),
  (c,i)=>{if(i===1&&Number(c)>0)return 'neg';if(i===3&&Number(c)>0)return 'pos';return ''})
+'<p class="note">"Release" is not a termination decision: their whole workload fits in colleagues with room, so they are available for relocation, new clients or another role. Names in POD Insights.</p>';
v+='<h2>HC vs required by role — '+D.meta.month+'</h2>'
+tbl(['Role','Actual HC','Required today','Required with the proposal','Δ (HC − proposal)'],
  D.role_rows.map(r=>[r[0],fmt(r[1],0),fmt(r[2]),fmt(r[3]),(r[4]>=0?'+':'')+fmt(r[4])]),
  (c,i)=>i===4?(Number(String(c).replace('+',''))<0?'neg':'pos'):'');
if(D.unknown.length)v+='<p class="note">People in the export not found in the HC file (their work was re-placed): '+D.unknown.join(', ')+'</p>';
document.getElementById('t-ov').innerHTML=v;
/* ---------- pods ---------- */
const pods=Object.keys(D.pods).sort();
document.getElementById('t-pod').innerHTML='<h2>POD Insights</h2><div class="fbar"><div class="f"><label>Select POD</label>'
+'<select id="ps">'+pods.map(p=>'<option>'+p+'</option>').join('')+'</select></div></div><div id="po"></div>';
const si=M.indexOf(D.meta.month);
function rp(){const p=document.getElementById('ps').value,d=D.pods[p];
 const hc=d.roles.reduce((a,r)=>a+r[1],0),rq=d.roles.reduce((a,r)=>a+r[2+si],0);
 const sur=d.roles.reduce((a,r)=>a+Math.max(0,r[1]-r[2+si]),0),sh=d.roles.reduce((a,r)=>a+Math.max(0,r[2+si]-r[1]),0);
 const th=d.plan.reduce((a,r)=>a+r[1],0),tr=d.plan.reduce((a,r)=>a+r[2],0);
 const fh=d.srs.reduce((a,r)=>a+Math.max(0,r[5]),0);
 let h='<div class="cards"><div class="card"><div class="v">'+fmt(hc,0)+'</div><div class="l">Actual HC</div></div>'
 +'<div class="card"><div class="v">'+fmt(rq)+'</div><div class="l">Required ('+D.meta.month+')</div><div class="d '+(hc>=rq?'pos':'neg')+'">net '+(hc>=rq?'+':'')+fmt(hc-rq)+'</div></div>'
 +'<div class="card"><div class="v pos">+'+fmt(sur)+'</div><div class="l">Surplus by role</div><div class="d neg">short −'+fmt(sh)+'</div></div>'
 +'<div class="card"><div class="v neg">'+th+'</div><div class="l">To hire</div></div>'
 +'<div class="card"><div class="v pos">'+tr+'</div><div class="l">Freed</div></div>'
 +'<div class="card"><div class="v">'+fmt(fh,0)+'</div><div class="l">Sr free hrs ('+d.srs.length+' Srs)</div><div class="d">≈ '+fmt(fh/D.meta.fte_hrs,1)+' FTEs</div></div></div>';
 if(d.plan.length)h+='<h3>Staffing plan — '+p+'</h3>'+tbl(['Role','Hire','Release','Net'],
   d.plan.map(r=>[r[0],r[1],r[2],(r[3]>=0?'+':'')+r[3]]).concat([['>>> TOTAL',th,tr,((th-tr)>=0?'+':'')+(th-tr)]]),
   (c,i)=>{if(i===1&&Number(c)>0)return 'neg';if(i===2&&Number(c)>0)return 'pos';return ''});
 h+='<h3>HC by role — actual vs required per month</h3>'+tbl(['Role','Actual HC',...M.map(m=>'Req '+m)],
   d.roles.map(r=>[r[0],r[1],...r.slice(2).map(x=>fmt(x))]),
   (c,i,r)=>i===2+si&&(r[1]-Number(String(c).replace(/,/g,'')))<-0.25?'neg':'');
 if(d.freed.length)h+='<h3>People freed by the redistribution</h3>'
   +tbl(['Employee','Role','Hours released','Who takes their work'],d.freed.map(r=>[r[0],r[1],fmt(r[2]),r[3]]));
 if(d.srs.length)h+='<h3>Sr. Accountant availability</h3>'
   +tbl(['Sr','Direct reports','Span','Ops Rhythm hrs','Kept task hrs','Room hrs','Status','Clients'],
     d.srs.map(r=>[r[0],r[1],r[2],fmt(r[3]),fmt(r[4]),fmt(r[5]),r[6],r[7]]),
     (c,i)=>i===5?(Number(String(c).replace(/,/g,''))>0?'pos':'neg'):'');
 const tot=M.map((_,i)=>d.clients.reduce((a,r)=>a+r[1+i],0));
 h+='<h3>Required HC by client — every client of the POD</h3>'
   +tbl(['Client',...M.map(m=>'Req HC '+m)],[['>>> TOTAL POD ('+d.clients.length+' clients)',...tot.map(x=>fmt(x,2))]]
     .concat(d.clients.map(r=>[r[0],...r.slice(1).map(x=>fmt(x,2))])));
 document.getElementById('po').innerHTML=h}
document.getElementById('ps').onchange=rp;rp();
/* ---------- srs ---------- */
const SR=D.sr;
document.getElementById('t-sr').innerHTML='<h2>Sr. Accountants</h2><div class="cards">'
+'<div class="card"><div class="v">'+SR.n+'</div><div class="l">On payroll</div></div>'
+'<div class="card"><div class="v pos">'+SR.avail+'</div><div class="l">With availability</div><div class="d">'+fmt(SR.free_hrs,0)+' free hrs/month</div></div>'
+'<div class="card"><div class="v '+(SR.extra?'neg':'pos')+'">'+SR.extra+'</div><div class="l">Extra Srs suggested</div></div></div>'
+'<p>Room = 7.5h × '+D.meta.wd+' days − Ops Rhythm (35 + 1.5 × direct reports) − the tasks they keep. Span band '
+D.meta.span[0]+'–'+D.meta.span[1]+', stretch to '+D.meta.span[2]+' when their hours allow it.</p>'
+(SR.moves.length?'<h3>Suggested reporting changes</h3>'+tbl(['POD','Employee','Role','Reports to today','Suggested Sr','Action'],SR.moves):'<p class="pos">No reporting changes needed.</p>');
/* ---------- task detail ---------- */
let view='new',F={pod:'All',mgr:'All',emp:'All',cli:'All'};
const nm=M.length,IDX={pod:0,emp:1,mgr:2,role:3,ideal:4,cli:5,type:6,sub:7};
function rows(){return view==='new'?D.tasks_new:D.tasks_now}
function opts(rs,i){return ['All',...[...new Set(rs.map(r=>S[r[i]]))].filter(Boolean).sort()]}
function flt(){let r=rows();
 if(F.pod!=='All')r=r.filter(x=>S[x[0]]===F.pod);if(F.mgr!=='All')r=r.filter(x=>S[x[2]]===F.mgr);
 if(F.emp!=='All')r=r.filter(x=>S[x[1]]===F.emp);if(F.cli!=='All')r=r.filter(x=>S[x[5]]===F.cli);return r}
function rtd(){const rs=rows();
 let h='<h2>Task detail</h2><div class="fbar"><div class="f"><label>View</label><select id="v">'
 +'<option value="new"'+(view==='new'?' selected':'')+'>Proposed distribution</option>'
 +'<option value="now"'+(view==='now'?' selected':'')+'>As assigned today</option></select></div>';
 const mk=(id,lab,vals,cur)=>'<div class="f"><label>'+lab+'</label><select id="'+id+'">'+vals.map(v=>'<option'+(v===cur?' selected':'')+'>'+v+'</option>').join('')+'</select></div>';
 h+=mk('fp','POD',opts(rs,0),F.pod);let r2=F.pod==='All'?rs:rs.filter(x=>S[x[0]]===F.pod);
 h+=mk('fm','Direct manager',opts(r2,2),F.mgr);let r3=F.mgr==='All'?r2:r2.filter(x=>S[x[2]]===F.mgr);
 h+=mk('fe','Employee',opts(r3,1),F.emp);let r4=F.emp==='All'?r3:r3.filter(x=>S[x[1]]===F.emp);
 h+=mk('fc','Client',opts(r4,5),F.cli)+'</div>';
 const f=flt(),tot=M.map((_,i)=>f.reduce((a,r)=>a+r[8+i],0));
 h+='<p class="note">'+fmt(f.length,0)+' rows · hours: '+M.map((m,i)=>m.split(' ')[0]+' '+fmt(tot[i],0)).join(' | ')+'</p>';
 if(F.emp!=='All'){const by={};f.forEach(r=>{const c=S[r[5]];by[c]=by[c]||Array(nm).fill(0);M.forEach((_,i)=>by[c][i]+=r[8+i])});
  h+='<h3>Hours by client — '+F.emp+'</h3>'+tbl(['Client',...M.map(m=>'Hrs '+m)],
    Object.entries(by).sort((a,b)=>b[1][si]-a[1][si]).map(([c,v])=>[c,...v.map(x=>fmt(x))]))}
 const L=700;h+=(f.length>L?'<p class="note">Showing first '+L+' rows.</p>':'')
 +tbl(['POD','Employee','Manager','Role','Ideal role','Client','Type','Subtype',...M.map(m=>'Hrs '+m)],
   f.slice(0,L).map(r=>[S[r[0]],S[r[1]],S[r[2]],S[r[3]],S[r[4]],S[r[5]],S[r[6]],S[r[7]],...r.slice(8).map(x=>fmt(x))]));
 document.getElementById('t-td').innerHTML=h;
 document.getElementById('v').onchange=e=>{view=e.target.value;F={pod:'All',mgr:'All',emp:'All',cli:'All'};rtd()};
 [['fp','pod'],['fm','mgr'],['fe','emp'],['fc','cli']].forEach(([id,k])=>document.getElementById(id).onchange=e=>{
   F[k]=e.target.value;if(k==='pod'){F.mgr='All';F.emp='All';F.cli='All'}if(k==='mgr'){F.emp='All';F.cli='All'}rtd()})}
rtd();
/* ---------- dictionary ---------- */
document.getElementById('t-dic').innerHTML=`
<h2>How to read it</h2>
<ol><li><b>Verdict</b>: HC on payroll vs the hours the work really needs, and what that means in hires and releases.</li>
<li><b>POD Insights</b>: per POD — role gaps, staffing plan, who gets freed, Sr availability and every client's required HC.</li>
<li><b>Sr. Accountants</b>: span of control and reporting-line changes.</li>
<li><b>Task detail</b>: what each person works on today vs in the proposal.</li></ol>
<h2>Rules used</h2>
<dl>
<dt>One FTE</dt><dd>${'7.5'}h × ${D.meta.wd} days = ${fmt(D.meta.fte_hrs,0)} hrs. Task hours are grossed up by each role's utilization &amp; absenteeism before dividing.</dd>
<dt>Base month</dt><dd>Everyone keeps what they do today unless they exceed their capacity; then they release their own-role tasks first, then work of higher roles they were covering.</dd>
<dt>Ideal role</dt><dd>Derived from this export: the role that does most of that task across Proper (by hours), capped at Sr. A task can move to that role or one level up (AC1 → AC2 → GA → GA II) — never down and never to a Sr.</dd>
<dt>Unowned work</dt><dd>Clients with no assignee (new clients, people not in the HC file) are distributed 100% by ideal role.</dd>
<dt>Sr requirement</dt><dd>Ops Rhythm (35 + 1.5 × direct reports, scaled by working days) + the tasks they keep. Span band ${D.meta.span[0]}–${D.meta.span[1]}, stretch ${D.meta.span[2]}.</dd>
<dt>Sr+ hand-down</dt><dd>${D.meta.sr_shed?'ON — Srs keep only Other-type and Sr-ideal tasks; the rest goes to its ideal role.':'OFF — Srs and above keep the work they do today (only overloads are corrected).'}</dd>
<dt>Freed people</dt><dd>Their whole workload fits in colleagues of the same POD with room. Capped by that POD/role surplus, so the plan stays realistic.</dd>
</dl>`;
</script></body></html>
"""


# --------------------------------------------------------------------------- #
def generate(cfg: dict, log=print) -> dict:
    for label, key in (("Capacity export", "export"), ("Actual HC", "hc")):
        if not cfg.get(key) or not Path(cfg[key]).is_file():
            raise FileNotFoundError(f"{label} file not found: {cfg.get(key) or '(empty)'}")
    p = Params(working_days=int(cfg["working_days"]),
               sr_span_min=int(cfg["sr_span_min"]),
               sr_span_max=max(int(cfg["sr_span_max"]), int(cfg["sr_span_min"])),
               sr_span_stretch=max(int(cfg["sr_span_stretch"]), int(cfg["sr_span_max"])))
    sr_shed = bool(cfg.get("sr_shed"))

    log("Reading the capacity export and the HC file...")
    core = build_core_hours(cfg["export"], cfg["hc"])
    m_idx = int(cfg.get("month_idx") or 1)
    if m_idx not in dict(core["months"]):
        m_idx = core["months"][0][0]
    log(f"  {len(core['client_master'])} clients · {len(core['emp_task']):,} task rows · "
        f"{sum(core['hc_by_role'].values())} people · focus {dict(core['months'])[m_idx]}")

    log("Proposing the distribution (this is the slow step)...")
    current, proposed, moves, nj_roster, freed, _ = task_detail(core, p, m_idx, sr_shed)
    log(f"  {len(moves):,} tasks reassigned · {int(nj_roster['nj_count'].sum()) if len(nj_roster) else 0} "
        f"new joiners · {len(freed)} people freed")

    log("Sr. Accountant organization...")
    sr_det = sr_detail(core, p, m_idx, keep_all=not sr_shed)
    sr_sug, sr_after, sr_extra, sr_cli = sr_reorg(core, p, m_idx, keep_all=not sr_shed)
    plan = staffing_plan(core, p, m_idx, nj_roster, freed, sr_extra)
    log(f"  hire {plan['hire_total']} · release {plan['release_total']} · net {plan['net']}")

    hrs_cols = [f"Hrs {lbl}" for _, lbl in core["months"]]
    opb = ops_by_pod(core, p)
    pod_role = required_hc(proposed, hrs_cols, p, by=["pod", "role"], ops_by_pod_map=opb)
    client_req = required_hc(proposed, hrs_cols, p, by=["client"]).set_index("client")

    log("Building Excel + HTML...")
    xls = build_excel(p, m_idx, core, current, proposed, moves, nj_roster, freed,
                      sr_det, sr_sug, sr_after, sr_cli, pod_role, client_req, plan)
    html = build_report(core, p, m_idx, sr_shed, current, proposed, moves, nj_roster,
                        freed, sr_det, sr_sug, sr_after, sr_extra, sr_cli, plan, xls)

    out_dir = Path(cfg["out"]) if cfg.get("out") else Path(cfg["export"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    html_path = out_dir / f"Hours_Distribution_Report_{stamp}.html"
    html_path.write_text(html, encoding="utf-8")
    log(f"✔ HTML: {html_path}  ({html_path.stat().st_size / 1e6:.1f} MB)")
    xlsx_path = None
    if cfg.get("save_xlsx"):
        xlsx_path = out_dir / f"Hours_Distribution_{stamp}.xlsx"
        xlsx_path.write_bytes(xls)
        log(f"✔ Excel: {xlsx_path}")
    return {"html": str(html_path), "xlsx": str(xlsx_path) if xlsx_path else None,
            "plan": plan}


def open_path(path: str):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        else:
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", path], check=False)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    cfg = dict(DEFAULTS)
    if SETTINGS_FILE.is_file():
        try:
            cfg.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    root = tk.Tk()
    root.title("Hours Distribution — Report Generator")
    root.geometry("860x680")
    try:
        ttk.Style().theme_use("vista")
    except Exception:
        pass
    V = {k: (tk.BooleanVar(value=v) if isinstance(v, bool)
             else tk.IntVar(value=v) if isinstance(v, int) else tk.StringVar(value=v))
         for k, v in cfg.items()}
    month_map, month_var = {}, tk.StringVar()

    main = ttk.Frame(root, padding=12)
    main.pack(fill="both", expand=True)
    ttk.Label(main, text="Hours Distribution", font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(main, text="Today's model, no invoice goals: proposes how to distribute the work by "
                         "hours and tells you if you need people — and who could be released.",
              foreground="#555", wraplength=800).pack(anchor="w", pady=(0, 8))

    ff = ttk.LabelFrame(main, text="Input files", padding=10)
    ff.pack(fill="x")
    ff.columnconfigure(1, weight=1)

    def pick(var, title, is_export=False):
        def _d():
            path = filedialog.askopenfilename(title=title, filetypes=[("Excel", "*.xlsx *.xlsm")],
                                              initialdir=str(Path(var.get()).parent) if var.get() else None)
            if path:
                var.set(path)
                if is_export:
                    load_months()
        return _d
    for i, (lab, key, isx) in enumerate([("Capacity projection export", "export", True),
                                         ("Actual HC (Weekly Report)", "hc", False)]):
        ttk.Label(ff, text=lab).grid(row=i, column=0, sticky="w", pady=3)
        ttk.Entry(ff, textvariable=V[key]).grid(row=i, column=1, sticky="ew", padx=6)
        ttk.Button(ff, text="Browse…", command=pick(V[key], lab, isx)).grid(row=i, column=2)

    pf = ttk.LabelFrame(main, text="Parameters", padding=10)
    pf.pack(fill="x", pady=(10, 0))
    for i, (lab, key, lo, hi) in enumerate([("Working days / month", "working_days", 15, 26),
                                            ("Span of control — min", "sr_span_min", 1, 20),
                                            ("Span of control — max", "sr_span_max", 1, 25),
                                            ("Span stretch (if hours allow)", "sr_span_stretch", 1, 40)]):
        cell = ttk.Frame(pf)
        cell.grid(row=0, column=i, sticky="w", padx=(0, 18))
        ttk.Label(cell, text=lab).pack(anchor="w")
        ttk.Spinbox(cell, from_=lo, to=hi, textvariable=V[key], width=10).pack(anchor="w")
    ttk.Checkbutton(pf, text="Sr+ hand down the work that isn't theirs (Other / Sr-ideal stays)",
                    variable=V["sr_shed"]).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))

    of = ttk.LabelFrame(main, text="Output", padding=10)
    of.pack(fill="x", pady=(10, 0))
    of.columnconfigure(3, weight=1)
    ttk.Label(of, text="Focus month").grid(row=0, column=0, sticky="w")
    month_cb = ttk.Combobox(of, textvariable=month_var, state="readonly", width=22)
    month_cb.grid(row=0, column=1, padx=6)
    ttk.Label(of, text="Folder").grid(row=0, column=2, sticky="w")
    ttk.Entry(of, textvariable=V["out"]).grid(row=0, column=3, sticky="ew", padx=6)
    ttk.Button(of, text="Browse…", command=lambda: V["out"].set(
        filedialog.askdirectory() or V["out"].get())).grid(row=0, column=4)
    ttk.Checkbutton(of, text="Also save the Excel separately",
                    variable=V["save_xlsx"]).grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))

    af = ttk.Frame(main)
    af.pack(fill="x", pady=(12, 6))
    gen = ttk.Button(af, text="▶  Generate report")
    gen.pack(side="left")
    ob = ttk.Button(af, text="Open report", state="disabled")
    ob.pack(side="left", padx=6)
    status = ttk.Label(af, text="Ready", foreground="#0a7")
    status.pack(side="right")
    box = tk.Text(main, height=14, wrap="word", bg="#11141a", fg="#dfe3ea", relief="flat")
    box.pack(fill="both", expand=True)
    box.configure(state="disabled")

    def log(m):
        box.configure(state="normal")
        box.insert("end", str(m) + "\n")
        box.see("end")
        box.configure(state="disabled")
        root.update_idletasks()

    def load_months():
        path = V["export"].get()
        if not path or not Path(path).is_file():
            return
        status.configure(text="Reading months…", foreground="#c80")

        def w():
            try:
                ms = parse_months(pd.read_excel(path, sheet_name="Client_Role_Detail", nrows=1))
                month_map.clear()
                month_map.update({lbl: i for i, lbl in ms})
                root.after(0, lambda: (month_cb.configure(values=list(month_map)),
                                       month_var.set(list(month_map)[0] if month_map else ""),
                                       status.configure(text=f"{len(month_map)} months",
                                                        foreground="#0a7")))
            except Exception as e:
                root.after(0, lambda: (status.configure(text="Could not read months", foreground="#c33"),
                                       log(f"⚠ {e}")))
        threading.Thread(target=w, daemon=True).start()

    res = {}

    def go():
        c = {k: (bool(v.get()) if isinstance(v, tk.BooleanVar) else v.get()) for k, v in V.items()}
        c["month_idx"] = month_map.get(month_var.get(), 1)
        if not c["export"] or not c["hc"]:
            messagebox.showwarning("Missing files", "Select the capacity export and the HC file.")
            return
        try:
            SETTINGS_FILE.write_text(json.dumps(c, indent=2), encoding="utf-8")
        except Exception:
            pass
        gen.configure(state="disabled")
        ob.configure(state="disabled")
        status.configure(text="Working…", foreground="#c80")
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.configure(state="disabled")

        def w():
            try:
                out = generate(c, log=lambda m: root.after(0, log, m))
                res.update(out)
                pl = out["plan"]
                root.after(0, lambda: (log(f"\nVERDICT — hire {pl['hire_total']} · release "
                                           f"{pl['release_total']} · net {pl['net']}"),
                                       status.configure(text="Done", foreground="#0a7"),
                                       ob.configure(state="normal")))
            except Exception as e:
                root.after(0, lambda: (status.configure(text="Failed", foreground="#c33"),
                                       log("✖ " + str(e)), log(traceback.format_exc())))
            finally:
                root.after(0, lambda: gen.configure(state="normal"))
        threading.Thread(target=w, daemon=True).start()

    gen.configure(command=go)
    ob.configure(command=lambda: open_path(res.get("html", "")))
    if V["export"].get():
        load_months()
    log("Select the capacity export and the HC file, set the span of control and press Generate.")
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Hours-only distribution proposal")
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--export"); ap.add_argument("--hc"); ap.add_argument("--out")
    ap.add_argument("--month", type=int); ap.add_argument("--working-days", type=int)
    ap.add_argument("--span-min", type=int); ap.add_argument("--span-max", type=int)
    ap.add_argument("--span-stretch", type=int)
    ap.add_argument("--sr-shed", action="store_true")
    ap.add_argument("--xlsx", action="store_true")
    a = ap.parse_args()
    if not a.cli:
        run_gui()
        return
    cfg = dict(DEFAULTS)
    if SETTINGS_FILE.is_file():
        try:
            cfg.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    for src, key in [(a.export, "export"), (a.hc, "hc"), (a.out, "out"), (a.month, "month_idx"),
                     (a.working_days, "working_days"), (a.span_min, "sr_span_min"),
                     (a.span_max, "sr_span_max"), (a.span_stretch, "sr_span_stretch")]:
        if src is not None:
            cfg[key] = src
    cfg["sr_shed"] = bool(a.sr_shed or cfg.get("sr_shed"))
    cfg["save_xlsx"] = bool(a.xlsx or cfg.get("save_xlsx"))
    generate(cfg, log=print)


if __name__ == "__main__":
    main()
