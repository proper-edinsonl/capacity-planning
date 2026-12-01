"""
Hybrid Capacity Transition Model — Hours vs. Invoice-Goal (AC1) scenarios
=========================================================================
Inputs:
  1. Capacity export  (Capacity_Projection_Cascade_ROI_*.xlsx)  — Baseline_Audit,
     Client_Role_Detail, Client_FTEs_by_Month, Employee_Level
  2. Volume/AHT input (01 Volume_AHT_*.xlsx)                    — vol, Goals AC1
  3. Actual HC        (02 Actual HC_*.xlsx)                     — Weekly Report

Views produced:
  * Scenario Summary   — FTEs by month: current hours model vs 4 hybrid scenarios
  * Client Transition  — per-client hours vs goal-based AC1 requirement
  * Employee Transition— per-employee load today vs hybrid, AC1 invoice
                         assignments (1-3 PMS), New Joiners plan, availability alerts

Run:  streamlit run hybrid_transition.py
"""

import io
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

INVOICE_SUBTYPES = {"Invoice", "Invoice from WO", "Utility Bill"}
# roles above Sr. Accountant: they should carry no tickets — everything they do
# (other than invoices, which go to AC1) is handed to the Sr. Accountants
ABOVE_SR_ROLES = {"Assistant Manager", "Principal Accountant", "Accounting Manager"}
SR_PLUS_ROLES = {"Sr. Accountant"} | ABOVE_SR_ROLES
PROD_ROLES = ["Accountant I", "Accountant II", "General Accountant", "General Accountant II"]


def ops_rhythm_hours(direct_reports: float, working_days: float) -> float:
    """Client-Management model: (35 + 1.5 x direct reports) scaled by wd/20."""
    return (35.0 + 1.5 * float(direct_reports)) * (working_days / 20.0)
MONTH_NUM = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}


def canon_pod(s) -> str:
    return str(s).strip().title() if pd.notna(s) else "No Pod"
FTE_HOURS_PER_DAY = 7.5          # matches app: Final Hours / Final FTEs = 165 @ 22 wd
SCENARIOS = [
    ("Medium Touch", "Full AP"),
    ("Medium Touch", "Mixed AP"),
    ("Low Touch", "Full AP"),
    ("Low Touch", "Mixed AP"),
]

# --------------------------------------------------------------------------- #
# Parameters                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    working_days: int = 21
    shrinkage: float = 0.13
    full_ap_hours: float = 6.0
    mixed_ap_hours: float = 4.0
    mixed_other_hours: float = 2.0
    max_pms_per_ac1: int = 4
    sr_span_min: int = 7        # capacity model: 7-9 direct reports = ✅
    sr_span_max: int = 9        # target band
    sr_span_stretch: int = 15   # stretch limit when the Sr still has free hours

    def ap_hours(self, mode: str) -> float:
        return self.full_ap_hours if mode == "Full AP" else self.mixed_ap_hours

    def other_hours(self, mode: str) -> float:
        return 0.0 if mode == "Full AP" else self.mixed_other_hours


# --------------------------------------------------------------------------- #
# Loading                                                                     #
# --------------------------------------------------------------------------- #
def _stamp(*paths):
    """Size+mtime of each input, so re-saving a file busts the cache."""
    out = []
    for p in paths:
        try:
            s = os.stat(p)
            out.append((p, s.st_mtime_ns, s.st_size))
        except OSError:
            out.append((p, 0, 0))
    return tuple(out)


@st.cache_data(show_spinner="Loading workbooks...")
def load_data(export_path: str, vol_path: str, hc_path: str, cache_stamp=None) -> dict:
    data = {}
    data["baseline"] = pd.read_excel(export_path, sheet_name="Baseline_Audit")
    data["crd"] = pd.read_excel(export_path, sheet_name="Client_Role_Detail")
    data["cftes"] = pd.read_excel(export_path, sheet_name="Client_FTEs_by_Month")
    data["emp_level"] = pd.read_excel(export_path, sheet_name="Employee_Level")
    data["vol"] = pd.read_excel(vol_path, sheet_name="vol")
    data["goals_raw"] = pd.read_excel(vol_path, sheet_name="Goals AC1", header=None)
    data["hc"] = pd.read_excel(hc_path, sheet_name="Weekly Report")
    return data


def parse_months(crd: pd.DataFrame) -> list:
    """[(idx, 'M1 (June 2026)'), ...] ordered."""
    months = []
    for c in crd.columns:
        m = re.match(r"(M(\d+) \([^)]+\)) - Final Hours$", str(c))
        if m:
            months.append((int(m.group(2)), m.group(1)))
    return sorted(set(months))


def month_period(label: str):
    """'M1 (June 2026)' -> (Timestamp month start, Timestamp month end)."""
    m = re.search(r"\((\w+) (\d{4})\)", label)
    start = pd.Timestamp(int(m.group(2)), MONTH_NUM[m.group(1)], 1)
    return start, start + pd.offsets.MonthEnd(0)


def active_fraction(go_live, final_service, label: str) -> float:
    """Share of the calendar month the client is active (volume driver).

    Mirrors how the app treats vol tickets as steady-state monthly volume:
    0 before go-live month, prorated in the go-live / churn months, 1 between.
    """
    p_start, p_end = month_period(label)
    start_eff, end_eff = p_start, p_end
    gl = pd.to_datetime(go_live, errors="coerce")
    fsd = pd.to_datetime(final_service, errors="coerce")
    if pd.notna(gl):
        if gl > p_end:
            return 0.0
        start_eff = max(start_eff, gl)
    if pd.notna(fsd):
        if fsd < p_start:
            return 0.0
        end_eff = min(end_eff, fsd)
    days = (end_eff - start_eff).days + 1
    return max(0.0, min(1.0, days / p_end.day))


def parse_goals(goals_raw: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame: touch, pms, rate_per_hour (invoices/hour, processing).

    The sheet stores goals for a 6h full-AP day and a 4h mixed-AP day; both
    are linear in hours, so we persist a single hourly rate per touch x PMS.
    Column layout: B=Type, C=PMS, D=full-AP goal (6h), F=mixed-AP goal (4h).
    """
    rows = []
    for _, r in goals_raw.iterrows():
        touch = str(r.iloc[1]).strip()
        if touch not in ("Medium Touch", "Low Touch"):
            continue
        pms = str(r.iloc[2]).strip()
        full_goal = pd.to_numeric(r.iloc[3], errors="coerce")
        mixed_goal = pd.to_numeric(r.iloc[5], errors="coerce")
        if pd.isna(full_goal):
            continue
        rate = full_goal / 6.0
        if pd.notna(mixed_goal) and abs(mixed_goal / 4.0 - rate) > 0.05 * rate:
            rate = (rate + mixed_goal / 4.0) / 2.0  # average if sheet diverges
        rows.append({"touch": touch, "pms": pms, "rate_per_hour": rate})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Core derivation                                                             #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Deriving model core...")
def build_core(export_path: str, vol_path: str, hc_path: str, cache_stamp=None) -> dict:
    # the resolution of every rule below (including the ideal role of
    # unclassified tasks) is derived from THESE files on every run
    d = load_data(export_path, vol_path, hc_path,
                  cache_stamp=_stamp(export_path, vol_path, hc_path))
    baseline, crd, cftes, el = d["baseline"], d["crd"], d["cftes"], d["emp_level"]
    vol = d["vol"]

    months = parse_months(crd)
    goals = parse_goals(d["goals_raw"])
    median_rate = goals.groupby("touch")["rate_per_hour"].median().to_dict()

    # ---- client master ---------------------------------------------------- #
    cm = (
        baseline.groupby("Client")
        .agg(
            pod=("POD", "first"),
            sr=("Sr. Accountant", "first"),
            pms=("PMS", "first"),
            mrr=("MRR ($)", "first"),
            go_live=("Go Live", "first"),
            final_service=("Final Service Date", "first"),
        )
        .reset_index()
        .rename(columns={"Client": "client"})
    )
    cm["pod"] = cm["pod"].map(canon_pod)

    # ---- monthly volume factor per client: date-based active fraction ----- #
    # (hours ratios embed learning curve and can't be used for ticket volume)
    factors = {}
    for _, r in cm.iterrows():
        factors[r["client"]] = {
            i: active_fraction(r["go_live"], r["final_service"], lbl) for i, lbl in months
        }
    fac_df = pd.DataFrame(factors).T
    fac_df.index.name = "client"

    # ---- invoice universe: base monthly tickets + processing hours -------- #
    inv_mask = baseline["Sub-process"].isin(INVOICE_SUBTYPES) & (baseline["Process"] == "AP")
    inv = baseline[inv_mask]
    inv_client = (
        inv.groupby("Client")
        .agg(
            tickets=("Closed Tix (Proc)", "sum"),
            proc_hours_shr=("Total Hrs Proc w/ Shrinkage", "sum"),
            prod_hours=("Prod Hrs Proc (M1)", "sum"),
        )
        .reset_index()
        .rename(columns={"Client": "client"})
    )
    # shrinkage/utilization uplift PER ROLE, as the app applies it (e.g. AC1
    # util 85% -> ~1.33x, Sr util 50% -> ~2.26x). Derived from Baseline_Audit.
    def _ratio(df, num, den, by):
        g = df.groupby(by).agg(n=(num, "sum"), d=(den, "sum"))
        return (g["n"] / g["d"].replace(0, np.nan)).dropna().to_dict()

    proc_uplift = _ratio(baseline, "Total Hrs Proc w/ Shrinkage", "Prod Hrs Proc (M1)",
                         "Processor Role")
    rev_uplift = _ratio(baseline[baseline["Prod Hrs Rev (M1)"] > 0],
                        "Total Hrs Rev w/ Shrinkage", "Prod Hrs Rev (M1)", "Reviewer Role")
    tot_prod = inv["Prod Hrs Proc (M1)"].sum()
    shrink_uplift = inv["Total Hrs Proc w/ Shrinkage"].sum() / tot_prod if tot_prod else 1.33
    def uplift_for(role, activity):
        table = proc_uplift if activity == "Processing" else rev_uplift
        return table.get(role, shrink_uplift)

    # ---- CRD hours: client x role x month ---------------------------------- #
    crd_d = crd[crd["Required Role"] != ">>> CLIENT TOTAL"].copy()
    role_hours = crd_d[["Client", "Required Role", "POD"]].copy()
    for i, lbl in months:
        role_hours[f"M{i}"] = crd_d[f"{lbl} - Final Hours"]
    role_hours = role_hours.rename(columns={"Client": "client", "Required Role": "role", "POD": "pod"})
    role_hours["pod"] = role_hours["pod"].map(canon_pod)

    # ---- employees --------------------------------------------------------- #
    el = el.copy()
    el["relocate_alert"] = el["Role"].str.contains("Alert Relocate", na=False)
    el["role_clean"] = el["Role"].str.replace(" - Alert Relocate", "", regex=False)
    emp = el[["Email", "role_clean", "POD", "relocate_alert"]].rename(
        columns={"Email": "email", "role_clean": "role", "POD": "pod"}
    )
    emp["pod"] = emp["pod"].map(canon_pod)
    # hire date from the HC file (June volume shows 0 hrs for post-June hires)
    hc_dates = (
        d["hc"].dropna(subset=["Work Email"])
        .assign(email=lambda x: x["Work Email"].str.strip().str.lower())
        .drop_duplicates("email")
        .set_index("email")["Start Date"]
    )
    emp["start_date"] = pd.to_datetime(
        emp["email"].str.strip().str.lower().map(hc_dates), errors="coerce"
    ).dt.date
    manager_by_email = (
        d["hc"].dropna(subset=["Work Email"])
        .assign(email=lambda x: x["Work Email"].str.strip().str.lower())
        .drop_duplicates("email")
        .set_index("email")["Manager email"].fillna("")
        .to_dict()
    )
    for i, lbl in months:
        emp[f"busy_M{i}"] = el[f"{lbl} Busy Hrs"]
        emp[f"cap_M{i}"] = el[f"{lbl} Busy Hrs"].fillna(0) + el[f"{lbl} Hrs Left"].fillna(0)
    # role capacity reference (median monthly available hours, M1 basis)
    role_cap_m1 = emp.groupby("role")["cap_M1"].median().to_dict()
    wd_export = float(baseline["Working Days (M1)"].mode().iloc[0]) if "Working Days (M1)" in baseline else 22.0

    # ---- per-employee invoice base (actual assignment, June) --------------- #
    vinv = vol[vol["subtype"].isin(INVOICE_SUBTYPES) & (vol["type"] == "AP")].copy()
    vinv["client"] = vinv["client_name"].str.strip()
    vinv["hours_shr_row"] = vinv["Capacity Processing Hours"] * [
        uplift_for(r, "Processing") for r in vinv["Proc Role"]
    ]
    emp_inv = (
        vinv.groupby(["processor", "client"])
        .agg(tickets=("Closed tickets with Proc time", "sum"),
             hours=("Capacity Processing Hours", "sum"),
             hours_shr=("hours_shr_row", "sum"),
             pms=("PMS", "first"))
        .reset_index()
        .rename(columns={"processor": "email"})
    )

    # ---- person-task detail: the ACTUAL operation today (from vol) --------- #
    vv = vol.copy()
    vv["client"] = vv["client_name"].str.strip()
    vv["pod"] = vv["POD"].map(canon_pod)
    def ideal_norm(s):
        # tasks ideally owned above Sr cascade to Sr; blank = anyone can do it
        return s.fillna("Any").replace({r: "Sr. Accountant" for r in ABOVE_SR_ROLES})

    base_cols = ["pod", "client", "type", "subtype", "PMS"]
    proc = vv[base_cols + ["processor", "Proc Role", "Closed tickets with Proc time",
                           ">>> FINAL Capacity Proc AHT", "Capacity Processing Hours"]].copy()
    proc.columns = base_cols + ["email", "role", "tickets", "aht_min", "hours"]
    proc["activity"] = "Processing"
    proc["ideal_role"] = ideal_norm(vv["Prc"]).values
    rev = vv[base_cols + ["reviewer", "Rev Role", "Closed tickets with rev time",
                          ">>> FINAL Capacity Rev AHT", "Capacity reviewing hours"]].copy()
    rev.columns = base_cols + ["email", "role", "tickets", "aht_min", "hours"]
    rev["activity"] = "Review"
    rev["ideal_role"] = ideal_norm(vv["Rv"]).values
    emp_task = pd.concat([proc, rev], ignore_index=True).rename(columns={"PMS": "pms"})
    emp_task = emp_task[(emp_task["hours"].fillna(0) > 0) | (emp_task["tickets"].fillna(0) > 0)]
    # capacity uplift per row (utilization x absenteeism of that role/activity):
    # productive hours x uplift = capacity-model demand hours
    emp_task["uplift"] = [uplift_for(r, a)
                          for r, a in zip(emp_task["role"], emp_task["activity"])]
    emp_task["hours_shr"] = emp_task["hours"].fillna(0) * emp_task["uplift"]
    # clients that exist only in the capacity export (new/forecast clients,
    # removed from the vol file): bring their volume & AHT in as UNASSIGNED
    # work per pod so it can be distributed by the rebalancer
    vol_clients = set(vv["client"])
    miss = baseline[~baseline["Client"].str.strip().isin(vol_clients)].copy()
    if len(miss):
        miss["pod_c"] = miss["POD"].map(canon_pod)
        mp = pd.DataFrame({
            "pod": miss["pod_c"], "client": miss["Client"].str.strip(),
            "type": miss["Process"], "subtype": miss["Sub-process"], "pms": miss["PMS"],
            "email": "UNASSIGNED " + miss["pod_c"], "role": miss["Processor Role"],
            "tickets": miss["Closed Tix (Proc)"], "aht_min": miss["AHT Proc (min)"],
            "hours": miss["Closed Tix (Proc)"] * miss["AHT Proc (min)"] / 60.0,
            "activity": "Processing",
        })
        mr = pd.DataFrame({
            "pod": miss["pod_c"], "client": miss["Client"].str.strip(),
            "type": miss["Process"], "subtype": miss["Sub-process"], "pms": miss["PMS"],
            "email": "UNASSIGNED " + miss["pod_c"], "role": miss["Reviewer Role"],
            "tickets": miss["Closed Tix (Rev)"], "aht_min": miss["AHT Rev (min)"],
            "hours": miss["Closed Tix (Rev)"] * miss["AHT Rev (min)"].fillna(0) / 60.0,
            "activity": "Review",
        })
        extra = pd.concat([mp, mr], ignore_index=True)
        extra["ideal_role"] = ideal_norm(extra["role"])
        extra = extra[extra["hours"].fillna(0) > 0]
        extra["uplift"] = [uplift_for(r, a)
                           for r, a in zip(extra["role"], extra["activity"])]
        extra["hours_shr"] = extra["hours"] * extra["uplift"]
        emp_task = pd.concat([emp_task, extra], ignore_index=True)

    # ---- tasks with no ideal role in the Ideal sheet ----------------------- #
    # they go to the role that actually does most of that work across Proper
    # (by hours), capped at Sr. Accountant — never above.
    def _cap_sr(r):
        return "Sr. Accountant" if r in ABOVE_SR_ROLES else r

    rep = emp_task.assign(role_c=emp_task["role"].map(_cap_sr),
                          h=emp_task["hours"].fillna(0))
    def _top(keys):
        g = rep.groupby(keys + ["role_c"])["h"].sum().reset_index()
        g = g.sort_values("h").drop_duplicates(keys, keep="last")
        if len(keys) == 1:
            return dict(zip(g[keys[0]], g["role_c"]))
        return {tuple(r): v for r, v in
                zip(g[keys].itertuples(index=False, name=None), g["role_c"])}

    m3 = _top(["type", "subtype", "activity"])
    m2 = _top(["type", "subtype"])
    m1 = _top(["type"])
    glob = rep.groupby("role_c")["h"].sum().idxmax()

    need = emp_task["ideal_role"].isna() | (emp_task["ideal_role"] == "Any")
    resolved = [m3.get((t, s, a), m2.get((t, s), m1.get(t, glob)))
                for t, s, a in zip(emp_task.loc[need, "type"],
                                   emp_task.loc[need, "subtype"],
                                   emp_task.loc[need, "activity"])]
    emp_task.loc[need, "ideal_role"] = resolved
    if need.any():
        unclassified = (
            emp_task.loc[need].assign(resolved_role=resolved)
            .groupby(["type", "subtype", "activity", "resolved_role"])
            .agg(rows=("hours", "size"), hours=("hours", "sum"))
            .reset_index().sort_values("hours", ascending=False)
        )
    else:
        unclassified = pd.DataFrame(
            columns=["type", "subtype", "activity", "resolved_role", "rows", "hours"])

    emp_task["is_invoice_proc"] = (
        (emp_task["activity"] == "Processing")
        & (emp_task["type"] == "AP")
        & (emp_task["subtype"].isin(INVOICE_SUBTYPES))
    )

    # CRD total final hours per month (anchor so role split matches the model)
    crd_totals = {i: crd_d[f"{lbl} - Final Hours"].sum() for i, lbl in months}

    # actual active headcount per role (delivery pods only, from the HC file)
    hc = d["hc"]
    hc_all = hc[hc["Department unit"].astype(str).str.strip().str.lower().str.startswith("pod")].copy()
    hc_all["pod"] = hc_all["Department unit"].map(canon_pod)
    hc_all["role"] = hc_all["Job title"].str.strip()

    hc_act = hc_all[hc_all["Worker Status"] == "Active"]
    hc_by_role = hc_act["role"].value_counts().to_dict()
    hc_pod_role = hc_act.groupby(["pod", "role"]).size().to_dict()

    # per-month HC projection: add someone from their Start Date, drop them from
    # their Contract End Date — independent of today's Worker Status, so people
    # who haven't started yet or are already scheduled to leave land on the
    # right month instead of being frozen at today's snapshot for every month.
    hc_all["_hc_start"] = (pd.to_datetime(hc_all["Start Date"], errors="coerce")
                          if "Start Date" in hc_all.columns else pd.NaT)
    hc_all["_hc_end"] = (pd.to_datetime(hc_all["Contract End Date"], errors="coerce")
                        if "Contract End Date" in hc_all.columns else pd.NaT)
    hc_pod_role_by_month, hc_by_role_by_month = {}, {}
    for i, lbl in months:
        m_start, m_end = month_period(lbl)
        in_month = ((hc_all["_hc_start"].isna() | (hc_all["_hc_start"] <= m_end))
                    & (hc_all["_hc_end"].isna() | (hc_all["_hc_end"] >= m_start)))
        sub = hc_all[in_month]
        hc_pod_role_by_month[i] = sub.groupby(["pod", "role"]).size().to_dict()
        hc_by_role_by_month[i] = sub["role"].value_counts().to_dict()

    # ---- Sr. Accountant management data (ops rhythm inputs) ---------------- #
    hc_people = pd.DataFrame({
        "email": hc_act["Work Email"].astype(str).str.strip().str.lower(),
        "name": hc_act["Full name"],
        "role": hc_act["Job title"].str.strip(),
        "pod": hc_act["Department unit"].map(canon_pod),
        "manager": hc_act["Manager email"].astype(str).str.strip().str.lower(),
        "manager_name": hc_act["Manager full name"].fillna(""),
    }).drop_duplicates("email").reset_index(drop=True)
    sr_hc = hc_act[hc_act["Job title"].str.strip() == "Sr. Accountant"]
    sr_roster = pd.DataFrame({
        "pod": sr_hc["Department unit"].map(canon_pod),
        "email": sr_hc["Work Email"].astype(str).str.strip().str.lower(),
    }).drop_duplicates("email")
    sr_emails = set(sr_roster["email"])
    mgr_l = hc_act["Manager email"].astype(str).str.strip().str.lower()
    sr_direct_reports = mgr_l[mgr_l.isin(sr_emails)].value_counts().to_dict()
    # below-Sr actives whose manager is NOT an active Sr -> pending senior
    below = hc_act[hc_act["Job title"].str.strip().isin(PROD_ROLES)]
    orph = below[~below["Manager email"].astype(str).str.strip().str.lower().isin(sr_emails)]
    orphans = pd.DataFrame({
        "pod": orph["Department unit"].map(canon_pod),
        "email": orph["Work Email"].astype(str).str.strip().str.lower(),
        "role": orph["Job title"].str.strip(),
        "current_manager": orph["Manager email"].fillna("(none)"),
    }).sort_values(["pod", "role"]).reset_index(drop=True)
    # informational: MRR of the clients assigned to each Sr (from the export)
    sr_mrr = (cm.assign(srl=cm["sr"].astype(str).str.strip().str.lower())
              .groupby("srl")["mrr"].sum().to_dict())

    return {
        "months": months,
        "goals": goals,
        "median_rate": median_rate,
        "client_master": cm,
        "factors": fac_df,
        "inv_client": inv_client,
        "role_hours": role_hours,
        "employees": emp,
        "emp_inv": emp_inv,
        "emp_task": emp_task,
        "crd_totals": crd_totals,
        "hc_by_role": hc_by_role,
        "hc_pod_role": hc_pod_role,
        "hc_by_role_by_month": hc_by_role_by_month,
        "hc_pod_role_by_month": hc_pod_role_by_month,
        "manager_by_email": manager_by_email,
        "role_cap_m1": role_cap_m1,
        "wd_export": wd_export,
        "shrink_uplift": shrink_uplift,
        "sr_roster": sr_roster,
        "sr_direct_reports": sr_direct_reports,
        "orphans": orphans,
        "sr_mrr": sr_mrr,
        "hc_people": hc_people,
        "unclassified_tasks": unclassified,
    }


# --------------------------------------------------------------------------- #
# Scenario math                                                               #
# --------------------------------------------------------------------------- #
def fte_div_of(p: Params) -> float:
    """One FTE in capacity-model hours: 7.5h x working days."""
    return FTE_HOURS_PER_DAY * p.working_days


def capacity_hours(df: pd.DataFrame, hrs_cols) -> pd.DataFrame:
    """Productive task hours -> capacity-model demand hours (x row uplift)."""
    up = df["uplift"] if "uplift" in df.columns else 1.0
    return df[hrs_cols].mul(up, axis=0)


def required_hc(df: pd.DataFrame, hrs_cols, p: Params, by=None,
                ops_by_pod_map: dict = None) -> pd.DataFrame:
    """Required HC in the capacity convention: demand hours / (7.5h x wd).

    `by` is a list of grouping columns (e.g. ["pod", "role"]). Sr rows get the
    pod's Ops Rhythm hours added on top (management time is part of their need).
    """
    fd = fte_div_of(p)
    w = capacity_hours(df, hrs_cols)
    if by:
        out = w.groupby([df[c] for c in by]).sum() / fd
        out = out.reset_index()
        if ops_by_pod_map and "role" in by and "pod" in by:
            srm = out["role"] == "Sr. Accountant"
            for c in hrs_cols:
                out.loc[srm, c] += out.loc[srm, "pod"].map(ops_by_pod_map).fillna(0.0) / fd
        return out
    return (w.sum() / fd).to_frame().T


def order_with_subtotals(df: pd.DataFrame, role_col: str) -> pd.DataFrame:
    """Fixed role order + a production subtotal (AC1..GA II) before the Sr block.

    Sr requirement follows a different logic (clients/MRR/ops rhythm), so the
    pre-Sr subtotal and the grand total are shown separately.
    """
    order = PROD_ROLES + ["Sr. Accountant"] + sorted(ABOVE_SR_ROLES)
    d = df.copy()
    d["_rk"] = d[role_col].map(lambda r: order.index(r) if r in order else 99)
    d = d.sort_values("_rk").drop(columns="_rk")
    prod = d[d[role_col].isin(PROD_ROLES)]
    sub = prod.sum(numeric_only=True).to_dict(); sub[role_col] = ">>> SUBTOTAL AC1–GA II"
    tot = d.sum(numeric_only=True).to_dict(); tot[role_col] = ">>> TOTAL (incl. Sr+)"
    return pd.concat([prod, pd.DataFrame([sub]),
                      d[~d[role_col].isin(PROD_ROLES)], pd.DataFrame([tot])],
                     ignore_index=True)[d.columns]


def ops_by_pod(core: dict, p: Params) -> dict:
    """Total monthly Ops Rhythm hours of the Sr bench, per pod."""
    out = {}
    for _, s in core["sr_roster"].iterrows():
        out[s["pod"]] = out.get(s["pod"], 0.0) + ops_rhythm_hours(
            core["sr_direct_reports"].get(s["email"], 0), p.working_days)
    return out


def rate_for(core: dict, touch: str, pms: str) -> float:
    g = core["goals"]
    hit = g[(g["touch"] == touch) & (g["pms"] == pms)]
    if len(hit):
        return float(hit["rate_per_hour"].iloc[0])
    return float(core["median_rate"].get(touch, 12.0))


def client_scenarios(core: dict, p: Params) -> pd.DataFrame:
    """Per client x month: hours-model AC1 FTEs vs the 4 hybrid AC1 FTEs."""
    months = core["months"]
    cm = core["client_master"].set_index("client")
    fac = core["factors"]
    inv = core["inv_client"].set_index("client")
    rh = core["role_hours"]
    fte_div = FTE_HOURS_PER_DAY * p.working_days

    ac1_hours = (
        rh[rh["role"] == "Accountant I"].groupby("client")[[f"M{i}" for i, _ in months]].sum()
    )
    other_roles_hours = (
        rh[rh["role"] != "Accountant I"].groupby("client")[[f"M{i}" for i, _ in months]].sum()
    )

    # actual (today's assignment) hours of non-AC1 roles per client, and the
    # invoice-processing part they hand to AC1 under the hybrid model
    et = core["emp_task"]
    oth_actual = et[et["role"] != "Accountant I"].groupby("client")["hours_shr"].sum()
    oth_actual_inv = (
        et[(et["role"] != "Accountant I") & et["is_invoice_proc"]]
        .groupby("client")["hours_shr"].sum()
    )

    rows = []
    for client, meta in cm.iterrows():
        pms = meta["pms"]
        tickets0 = float(inv.loc[client, "tickets"]) if client in inv.index else 0.0
        inv_hours0 = float(inv.loc[client, "proc_hours_shr"]) if client in inv.index else 0.0
        for i, lbl in months:
            f = float(fac.loc[client, i]) if client in fac.index else 1.0
            a1h = float(ac1_hours.loc[client, f"M{i}"]) if client in ac1_hours.index else 0.0
            oh = float(other_roles_hours.loc[client, f"M{i}"]) if client in other_roles_hours.index else 0.0
            tickets_m = tickets0 * f
            inv_hours_m = min(inv_hours0 * f, a1h)          # can't exceed AC1 bucket
            ac1_other_m = max(0.0, a1h - inv_hours_m)

            oth_act = float(oth_actual.get(client, 0.0)) * f
            oth_act_inv = float(oth_actual_inv.get(client, 0.0)) * f
            row = {
                "client": client, "pod": meta["pod"], "pms": pms, "mrr": meta["mrr"],
                "month_idx": i, "month": lbl,
                "invoices_month": tickets_m,
                "invoices_day": tickets_m / p.working_days,
                "ac1_hours_current": a1h,
                "ac1_fte_hours_model": a1h / fte_div,
                "ac1_other_hours": ac1_other_m,
                "other_roles_hours": oh,
                "other_roles_fte": oh / fte_div,
                "other_roles_hours_today": oth_act,
                "other_roles_fte_today": oth_act / fte_div,
                "other_roles_fte_hybrid": (oth_act - oth_act_inv) / fte_div,
                "other_roles_fte_delta": -oth_act_inv / fte_div,
            }
            for touch, mode in SCENARIOS:
                rate = rate_for(core, touch, pms)
                aph = p.ap_hours(mode)
                inv_fte = tickets_m / (rate * aph * p.working_days * (1 - p.shrinkage)) if tickets_m > 0 else 0.0
                absorb = inv_fte * p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
                leftover = max(0.0, ac1_other_m - absorb)
                other_fte = leftover / fte_div
                key = f"{touch.split()[0]}-{mode.split()[0]}"
                row[f"ac1_inv_fte_{key}"] = inv_fte
                row[f"ac1_total_fte_{key}"] = inv_fte + other_fte
            rows.append(row)
    return pd.DataFrame(rows)


def scenario_summary(cs: pd.DataFrame) -> pd.DataFrame:
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in SCENARIOS]
    agg = {"ac1_fte_hours_model": "sum", "other_roles_fte": "sum", "invoices_month": "sum"}
    for k in keys:
        agg[f"ac1_total_fte_{k}"] = "sum"
        agg[f"ac1_inv_fte_{k}"] = "sum"
    out = cs.groupby(["month_idx", "month"]).agg(agg).reset_index().sort_values("month_idx")
    for k in keys:
        out[f"delta_{k}"] = out[f"ac1_total_fte_{k}"] - out["ac1_fte_hours_model"]
    return out


def client_role_ftes(core: dict, cs: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Long table: client x role x month — current hrs/FTEs (actual assignment),
    invoices handed to goals, and hybrid FTEs per scenario. AC1 rows receive the
    client's full invoice volume priced at the scenario goals."""
    months = core["months"]
    fte_div = FTE_HOURS_PER_DAY * p.working_days
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in SCENARIOS]
    et = core["emp_task"]

    base = et.groupby(["client", "role"])["hours_shr"].sum().rename("hours_base").reset_index()
    gi = et[et["is_invoice_proc"]].groupby(["client", "role"])
    base = base.merge(gi["hours_shr"].sum().rename("inv_hours_base"),
                      on=["client", "role"], how="left")
    base = base.merge(gi["tickets"].sum().rename("inv_tix_base"),
                      on=["client", "role"], how="left")
    base[["inv_hours_base", "inv_tix_base"]] = base[["inv_hours_base", "inv_tix_base"]].fillna(0.0)
    base = base.merge(core["factors"], left_on="client", right_index=True, how="left")

    frames = []
    for i, lbl in months:
        f = base[i].fillna(1.0)
        cur = base["hours_base"] * f
        invh = base["inv_hours_base"] * f
        invt = base["inv_tix_base"] * f
        df = pd.DataFrame({
            "client": base["client"], "role": base["role"],
            "month_idx": i, "month": lbl,
            "current_hrs": cur, "current_fte": cur / fte_div,
            "invoices_month_out": invt, "invoices_day_out": invt / p.working_days,
            "invoice_hrs_out": invh, "remaining_hrs": cur - invh,
        })
        df = df.merge(
            cs[cs["month_idx"] == i][["client"] + [f"ac1_inv_fte_{k}" for k in keys]],
            on="client", how="left")
        ac1 = df["role"] == "Accountant I"
        above = df["role"].isin(ABOVE_SR_ROLES)
        sr = df["role"] == "Sr. Accountant"
        # above-Sr non-invoice work lands on the client's Sr. Accountant row
        sr_add = df.loc[above].groupby("client")["remaining_hrs"].sum()
        sr_extra = df["client"].map(sr_add).fillna(0.0).where(sr, 0.0)
        eff_remaining = df["remaining_hrs"].where(~above, 0.0) + sr_extra
        for (touch, mode), k in zip(SCENARIOS, keys):
            hyb = eff_remaining / fte_div
            inv_fte = df[f"ac1_inv_fte_{k}"].fillna(0.0)
            absorb = inv_fte * p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
            leftover = (eff_remaining - absorb).clip(lower=0)
            df[f"hybrid_fte_{k}"] = np.where(ac1, inv_fte + leftover / fte_div, hyb)
            df[f"delta_fte_{k}"] = df[f"hybrid_fte_{k}"] - df["current_fte"]
        # clients whose above-Sr hours have no Sr row yet: create one to receive them
        missing = sr_add.index.difference(df.loc[sr, "client"])
        if len(missing):
            add = pd.DataFrame({
                "client": list(missing), "role": "Sr. Accountant",
                "month_idx": i, "month": lbl,
                "current_hrs": 0.0, "current_fte": 0.0,
                "invoices_month_out": 0.0, "invoices_day_out": 0.0,
                "invoice_hrs_out": 0.0, "remaining_hrs": 0.0,
            })
            for k in keys:
                add[f"hybrid_fte_{k}"] = sr_add.loc[list(missing)].values / fte_div
                add[f"delta_fte_{k}"] = add[f"hybrid_fte_{k}"]
            df = pd.concat([df, add], ignore_index=True)
        frames.append(df.drop(columns=[f"ac1_inv_fte_{k}" for k in keys], errors="ignore"))
    return pd.concat(frames, ignore_index=True)


def role_scenarios(core: dict, cs: pd.DataFrame, p: Params, hand_down: bool = True) -> pd.DataFrame:
    """FTEs per role per month: current hours model (actual assignment from vol)
    vs the 4 hybrid scenarios where invoice processing leaves every role and
    moves to AC1 under daily goals.

    Hours are anchored per month to the capacity model's total final hours so
    the role split adds up to the official projection.

    `hand_down=True` (default): Sr+ roles shed everything but Other/Sr-ideal
    work, like the rest of the hybrid. `hand_down=False`: Sr and above keep
    their current hours (minus invoices moved to AC1) — no shedding at all.
    """
    et = core["emp_task"]
    fac = core["factors"]
    months = core["months"]
    fte_div = FTE_HOURS_PER_DAY * p.working_days
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in SCENARIOS]

    # scenario-level AC1 invoice FTEs and absorption come from client math
    inv_fte_by_month = cs.groupby("month_idx")[[f"ac1_inv_fte_{k}" for k in keys]].sum()

    et = et.merge(fac, left_on="client", right_index=True, how="left")

    # Sr+ shed: non-invoice tasks Sr. Accountants and above should NOT do.
    # Srs keep Other-type tasks + Sr-ideal tasks; above-Sr roles keep nothing.
    # With hand_down=False, nothing sheds: Sr and above keep everything they
    # do today (minus invoices, already removed via is_invoice_proc below).
    keeps_sr = (et["type"] == "Other") | (et["ideal_role"] == "Sr. Accountant")
    if hand_down:
        shed_mask = (~et["is_invoice_proc"]) & (
            et["role"].isin(ABOVE_SR_ROLES)
            | ((et["role"] == "Sr. Accountant") & ~keeps_sr)
        )
    else:
        shed_mask = pd.Series(False, index=et.index)
    shed_dst = et.loc[shed_mask, "ideal_role"].where(
        et.loc[shed_mask, "ideal_role"].isin(PROD_ROLES + ["Sr. Accountant"]),
        "Sr. Accountant")  # unknown process/task combos fall to the Sr

    # total Ops Rhythm hours of the active Sr bench (from HC direct reports)
    sr_dr = core.get("sr_direct_reports", {})
    n_srs = len(core.get("sr_roster", []))
    ops_total = sum(
        ops_rhythm_hours(sr_dr.get(e, 0), p.working_days)
        for e in core["sr_roster"]["email"]
    ) if n_srs else 0.0

    rows = []
    for i, lbl in months:
        f = et[i].fillna(1.0)
        hours_m = et["hours_shr"] * f
        anchor = core["crd_totals"][i] / hours_m.sum() if hours_m.sum() > 0 else 1.0
        by_role = hours_m.groupby(et["role"]).sum() * anchor
        inv_by_role = hours_m[et["is_invoice_proc"]].groupby(et.loc[et["is_invoice_proc"], "role"]).sum() * anchor

        tix_m = et["tickets"].fillna(0) * f
        inv_tix_by_role = tix_m[et["is_invoice_proc"]].groupby(
            et.loc[et["is_invoice_proc"], "role"]).sum()

        shed_h = hours_m[shed_mask]
        shed_out_by_src = shed_h.groupby(et.loc[shed_mask, "role"]).sum() * anchor
        shed_tix_by_src = tix_m[shed_mask].groupby(et.loc[shed_mask, "role"]).sum()
        recv_by_dst = shed_h.groupby(shed_dst).sum() * anchor

        for role in sorted(by_role.index):
            h_cur = float(by_role.get(role, 0.0))
            h_inv = float(inv_by_role.get(role, 0.0))
            shed_out = float(shed_out_by_src.get(role, 0.0))
            recv = float(recv_by_dst.get(role, 0.0))
            if role in ABOVE_SR_ROLES:
                # they keep no ticket work when they hand it all down; with
                # hand_down=False they keep today's hours minus invoices (n/a)
                remaining = (h_cur - h_inv) if not hand_down else 0.0
            elif role == "Sr. Accountant":
                # kept (Other + Sr-ideal) + Sr-destined work shed by above-Sr
                remaining = (h_cur - h_inv - shed_out) + recv
            else:
                remaining = (h_cur - h_inv) + recv
            ops_role = ops_total if role == "Sr. Accountant" else 0.0
            row = {
                "month_idx": i, "month": lbl, "role": role,
                "current_hrs": h_cur,
                "current_fte": h_cur / fte_div,
                "invoice_hrs_transferred": h_inv,
                "invoice_tix_transferred": float(inv_tix_by_role.get(role, 0.0)),
                "sr_hrs_transferred": shed_out,
                "sr_tix_transferred": float(shed_tix_by_src.get(role, 0.0)),
                "sr_hrs_received": recv,
                "ops_rhythm_hrs": ops_role,
                "hybrid_hour_workload": remaining,
            }
            for (touch, mode), k in zip(SCENARIOS, keys):
                if role == "Accountant I":
                    # people dedicated to invoices under the shift structure
                    inv_people = float(inv_fte_by_month.loc[i, f"ac1_inv_fte_{k}"])
                    # invoice workload in capacity hours (goal pace, shrinkage in)
                    new_inv_hrs = inv_people * p.ap_hours(mode) * p.working_days
                    # the rest of those people's day is spare capacity, not less
                    # demand: reported separately so demand stays pure hours
                    spare = inv_people * p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
                    row[f"inv_people_{k}"] = inv_people
                    row[f"spare_inv_hrs_{k}"] = spare
                    row[f"new_inv_hrs_{k}"] = new_inv_hrs
                    row[f"hybrid_hrs_{k}"] = remaining + new_inv_hrs
                    # single convention: capacity hours / (7.5h x working days)
                    row[f"hybrid_fte_{k}"] = (remaining + new_inv_hrs) / fte_div
                else:
                    # Sr requirement embeds their Ops Rhythm (management time)
                    row[f"hybrid_fte_{k}"] = (remaining + ops_role) / fte_div
                    row[f"new_inv_hrs_{k}"] = 0.0
                    row[f"inv_people_{k}"] = 0.0
                    row[f"spare_inv_hrs_{k}"] = 0.0
                    row[f"hybrid_hrs_{k}"] = remaining + ops_role
            rows.append(row)
    out = pd.DataFrame(rows)
    for k in keys:
        out[f"delta_{k}"] = out[f"hybrid_fte_{k}"] - out["current_fte"]
    return out


def employee_task_detail(core: dict, cs: pd.DataFrame, p: Params, touch: str, mode: str,
                         assign_month_idx: int, hand_down: bool = True):
    """Per-person work handbook: pod x employee x client x type x subtype x activity
    with volume, AHT and hours for every projected month.

    Returns (current_df, hybrid_df). In the hybrid view, invoice-processing rows
    are re-assigned to AC1s using the invoice assignment of `assign_month_idx`
    (shares held constant across months; volumes still scale month by month).

    `hand_down=True` (default): Sr+ roles shed everything but Other/Sr-ideal
    work down to its ideal role (today's hybrid behavior).
    `hand_down=False`: Sr and above keep their base-month tasks as-is; only
    the invoice block moves to AC1.
    """
    et = core["emp_task"].merge(core["factors"], left_on="client", right_index=True, how="left")
    months = core["months"]

    def month_cols(df):
        out = df.copy()
        for i, lbl in months:
            f = out[i].fillna(1.0)
            out[f"Vol {lbl}"] = (out["tickets"].fillna(0) * f).round(1)
            # productive hours (raw) — comparable to a person's monthly capacity
            out[f"Hrs {lbl}"] = (out["hours"].fillna(0) * f).round(1)
        if "uplift" not in out.columns:
            out["uplift"] = 1.0
        out["uplift"] = out["uplift"].fillna(1.0).round(3)
        keep = ["pod", "email", "role", "ideal_role", "client", "type", "subtype", "pms",
                "activity", "aht_min", "uplift"] + [c for c in out.columns if str(c).startswith(("Vol ", "Hrs "))]
        return out[keep].sort_values(["pod", "email", "client", "type", "subtype"])

    # current view: today's assignment, but new-client (UNASSIGNED) volume is
    # distributed to today's staff at today's pace — nothing else moves
    current, cur_moves, cur_njs = rebalance_hour_tasks(
        month_cols(et), core, p, assign_month_idx, only_unassigned=True)
    current = current.sort_values(["pod", "email", "client", "type", "subtype"])

    # ---- hybrid: move invoice processing to the assigned AC1s. Sr+ roles     #
    # shed everything that isn't theirs (Other / Sr-ideal) inside the          #
    # rebalancer (sr_shed=True) — forced down to each task's ideal role.       #
    assign, _, _ = assign_invoices(core, cs, p, touch, mode, assign_month_idx)
    keep_rows = et[~et["is_invoice_proc"]].copy()
    hybrid_parts = [month_cols(keep_rows)]

    if not assign.empty:
        inv_base = et[et["is_invoice_proc"]]
        cli_inv = inv_base.groupby("client").agg(
            tickets=("tickets", "sum"), hours=("hours", "sum"))
        cli_inv["aht_min"] = np.where(cli_inv["tickets"] > 0,
                                      cli_inv["hours"] * 60 / cli_inv["tickets"], np.nan)
        cli_day = cs[cs["month_idx"] == assign_month_idx].set_index("client")["invoices_day"]

        a = assign.copy()
        a["share"] = a.apply(
            lambda r: r["invoices_day"] / cli_day.get(r["client"], np.nan)
            if cli_day.get(r["client"], 0) > 0 else 0.0, axis=1)
        a = a.merge(cli_inv[["tickets"]], left_on="client", right_index=True, how="left")
        a = a.merge(core["factors"], left_on="client", right_index=True, how="left")
        a["role"] = "Accountant I"
        a["ideal_role"] = "Accountant I"
        a["type"] = "AP"
        a["subtype"] = "Invoices (goal-based)"
        a["activity"] = "Processing"
        a["tickets"] = a["tickets"].fillna(0) * a["share"]
        # hours priced at the person's goal pace (not today's team pace), so a
        # person's total can never exceed their capacity
        aph = p.ap_hours(mode)
        a["hours"] = np.where(a["goal_day"] > 0,
                              a["tickets"] / a["goal_day"] * aph, 0.0)
        a["aht_min"] = np.where(a["goal_day"] > 0, 60.0 * aph / a["goal_day"], np.nan)
        # goals carry their own shrinkage: that is the uplift of these rows
        a["uplift"] = 1.0 / (1.0 - p.shrinkage)
        hybrid_parts.append(month_cols(a))

    hybrid = pd.concat(hybrid_parts, ignore_index=True)
    hybrid, moves, nj_roster = rebalance_hour_tasks(hybrid, core, p, assign_month_idx,
                                                    sr_shed=hand_down)
    # surplus consolidation: empty the lightest people where the pod allows it
    hybrid, freed, free_moves = consolidate_surplus(hybrid, core, p, assign_month_idx)
    if len(free_moves):
        moves = pd.concat([moves, free_moves], ignore_index=True)
    hybrid = hybrid.sort_values(["pod", "email", "client", "type", "subtype"])
    return current, hybrid, moves, nj_roster, cur_moves, cur_njs, freed


def rebalance_hour_tasks(hybrid: pd.DataFrame, core: dict, p: Params, month_idx: int,
                         only_unassigned: bool = False, sr_shed: bool = False):
    """Shed hour-based tasks from people over their monthly capacity.

    Receivers: same POD peers eligible by the task's ideal role (same-client
    continuity first). Whatever doesn't fit goes to virtual New Joiners
    ('NJ <Pod> <Role> #n'). Whole task rows move (all months follow the row).
    Invoice-goal rows never move here.

    With sr_shed=True (hybrid view): Sr. Accountants keep ONLY their Other-type
    tasks and tasks whose ideal role is Sr; everything else they do is forced
    down to its ideal role. Roles above Sr shed everything (ideal role, with
    above-Sr/unknown ideals falling to Sr). Sr capacity = 7.5h x wd minus their
    personal Ops Rhythm (35 + 1.5 x direct reports, scaled wd/20).
    """
    lbl = dict(core["months"])[month_idx]
    hr_col = f"Hrs {lbl}"
    wd = p.working_days
    wd_scale = wd / core["wd_export"]
    emp = core["employees"]
    cap_by_email = (emp.set_index("email")[f"cap_M{month_idx}"] * wd_scale).to_dict()
    role_cap = {r: float(v) * wd_scale for r, v in core["role_cap_m1"].items()}
    sr_dr = core.get("sr_direct_reports", {})

    df = hybrid.reset_index(drop=True).copy()
    df["reassigned_from"] = ""
    movable = df["subtype"] != "Invoices (goal-based)"
    if not sr_shed:
        movable &= ~df["role"].isin(ABOVE_SR_ROLES)  # current view: they stay put
    # Sr+ rows that must leave their owner (hybrid only)
    force = pd.Series(False, index=df.index)
    if sr_shed:
        keeps_sr = (df["type"] == "Other") | (df["ideal_role"] == "Sr. Accountant")
        force = movable & (
            df["role"].isin(ABOVE_SR_ROLES)
            | ((df["role"] == "Sr. Accountant") & ~keeps_sr)
        )
    # UNASSIGNED (new-client) and forced Sr+ rows are sized at steady state
    # (max month) so zero-in-this-month rows still get an owner
    all_hr_cols = [c for c in df.columns if str(c).startswith("Hrs ")]
    unassigned_mask = df["email"].astype(str).str.startswith("UNASSIGNED")
    special = unassigned_mask | force
    df["_hr_eval"] = np.where(special, df[all_hr_cols].max(axis=1), df[hr_col])
    totals = df.groupby("email")["_hr_eval"].sum().to_dict()

    def cap_of(email, role):
        if str(email).startswith("UNASSIGNED"):
            return 0.0  # new-client work has no owner yet: it must all move
        if sr_shed and role in ABOVE_SR_ROLES:
            return 0.0  # above-Sr roles carry no ticket work in the hybrid
        if role == "Sr. Accountant":
            dr = sr_dr.get(str(email).strip().lower(), 0)
            return max(0.0, FTE_HOURS_PER_DAY * wd - ops_rhythm_hours(dr, wd))
        c = cap_by_email.get(email)
        if c is None or pd.isna(c):
            c = role_cap.get(role, 130.0)
        return float(c)

    def nj_cap(role):
        if role == "Sr. Accountant":
            return max(0.0, FTE_HOURS_PER_DAY * wd - ops_rhythm_hours(0, wd))
        return role_cap.get(role, 130.0)

    # eligibility is decided PER TASK by its ideal role (Ideal sheet): the task
    # can go to that role or higher, up to GA II ('Any' = anyone). Sr-required
    # tasks only to Srs. Never below the ideal role — an AC1 must not do MEC.
    HIER = {"Accountant I": 0, "Accountant II": 1,
            "General Accountant": 2, "General Accountant II": 3}

    def eligible(required_role, cand_role):
        """Sr. Accountants are supervisors: escalation never goes above GA II.

        A task goes to its ideal role or one level up, up to GA II. Only tasks
        whose ideal role IS Sr (or above) land on a Sr.
        """
        if required_role == "Any" or pd.isna(required_role):
            return cand_role in HIER          # never a Sr for unclassified work
        if required_role in HIER:
            return cand_role in HIER and HIER[cand_role] >= HIER[required_role]
        return cand_role == required_role

    el_roles = core["employees"].drop_duplicates("email").set_index("email")["role"].to_dict()

    moves, nj_counter = [], {}
    for pod, g in df[movable].groupby("pod"):
        role_of = g.drop_duplicates("email").set_index("email")["role"].to_dict()
        role_of.update({e: r for e, r in el_roles.items() if e in role_of})
        emails = list(role_of)
        caps = {e: cap_of(e, role_of[e]) for e in emails}
        slack = {e: caps[e] - totals.get(e, 0.0) for e in emails}
        njs = []

        def move_row(idx, row, donor, hrs):
            req = row.get("ideal_role", "Any")
            if pd.isna(req):
                req = "Any"
            cands = [e for e in emails
                     if e != donor and slack.get(e, 0) >= hrs
                     and not str(e).startswith("UNASSIGNED")
                     and eligible(req, role_of[e])]
            target = None
            if cands:
                # fill the ideal role first and only escalate one level at a
                # time (AC1 -> AC2 -> GA -> GA II); prefer same-client continuity
                same_cli = {e for e in cands
                            if ((df["email"] == e) & (df["client"] == row["client"])).any()}
                cands.sort(key=lambda e: (HIER.get(role_of[e], 99), e not in same_cli, -slack[e]))
                target = cands[0]
            else:
                nj_role = req if (req in HIER or req == "Sr. Accountant") else "Accountant I"
                target = next((nj for nj in njs
                               if slack[nj] >= hrs and role_of[nj] == nj_role), None)
                if target is None:
                    n = nj_counter.get((pod, nj_role), 0) + 1
                    nj_counter[(pod, nj_role)] = n
                    target = f"NJ {pod} {nj_role} #{n}"
                    caps[target] = nj_cap(nj_role)
                    slack[target] = caps[target]
                    totals[target] = 0.0
                    role_of[target] = nj_role
                    njs.append(target)
            df.at[idx, "reassigned_from"] = donor
            df.at[idx, "email"] = target
            df.at[idx, "role"] = role_of[target]
            totals[donor] -= hrs
            totals[target] = totals.get(target, 0.0) + hrs
            slack[donor] += hrs
            slack[target] -= hrs
            moves.append({"pod": pod, "from": donor, "from_role": role_of.get(donor, ""),
                          "to": target, "to_role": role_of[target], "required_role": req,
                          "client": row["client"], "type": row["type"],
                          "subtype": row["subtype"], "activity": row["activity"],
                          "hours_month": round(hrs, 1)})

        # ---- forced Sr+ shed first: these rows leave regardless of slack ---- #
        if sr_shed:
            f_idx = df.index[force & (df["pod"] == pod)]
            for idx in df.loc[f_idx].sort_values("_hr_eval", ascending=False).index:
                row = df.loc[idx]
                donor = row["email"]
                if donor not in role_of:
                    role_of[donor] = row["role"]
                    caps[donor] = cap_of(donor, row["role"])
                    slack[donor] = caps[donor] - totals.get(donor, 0.0)
                    emails.append(donor)
                move_row(idx, row, donor, float(row["_hr_eval"]))

        donors = sorted(
            [e for e in emails if slack[e] < -1.0
             and (not only_unassigned or str(e).startswith("UNASSIGNED"))],
            key=lambda e: slack[e])

        def shed_priority(donor):
            """What an over-capacity person lets go first.

            Everyone keeps their base-month work unless they exceed their hours.
            Then they release: (1) tasks of their OWN role — a peer can take
            them, (2) tasks of HIGHER roles they were covering — those go back
            up, (3) tasks of lower roles, last resort.
            """
            d_rank = HIER.get(role_of.get(donor, ""), 99)

            def rank(row):
                req = row.get("ideal_role", "Any")
                r = HIER.get(req, 99) if req in HIER else 99
                if r == d_rank:
                    return 0            # own role
                if r > d_rank:
                    return 1            # covering a higher role
                return 2                # doing lower-role work
            return rank

        for donor in donors:
            # unassigned (new-client) buckets must be emptied completely
            tol = 0.01 if str(donor).startswith("UNASSIGNED") else 1.0
            rank_of = shed_priority(donor)
            rows = df[movable & (df["email"] == donor)].copy()
            rows["_pri"] = rows.apply(rank_of, axis=1)
            # pass 1: by priority, largest row that still fits the overload
            for idx, row in rows.sort_values(["_pri", "_hr_eval"],
                                             ascending=[True, False]).iterrows():
                overload = -slack[donor]
                if overload <= tol:
                    break
                hrs = float(row["_hr_eval"])
                if hrs <= 0 or hrs > overload + 5.0:
                    continue
                move_row(idx, row, donor, hrs)
            # pass 2: still over -> smallest rows, same priority order.
            # UNASSIGNED buckets move every remaining row (even zero-hour ones)
            donor_unassigned = str(donor).startswith("UNASSIGNED")
            if donor_unassigned or -slack[donor] > tol:
                mask2 = movable & (df["email"] == donor)
                if not donor_unassigned:
                    mask2 &= df["_hr_eval"] > 0
                rows2 = df[mask2].copy()
                rows2["_pri"] = rows2.apply(rank_of, axis=1)
                for idx, row in rows2.sort_values(["_pri", "_hr_eval"]).iterrows():
                    if not donor_unassigned and -slack[donor] <= tol:
                        break
                    move_row(idx, row, donor, float(row["_hr_eval"]))

    df = df.drop(columns=["_hr_eval"])
    nj_roster = pd.DataFrame(
        [{"pod": k[0], "role": k[1], "nj_count": v} for k, v in sorted(nj_counter.items())])
    return df, pd.DataFrame(moves), nj_roster


def consolidate_surplus(df: pd.DataFrame, core: dict, p: Params, month_idx: int):
    """Where a POD has surplus, empty the lightest people to free them up.

    A person can be freed only if every task they hold fits into colleagues of
    the same POD who are eligible for that task (ideal role or one level up,
    never a Sr) and still have room. Invoice-goal rows can move to another AC1
    with free capacity. Returns (df, freed df, moves df).
    """
    lbl = dict(core["months"])[month_idx]
    hr_col = f"Hrs {lbl}"
    wd_scale = p.working_days / core["wd_export"]
    emp = core["employees"]
    cap_by_email = (emp.set_index("email")[f"cap_M{month_idx}"] * wd_scale).to_dict()
    role_cap = {r: float(v) * wd_scale for r, v in core["role_cap_m1"].items()}
    sr_dr = core.get("sr_direct_reports", {})
    HIER = {"Accountant I": 0, "Accountant II": 1,
            "General Accountant": 2, "General Accountant II": 3}

    d = df.reset_index(drop=True).copy()
    load = d.groupby("email")[hr_col].sum().to_dict()
    roles = d.drop_duplicates("email").set_index("email")["role"].to_dict()
    el_roles = emp.drop_duplicates("email").set_index("email")["role"].to_dict()
    roles.update({e: r for e, r in el_roles.items() if e in roles})

    def cap_of(e, role):
        if str(e).startswith(("NJ ", "UNASSIGNED")):
            return role_cap.get(role, 130.0)
        if role == "Sr. Accountant":
            return max(0.0, FTE_HOURS_PER_DAY * p.working_days
                       - ops_rhythm_hours(sr_dr.get(str(e).strip().lower(), 0), p.working_days))
        c = cap_by_email.get(e)
        return float(c) if c is not None and not pd.isna(c) else role_cap.get(role, 130.0)

    # how many people each pod x role can really give up: its surplus in the
    # capacity convention (HC on payroll - required). Never free more than that.
    hrs_all = [c for c in d.columns if str(c).startswith("Hrs ")]
    req_pr = required_hc(d, hrs_all, p, by=["pod", "role"],
                         ops_by_pod_map=ops_by_pod(core, p)).set_index(["pod", "role"])
    hc_by_pod_role = core.get("hc_pod_role_by_month", {}).get(month_idx, core["hc_pod_role"])
    quota = {}
    for (pod_k, role_k), r in req_pr.iterrows():
        hc = hc_by_pod_role.get((pod_k, role_k), 0)
        quota[(pod_k, role_k)] = int(max(0, math.floor(hc - float(r[hr_col]))))

    freed, moves = [], []
    for pod, g in d.groupby("pod"):
        people = [e for e in g["email"].unique() if not str(e).startswith(("NJ ", "UNASSIGNED"))]
        slack = {e: cap_of(e, roles.get(e, "")) - load.get(e, 0.0) for e in people}
        used = {}
        # try the lightest first: they are the cheapest to empty
        for cand in sorted(people, key=lambda e: load.get(e, 0.0)):
            if load.get(cand, 0.0) <= 0:
                continue
            c_role0 = roles.get(cand, "")
            if used.get(c_role0, 0) >= quota.get((pod, c_role0), 0):
                continue        # this role has no surplus left in this pod
            rows = d[(d["email"] == cand) & (d[hr_col] > 0)]
            if rows.empty:
                continue
            c_role = roles.get(cand, "")
            plan, tmp_slack = [], dict(slack)
            ok = True
            for idx, row in rows.sort_values(hr_col, ascending=False).iterrows():
                hrs = float(row[hr_col])
                req = row.get("ideal_role", "Any")
                is_inv = row["subtype"] == "Invoices (goal-based)"
                pool = []
                for e in people:
                    if e == cand or tmp_slack.get(e, 0) < hrs:
                        continue
                    r_e = roles.get(e, "")
                    if is_inv:
                        if r_e == "Accountant I":
                            pool.append(e)
                    elif req == "Any" or pd.isna(req):
                        if r_e in HIER:
                            pool.append(e)
                    elif req in HIER:
                        if r_e in HIER and HIER[r_e] >= HIER[req]:
                            pool.append(e)
                    elif r_e == req:
                        pool.append(e)
                if not pool:
                    ok = False
                    break
                pool.sort(key=lambda e: (HIER.get(roles.get(e, ""), 99), -tmp_slack[e]))
                tgt = pool[0]
                tmp_slack[tgt] -= hrs
                plan.append((idx, tgt, hrs, row))
            if not ok or not plan:
                continue
            # commit
            receivers = {}
            for idx, tgt, hrs, row in plan:
                d.at[idx, "reassigned_from"] = cand
                d.at[idx, "email"] = tgt
                d.at[idx, "role"] = roles.get(tgt, d.at[idx, "role"])
                receivers[tgt] = receivers.get(tgt, 0.0) + hrs
                moves.append({"pod": pod, "from": cand, "from_role": c_role, "to": tgt,
                              "to_role": roles.get(tgt, ""), "client": row["client"],
                              "type": row["type"], "subtype": row["subtype"],
                              "hours_month": round(hrs, 1), "reason": "free up a person"})
            slack = tmp_slack
            used[c_role] = used.get(c_role, 0) + 1
            released = sum(receivers.values())
            load[cand] = 0.0
            for e, h in receivers.items():
                load[e] = load.get(e, 0.0) + h
            freed.append({
                "pod": pod, "employee": cand, "role": c_role,
                "hours_released": round(released, 1),
                "tasks_moved": len(plan),
                "receivers": ", ".join(f"{e} (+{h:.0f}h)" for e, h in
                                       sorted(receivers.items(), key=lambda x: -x[1])[:4]),
                "why": ("their whole workload fits in colleagues of the same POD with room — "
                        "candidate for relocation, new clients or a different role"),
            })
    return d, pd.DataFrame(freed), pd.DataFrame(moves)


def sr_status(room_hrs: float, cap_hrs: float) -> str:
    if room_hrs > 0.07 * cap_hrs:
        return "🟢 Available"
    if room_hrs < -0.07 * cap_hrs:
        return "🔴 Overloaded"
    return "✅ On Track"


def span_status(n: int, p: Params) -> str:
    """Direct-report span vs the capacity model band (7-9 = ✅).

    Between the band and the stretch limit the Sr is 'stretched': allowed only
    while their available hours cover the extra ops rhythm.
    """
    if n < p.sr_span_min:
        return f"⬇️ below band ({p.sr_span_min}-{p.sr_span_max})"
    if n <= p.sr_span_max:
        return "✅ in band"
    if n <= p.sr_span_stretch:
        return f"🟡 stretched (≤{p.sr_span_stretch}, hours allow)"
    return f"⬆️ over the {p.sr_span_stretch} limit"


def sr_detail(core: dict, p: Params, month_idx: int, keep_all: bool = False) -> pd.DataFrame:
    """Per Sr. Accountant: who reports to them (count and breakdown by role),
    Ops Rhythm, the tasks they keep, room left and status.

    Capacity = 7.5h x working days. Load = Ops Rhythm (35 + 1.5 x direct
    reports, scaled wd/20) + kept tasks. With keep_all=True (hours-only model,
    no Sr+ shed) the Sr keeps every task they do today.
    """
    wd = p.working_days
    cap_hrs = FTE_HOURS_PER_DAY * wd
    et = core["emp_task"]
    kept = et[(et["role"] == "Sr. Accountant") & (~et["is_invoice_proc"])]
    if not keep_all:
        kept = kept[(kept["type"] == "Other") | (kept["ideal_role"] == "Sr. Accountant")]
    kept = kept.merge(core["factors"][[month_idx]].rename(columns={month_idx: "f"}),
                      left_on="client", right_index=True, how="left")
    load = (kept["hours"].fillna(0) * kept["f"].fillna(1.0)).groupby(
        kept["email"].astype(str).str.strip().str.lower()).sum()

    people = core["hc_people"]
    cm = core["client_master"]
    cml = cm.assign(srl=cm["sr"].astype(str).str.strip().str.lower())

    rows = []
    for _, s in core["sr_roster"].iterrows():
        rp = people[people["manager"] == s["email"]]
        by_role = rp["role"].value_counts().to_dict()
        ops = ops_rhythm_hours(len(rp), wd)
        ld = float(load.get(s["email"], 0.0))
        cl = cml[cml["srl"] == s["email"]]
        room = cap_hrs - ops - ld
        rows.append({
            "pod": s["pod"], "sr": s["email"],
            "direct_reports": len(rp),
            **{f"rep_{r.replace('Accountant ', 'AC').replace('General AC', 'GA').replace('General Accountant', 'GA')}":
               int(by_role.get(r, 0)) for r in PROD_ROLES},
            "rep_other_roles": int(len(rp) - sum(by_role.get(r, 0) for r in PROD_ROLES)),
            "ops_rhythm_hrs": round(ops, 1),
            "kept_task_hrs": round(ld, 1),
            "total_load_hrs": round(ops + ld, 1),
            "capacity_hrs": round(cap_hrs, 1),
            "room_hrs": round(room, 1),
            "status": sr_status(room, cap_hrs),
            "span_status": span_status(len(rp), p),
            "clients_assigned": int(len(cl)),
            "assigned_mrr": round(float(cl["mrr"].sum()), 0),
            "clients_list": ", ".join(sorted(cl["client"])),
            "reports_list": ", ".join(sorted(rp["email"])),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["pod", "room_hrs"], ascending=[True, False]).reset_index(drop=True)


def sr_reorg(core: dict, p: Params, month_idx: int, keep_all: bool = False):
    """Reorganize reporting lines: every AC1/AC2/GA/GA II reports to a Sr.

    Placement order: (1) keep the current Sr while they fit, (2) fill the Srs
    below the target band (7-9), (3) stretch Srs that still have free hours up
    to the stretch limit (15 reports), (4) only then propose an extra Sr.
    Every Sr is bounded by hours too: 7.5h x wd >= Ops Rhythm (35 + 1.5 x
    reports) + the tasks they keep.

    Returns (per-employee suggestions, per-Sr result, extra Srs needed).
    """
    wd = p.working_days
    cap_hrs = FTE_HOURS_PER_DAY * wd
    fixed = 35.0 * (wd / 20.0)          # baseline admin hours
    cost = 1.5 * (wd / 20.0)            # hours per direct report
    det = sr_detail(core, p, month_idx, keep_all=keep_all).set_index("sr")
    people = core["hc_people"]
    below = people[people["role"].isin(PROD_ROLES)]
    sr_by_pod = {}
    for _, s in core["sr_roster"].iterrows():
        sr_by_pod.setdefault(s["pod"], []).append(s["email"])
    role_of = people.set_index("email")["role"].to_dict()

    def slots_for(kept_hrs, span_cap):
        """Reports the Sr can hold: limited by free hours and by the span cap."""
        by_hours = int(max(0, (cap_hrs - fixed - kept_hrs) // cost))
        return min(by_hours, span_cap)

    # ---- who works with which client, and the Sr-level hours per client ---- #
    et = core["emp_task"].merge(core["factors"][[month_idx]].rename(columns={month_idx: "f"}),
                                left_on="client", right_index=True, how="left")
    et["hrs_m"] = et["hours"].fillna(0) * et["f"].fillna(1.0)
    et["email_l"] = et["email"].astype(str).str.strip().str.lower()
    emp_cli = et[~et["is_invoice_proc"] | et["is_invoice_proc"]].groupby(
        ["email_l", "client"])["hrs_m"].sum()
    emp_clients = {}
    for (em, cl), h in emp_cli.items():
        emp_clients.setdefault(em, {})[cl] = float(h)
    # Sr-level work of each client (what a Sr keeps under the hybrid)
    sr_work = et[(et["role"] == "Sr. Accountant") & (~et["is_invoice_proc"])
                 & ((et["type"] == "Other") | (et["ideal_role"] == "Sr. Accountant"))]
    kept_by_client = sr_work.groupby("client")["hrs_m"].sum().to_dict()

    cm = core["client_master"]
    cml = cm.assign(srl=cm["sr"].astype(str).str.strip().str.lower())
    owner_of = dict(zip(cml["client"], cml["srl"]))
    clients_of = {}
    for c, s in owner_of.items():
        clients_of.setdefault(s, set()).add(c)

    assign_rows, state, extra = [], {}, []
    for pod, grp in below.groupby("pod"):
        pod_srs = list(sr_by_pod.get(pod, []))
        for e in pod_srs:
            kept = float(det.loc[e, "kept_task_hrs"]) if e in det.index else 0.0
            state[e] = {"pod": pod, "kept": kept,
                        "slots": slots_for(kept, p.sr_span_max),
                        "slots_stretch": slots_for(kept, p.sr_span_stretch),
                        "assigned": [], "before": int(det.loc[e, "direct_reports"])
                        if e in det.index else 0, "is_new": False,
                        "clients": set(clients_of.get(e, set()))}

        def free(e):
            return state[e]["slots"] - len(state[e]["assigned"])

        def free_stretch(e):
            return state[e]["slots_stretch"] - len(state[e]["assigned"])

        def overlap(emp_email, sr):
            """Hours the employee works on clients owned by that Sr."""
            mine = emp_clients.get(emp_email, {})
            return sum(h for c, h in mine.items() if c in state[sr]["clients"])

        # 1) keep current pairs that already report to a Sr of this pod and fit
        #    (up to the stretch limit — no need to move people if their Sr has
        #    the hours to manage them)
        pending = []
        for _, emp in grp.iterrows():
            m = emp["manager"]
            if m in state and state[m]["pod"] == pod and free_stretch(m) > 0:
                state[m]["assigned"].append(emp["email"])
                assign_rows.append({
                    "pod": pod, "employee": emp["email"], "role": emp["role"],
                    "current_manager": emp["manager"] or "(none)",
                    "current_manager_role": role_of.get(emp["manager"], "—"),
                    "suggested_sr": m, "action": "✅ keep",
                    "shared_client_hrs": round(overlap(emp["email"], m), 1)})
            else:
                pending.append(emp)

        # 2) place the rest: same client book first, then the emptiest Sr
        #    (band first, then stretch, then a new Sr)
        for emp in pending:
            band = [e for e in pod_srs if free(e) > 0]
            stretch = [e for e in pod_srs if free_stretch(e) > 0]
            pool = band or stretch
            tgt = None
            if pool:
                pool = sorted(pool, key=lambda e: (-overlap(emp["email"], e),
                                                   len(state[e]["assigned"])))
                tgt = pool[0]
                ov = overlap(emp["email"], tgt)
                was_sr = emp["manager"] in state
                base = ("🔁 move (their Sr is at the span/hours limit)" if was_sr
                        else "➕ assign to a Sr (reports to a non-Sr today)")
                action = base + (" — shares their client book" if ov > 0 else "")
                if not band:
                    action += " · stretched Sr"
            else:
                nn = sum(1 for e in pod_srs if state[e]["is_new"]) + 1
                tgt = f"⚠️ NEW Sr {pod} #{nn}"
                pod_srs.append(tgt)
                state[tgt] = {"pod": pod, "kept": 0.0,
                              "slots": slots_for(0.0, p.sr_span_max),
                              "slots_stretch": slots_for(0.0, p.sr_span_stretch),
                              "assigned": [], "before": 0, "is_new": True,
                              "clients": set()}
                extra.append({"pod": pod, "new_sr": tgt,
                              "reports_it_can_hold": state[tgt]["slots_stretch"]})
                action = "🆕 needs a NEW Sr (pod bench full)"
            state[tgt]["assigned"].append(emp["email"])
            assign_rows.append({
                "pod": pod, "employee": emp["email"], "role": emp["role"],
                "current_manager": emp["manager"] or "(none)",
                "current_manager_role": role_of.get(emp["manager"], "—"),
                "suggested_sr": tgt, "action": action,
                "shared_client_hrs": round(overlap(emp["email"], tgt), 1)})

    # ---- 3) client ownership follows the team ----------------------------- #
    # For each client, the Sr whose reports do most of the work becomes the
    # proposed owner; the client's Sr-level hours move with it when the
    # receiving Sr can absorb them.
    sr_of_emp = {r["employee"]: r["suggested_sr"] for r in assign_rows}
    cli_moves = []
    load_now = {e: s["kept"] for e, s in state.items()}
    for client, cur_owner in owner_of.items():
        pod_c = cm.loc[cm["client"] == client, "pod"]
        pod_c = pod_c.iloc[0] if len(pod_c) else None
        by_sr = {}
        for em, mine in emp_clients.items():
            h = mine.get(client, 0.0)
            if h <= 0:
                continue
            sr = sr_of_emp.get(em)
            if sr and state.get(sr, {}).get("pod") == pod_c:
                by_sr[sr] = by_sr.get(sr, 0.0) + h
        if not by_sr:
            continue
        team_sr = max(by_sr, key=by_sr.get)
        if team_sr == cur_owner:
            continue
        hrs = float(kept_by_client.get(client, 0.0))
        room_recv = cap_hrs - ops_rhythm_hours(len(state[team_sr]["assigned"]), wd) - load_now.get(team_sr, 0.0)
        if hrs > 0 and room_recv < hrs:
            cli_moves.append({
                "pod": pod_c, "client": client, "current_sr": cur_owner,
                "suggested_sr": cur_owner, "sr_hrs_moved": 0.0,
                "team_hrs_on_client": round(by_sr[team_sr], 1),
                "note": f"⚠️ stays — {team_sr} has no hours to absorb it"})
            continue
        load_now[team_sr] = load_now.get(team_sr, 0.0) + hrs
        if cur_owner in load_now:
            load_now[cur_owner] = max(0.0, load_now[cur_owner] - hrs)
        state[team_sr]["clients"].add(client)
        if cur_owner in state:
            state[cur_owner]["clients"].discard(client)
        cli_moves.append({
            "pod": pod_c, "client": client, "current_sr": cur_owner or "(pending)",
            "suggested_sr": team_sr, "sr_hrs_moved": round(hrs, 1),
            "team_hrs_on_client": round(by_sr[team_sr], 1),
            "note": "team majority works this client"})

    after_rows = []
    for e, s in state.items():
        n = len(s["assigned"])
        ops = ops_rhythm_hours(n, wd)
        kept_after = load_now.get(e, s["kept"])
        room = cap_hrs - ops - kept_after
        cl_after = sorted(s["clients"])
        after_rows.append({
            "pod": s["pod"], "sr": e, "is_new_sr": s["is_new"],
            "reports_before": s["before"], "reports_after": n,
            "delta_reports": n - s["before"],
            "clients_before": len(clients_of.get(e, set())),
            "clients_after": len(cl_after),
            "ops_rhythm_after": round(ops, 1),
            "kept_task_hrs_before": round(s["kept"], 1),
            "kept_task_hrs_after": round(kept_after, 1),
            "total_load_hrs": round(ops + kept_after, 1),
            "room_after_hrs": round(room, 1), "max_reports": s["slots_stretch"],
            "status_after": sr_status(room, cap_hrs),
            "span_after": span_status(n, p),
            "clients_after_list": ", ".join(cl_after),
        })
    after = pd.DataFrame(after_rows).sort_values(["pod", "room_after_hrs"],
                                                 ascending=[True, False]).reset_index(drop=True)
    return (pd.DataFrame(assign_rows), after, pd.DataFrame(extra),
            pd.DataFrame(cli_moves))


# --------------------------------------------------------------------------- #
# Employee transition (per scenario + month)                                  #
# --------------------------------------------------------------------------- #
def assign_invoices(core: dict, cs: pd.DataFrame, p: Params, touch: str, mode: str, month_idx: int):
    """Greedy AC1 assignment per pod, minimizing PMS count per AC1.

    Returns (assignments df, ac1_state df, nj list).
    """
    emp = core["employees"]
    emp_inv = core["emp_inv"]
    aph = p.ap_hours(mode)
    cap_frac = 1.0 - p.shrinkage  # usable fraction of the AP day
    wd_scale = p.working_days / core["wd_export"]

    # personal average invoices/day (June actuals, export working days)
    pavg = emp_inv.groupby("email")["tickets"].sum() / core["wd_export"]

    # each AC1's invoice capacity is bounded by what their monthly capacity
    # leaves free after their existing non-invoice (hour-based) workload
    et_ = core["emp_task"]
    oth = et_[~et_["is_invoice_proc"]].merge(
        core["factors"][[month_idx]].rename(columns={month_idx: "f"}),
        left_on="client", right_index=True, how="left")
    oth["f"] = oth["f"].fillna(1.0)
    other_hours = (oth["hours"].fillna(0) * oth["f"]).groupby(oth["email"]).sum()
    cap_hours = (emp.set_index("email")[f"cap_M{month_idx}"] * wd_scale)
    cap_hours = cap_hours.fillna(cap_hours.median())

    dem = cs[(cs["month_idx"] == month_idx) & (cs["invoices_day"] > 0)][
        ["client", "pod", "pms", "invoices_day"]
    ].copy()

    assignments, nj_rows = [], []
    ac1_states = []
    for pod, pod_dem in dem.groupby("pod"):
        roster = emp[(emp["role"] == "Accountant I") & (emp["pod"] == pod)]
        state = {}
        for e in roster["email"]:
            free_hours = max(0.0, float(cap_hours.get(e, 0.0)) - float(other_hours.get(e, 0.0)))
            avail = min(cap_frac, free_hours / (aph * p.working_days)) if aph > 0 else 0.0
            state[e] = {"free": avail, "avail0": avail, "pms": set(),
                        "pavg": float(pavg.get(e, 0.0))}
        # largest PMS blocks first, largest clients first
        pod_dem = pod_dem.assign(
            pms_vol=pod_dem.groupby("pms")["invoices_day"].transform("sum")
        ).sort_values(["pms_vol", "invoices_day"], ascending=False)

        overflow_day_frac = 0.0
        nj_seq = 0
        for _, r in pod_dem.iterrows():
            pms, remaining = r["pms"], float(r["invoices_day"])
            base_goal = rate_for(core, touch, pms) * aph
            while remaining > 1e-9:
                cands = [e for e, s in state.items() if s["free"] > 1e-9 and (pms in s["pms"] or len(s["pms"]) < p.max_pms_per_ac1)]
                if not cands:
                    cands = [e for e, s in state.items() if s["free"] > 1e-9]  # relax PMS cap
                if not cands:
                    # no existing AC1 has AP capacity left: open a New Joiner AC1
                    # so the volume still has an owner in the task detail
                    nj_seq += 1
                    nj_e = f"NJ {pod} Accountant I #{nj_seq}"
                    state[nj_e] = {"free": cap_frac, "avail0": cap_frac, "pms": set(),
                                   "pavg": 0.0, "is_nj": True}
                    overflow_day_frac += remaining / base_goal
                    nj_rows.append({"pod": pod, "pms": pms, "client": r["client"],
                                    "invoices_day": remaining, "goal_day": base_goal,
                                    "assigned_to": nj_e})
                    cands = [nj_e]
                cands.sort(key=lambda e: (pms not in state[e]["pms"], len(state[e]["pms"]), -state[e]["free"]))
                e = cands[0]
                s = state[e]
                goal = max(base_goal, s["pavg"])  # high performers keep their pace
                take_frac = min(s["free"], remaining / goal)
                take_inv = take_frac * goal
                s["free"] -= take_frac
                s["pms"].add(pms)
                assignments.append({
                    "pod": pod, "email": e, "client": r["client"], "pms": pms,
                    "invoices_day": take_inv, "day_fraction": take_frac,
                    "goal_day": goal, "base_goal_day": base_goal,
                    "high_performer": s["pavg"] > base_goal,
                })
                remaining -= take_inv

        for e, s in state.items():
            ac1_states.append({
                "pod": pod, "email": e, "is_nj": bool(s.get("is_nj")),
                "pms_count": len(s["pms"]),
                "pms_list": ", ".join(sorted(s["pms"])),
                "inv_day_fraction_used": s["avail0"] - s["free"],
                "inv_capacity_fraction": s["avail0"],
                "inv_free_fraction": s["free"],
                "personal_avg_inv_day": s["pavg"],
            })
        if overflow_day_frac > 1e-9:
            nj_count = math.ceil(overflow_day_frac / cap_frac)
            nj_rows.append({"pod": pod, "pms": ">>> POD TOTAL", "client": "",
                            "invoices_day": np.nan, "goal_day": np.nan,
                            "nj_ac1_needed": nj_count, "overflow_day_frac": overflow_day_frac})

    return (pd.DataFrame(assignments), pd.DataFrame(ac1_states), pd.DataFrame(nj_rows))


def employee_transition(core: dict, cs: pd.DataFrame, p: Params, touch: str, mode: str, month_idx: int,
                        hand_down: bool = True):
    """Per-employee current vs hybrid load + NJ plan + availability, one month.

    `hand_down=True` (default, unchanged behavior): Sr+ roles shed everything
    that isn't Other/Sr-ideal down to its ideal role, like the hybrid always did.
    `hand_down=False`: Sr and above keep their current work as-is — only the
    invoice block moves to AC1.
    """
    emp = core["employees"].copy()
    emp_inv = core["emp_inv"]
    fac = core["factors"]
    fte_div = FTE_HOURS_PER_DAY * p.working_days
    wd_scale = p.working_days / core["wd_export"]

    assign, ac1_state, nj_inv = assign_invoices(core, cs, p, touch, mode, month_idx)

    # invoice hours each person does today, scaled to the month
    ei = emp_inv.merge(fac[[month_idx]].rename(columns={month_idx: "f"}),
                       left_on="client", right_index=True, how="left")
    ei["f"] = ei["f"].fillna(1.0)
    inv_hours_now = (ei["hours"] * ei["f"]).groupby(ei["email"]).sum()

    busy_c, cap_c = f"busy_M{month_idx}", f"cap_M{month_idx}"
    out = emp[["email", "role", "pod", "start_date", "relocate_alert"]].copy()
    out["current_busy_hrs"] = emp[busy_c].fillna(0)
    out["capacity_hrs"] = emp[cap_c].fillna(0) * wd_scale
    out["current_util"] = np.where(out["capacity_hrs"] > 0, out["current_busy_hrs"] / out["capacity_hrs"], np.nan)
    out["invoice_hrs_removed"] = out["email"].map(inv_hours_now).fillna(0.0)
    out["hybrid_hour_load"] = (out["current_busy_hrs"] - out["invoice_hrs_removed"]).clip(lower=0)

    # Sr+ roles keep only their Other-type + Sr-ideal work; everything else
    # cascades to each task's ideal role inside the pod (spread by capacity).
    # With hand_down=False, Sr and above keep their current load untouched —
    # only the invoice block already removed above changes anything for them.
    above = out["role"].isin(ABOVE_SR_ROLES)
    if hand_down:
        et_ = core["emp_task"]
        ni = et_[~et_["is_invoice_proc"]].merge(
            fac[[month_idx]].rename(columns={month_idx: "f"}),
            left_on="client", right_index=True, how="left")
        ni["f"] = ni["f"].fillna(1.0)
        ni["hrs_m"] = ni["hours"].fillna(0) * ni["f"]
        keeps_sr_ = (ni["type"] == "Other") | (ni["ideal_role"] == "Sr. Accountant")
        shed = ni[ni["role"].isin(ABOVE_SR_ROLES)
                  | ((ni["role"] == "Sr. Accountant") & ~keeps_sr_)].copy()
        shed["dst"] = shed["ideal_role"].where(
            shed["ideal_role"].isin(PROD_ROLES + ["Sr. Accountant"]), "Sr. Accountant")
        # subtract what each Sr person sheds
        sr_shed_by_email = shed.loc[shed["role"] == "Sr. Accountant"].groupby("email")["hrs_m"].sum()
        out["hybrid_hour_load"] = (
            out["hybrid_hour_load"] - out["email"].map(sr_shed_by_email).fillna(0.0)
        ).clip(lower=0)
        out.loc[above, "hybrid_hour_load"] = 0.0
        # distribute shed hours to the destination role's people, by capacity share
        shed_pod_role = shed.groupby(["pod", "dst"])["hrs_m"].sum()
        pod_role_cap = out.groupby(["pod", "role"])["capacity_hrs"].sum()
        key = list(zip(out["pod"], out["role"]))
        tot_cap = pd.Series([pod_role_cap.get(k, 0.0) for k in key], index=out.index)
        inflow = pd.Series([shed_pod_role.get(k, 0.0) for k in key], index=out.index)
        share = np.where(tot_cap > 0, out["capacity_hrs"] / tot_cap, 0.0)
        out["hybrid_hour_load"] += share * inflow
    # Sr capacity for ticket work = 7.5h x wd minus personal Ops Rhythm
    sr_mask = out["role"] == "Sr. Accountant"
    sr_dr_ = core.get("sr_direct_reports", {})
    sr_cap = out.loc[sr_mask, "email"].astype(str).str.strip().str.lower().map(
        lambda e: max(0.0, FTE_HOURS_PER_DAY * p.working_days
                      - ops_rhythm_hours(sr_dr_.get(e, 0), p.working_days)))
    out.loc[sr_mask, "capacity_hrs"] = sr_cap

    if not ac1_state.empty:
        st_map = ac1_state.set_index("email")
        out = out.merge(
            st_map[["inv_day_fraction_used", "pms_count", "pms_list", "personal_avg_inv_day"]],
            left_on="email", right_index=True, how="left",
        )
    else:
        out["inv_day_fraction_used"] = np.nan
        out["pms_count"] = np.nan
        out["pms_list"] = ""
        out["personal_avg_inv_day"] = np.nan

    is_ac1 = out["role"] == "Accountant I"
    other_budget = p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
    # AC1s: hour budget left after invoices (Mixed gives explicit 2h/day; Full gives
    # whatever fraction of the day was not consumed by invoices)
    day_hours_total = p.full_ap_hours + p.mixed_other_hours if mode == "Full AP" else p.mixed_ap_hours + p.mixed_other_hours
    frac_free = (1 - p.shrinkage) - out["inv_day_fraction_used"].fillna(0)
    ac1_hour_budget = np.where(
        mode == "Mixed AP",
        other_budget + frac_free.clip(lower=0) * p.mixed_ap_hours * p.working_days,
        frac_free.clip(lower=0) * day_hours_total * p.working_days,
    )
    # above-Sr roles offer no ticket capacity when they hand everything down
    # (management time); with hand_down=False they keep their normal capacity
    out["hybrid_capacity_hrs"] = np.where(
        is_ac1, ac1_hour_budget, np.where(above & hand_down, 0.0, out["capacity_hrs"]))
    out["hybrid_util"] = np.where(
        out["hybrid_capacity_hrs"] > 0, out["hybrid_hour_load"] / out["hybrid_capacity_hrs"], np.nan
    )
    out["excess_hrs"] = (out["hybrid_hour_load"] - out["hybrid_capacity_hrs"]).clip(lower=0)
    out["slack_hrs"] = (out["hybrid_capacity_hrs"] - out["hybrid_hour_load"]).clip(lower=0)

    # pod x role balance -> NJ / availability
    bal = (
        out.groupby(["pod", "role"])
        .agg(excess=("excess_hrs", "sum"), slack=("slack_hrs", "sum"), headcount=("email", "count"))
        .reset_index()
    )
    bal["net_hrs"] = bal["excess"] - bal["slack"]
    # New Joiner only when the net gap exceeds a quarter of an FTE
    bal["nj_needed"] = np.where(
        bal["net_hrs"] / fte_div > 0.25, np.ceil(bal["net_hrs"] / fte_div), 0
    ).astype(int)
    bal["available_fte"] = np.where(bal["net_hrs"] < 0, -bal["net_hrs"] / fte_div, 0.0)

    # add AC1 invoice-overflow NJs
    if not nj_inv.empty and "nj_ac1_needed" in nj_inv.columns:
        for _, r in nj_inv[nj_inv.get("nj_ac1_needed", pd.Series()).notna()].iterrows():
            m = (bal["pod"] == r["pod"]) & (bal["role"] == "Accountant I")
            if m.any():
                bal.loc[m, "nj_needed"] += int(r["nj_ac1_needed"])
            else:
                bal = pd.concat([bal, pd.DataFrame([{
                    "pod": r["pod"], "role": "Accountant I", "excess": 0.0, "slack": 0.0,
                    "headcount": 0, "net_hrs": 0.0, "nj_needed": int(r["nj_ac1_needed"]),
                    "available_fte": 0.0}])], ignore_index=True)

    return out, assign, ac1_state, nj_inv, bal


def nj_plan_all_months(core: dict, cs: pd.DataFrame, p: Params, touch: str, mode: str) -> pd.DataFrame:
    """NJ needed and availability per pod x role across every projected month."""
    frames = []
    for i, lbl in core["months"]:
        _, _, _, _, bal = employee_transition(core, cs, p, touch, mode, i)
        b = bal[(bal["nj_needed"] > 0) | (bal["available_fte"] > 0.25)].copy()
        b["month"] = lbl
        b["month_idx"] = i
        frames.append(b)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["month_idx", "pod", "role"])


# --------------------------------------------------------------------------- #
# Excel export                                                                #
# --------------------------------------------------------------------------- #
def build_excel(summary, roles_df, cs, emp_out, assign, nj_plan,
                task_current, task_hybrid, params: Params,
                client_roles: pd.DataFrame = None,
                moves: pd.DataFrame = None, nj_roster: pd.DataFrame = None,
                pod_role_hc: pd.DataFrame = None, client_req_hc: pd.DataFrame = None,
                cur_moves: pd.DataFrame = None, cur_njs: pd.DataFrame = None,
                pending: pd.DataFrame = None, sr_avail: pd.DataFrame = None,
                sr_after: pd.DataFrame = None,
                sr_client_moves: pd.DataFrame = None,
                freed_people: pd.DataFrame = None,
                unclassified: pd.DataFrame = None) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        pd.DataFrame([vars(params)]).to_excel(xl, sheet_name="Params", index=False)
        summary.to_excel(xl, sheet_name="Scenario_Summary", index=False)
        if roles_df is not None and not roles_df.empty:
            roles_df.to_excel(xl, sheet_name="Role_FTE_Comparison", index=False)
        cs.to_excel(xl, sheet_name="Client_Transition", index=False)
        if client_roles is not None and not client_roles.empty:
            client_roles.to_excel(xl, sheet_name="Client_Role_FTEs", index=False)
        emp_out.to_excel(xl, sheet_name="Employee_Transition", index=False)
        if assign is not None and not assign.empty:
            assign.to_excel(xl, sheet_name="AC1_Invoice_Assignments", index=False)
        if nj_plan is not None and not nj_plan.empty:
            nj_plan.to_excel(xl, sheet_name="NJ_Plan_by_Month", index=False)
        if task_current is not None and not task_current.empty:
            task_current.to_excel(xl, sheet_name="Task_Detail_Current", index=False)
        if task_hybrid is not None and not task_hybrid.empty:
            task_hybrid.to_excel(xl, sheet_name="Task_Detail_Hybrid", index=False)
        if moves is not None and not moves.empty:
            moves.to_excel(xl, sheet_name="Reassignment_Log", index=False)
        if nj_roster is not None and not nj_roster.empty:
            nj_roster.to_excel(xl, sheet_name="NJ_Roster", index=False)
        if cur_moves is not None and not cur_moves.empty:
            cur_moves.to_excel(xl, sheet_name="Reassignment_Log_Current", index=False)
        if cur_njs is not None and not cur_njs.empty:
            cur_njs.to_excel(xl, sheet_name="NJ_Roster_Current", index=False)
        if pod_role_hc is not None and not pod_role_hc.empty:
            pod_role_hc.to_excel(xl, sheet_name="HC_by_POD_Role", index=False)
        if client_req_hc is not None and not client_req_hc.empty:
            client_req_hc.to_excel(xl, sheet_name="Req_HC_by_Client")
        if sr_avail is not None and not sr_avail.empty:
            sr_avail.to_excel(xl, sheet_name="Sr_Accountants", index=False)
        if pending is not None and not pending.empty:
            pending.to_excel(xl, sheet_name="Sr_Reorg_Employees", index=False)
        if sr_after is not None and not sr_after.empty:
            sr_after.to_excel(xl, sheet_name="Sr_Reorg_Result", index=False)
        if sr_client_moves is not None and not sr_client_moves.empty:
            sr_client_moves.to_excel(xl, sheet_name="Sr_Client_Transfers", index=False)
        if freed_people is not None and not freed_people.empty:
            freed_people.to_excel(xl, sheet_name="People_Freed", index=False)
        if unclassified is not None and not unclassified.empty:
            unclassified.to_excel(xl, sheet_name="Unclassified_Tasks", index=False)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# UI                                                                          #
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Hybrid Transition Model", layout="wide", page_icon="🔀")
    st.title("🔀 Hybrid Transition Model — Hours vs. Invoice Goals")
    st.caption(
        "Compares the current hours-based capacity model against 4 hybrid scenarios where "
        "Accountant I processes invoices (Invoice / Invoice from WO / Utility Bill) under "
        "daily goals per PMS. Review and every other task stay hours-based."
    )

    with st.sidebar:
        st.header("Input files")
        default_dir = r"D:\Gdrive\Unified Capacity Planning\2026\7-15"
        export_path = st.text_input("Capacity export (.xlsx)", f"{default_dir}\\Capacity_Projection_Cascade_ROI_20260715_ideal.xlsx")
        vol_path = st.text_input("Volume/AHT input (.xlsx)", f"{default_dir}\\01 Volume_AHT_June EOM base input Removing New Clients.xlsx")
        hc_path = st.text_input("Actual HC (.xlsx)", f"{default_dir}\\02 Actual HC 7-15.xlsx")

        st.header("Parameters")
        p = Params(
            working_days=st.number_input("Working days / month", 15, 26, 21),
            shrinkage=st.number_input("Shrinkage %", 0.0, 40.0, 13.0, step=0.5) / 100.0,
            full_ap_hours=st.number_input("Full AP — invoice hours/day", 1.0, 8.0, 6.0, step=0.5),
            mixed_ap_hours=st.number_input("Mixed AP — invoice hours/day", 1.0, 8.0, 4.0, step=0.5),
            mixed_other_hours=st.number_input("Mixed AP — other-task hours/day", 0.0, 6.0, 2.0, step=0.5),
            max_pms_per_ac1=st.number_input("Max PMS per AC1", 1, 6, 4),
        )
        st.caption("Goals scale linearly with invoice hours/day (rate per PMS derived from the Goals AC1 sheet).")

        st.header("Sr span of control")
        p.sr_span_min = st.number_input("Target band — min direct reports", 1, 20, 7)
        p.sr_span_max = st.number_input("Target band — max direct reports", 1, 25,
                                        max(int(p.sr_span_min), 9))
        p.sr_span_stretch = st.number_input("Stretch limit (only if hours allow)", 1, 40,
                                           max(int(p.sr_span_max), 15))
        if p.sr_span_max < p.sr_span_min:
            p.sr_span_max = p.sr_span_min
        if p.sr_span_stretch < p.sr_span_max:
            p.sr_span_stretch = p.sr_span_max
        st.caption(
            f"Band {p.sr_span_min}–{p.sr_span_max} = ✅ (capacity model). Up to "
            f"{p.sr_span_stretch} = 🟡 stretched, allowed only while the Sr's free hours cover "
            "the extra ops rhythm (1.5 hrs/report). Beyond that a new Sr is proposed. "
            "Changes apply live — set it before generating the HTML report."
        )

    try:
        core = build_core(export_path, vol_path, hc_path,
                          cache_stamp=_stamp(export_path, vol_path, hc_path))
    except Exception as e:
        st.error(f"Could not load inputs: {e}")
        st.stop()

    cs = client_scenarios(core, p)
    summary = scenario_summary(cs)
    roles_df = role_scenarios(core, cs, p)
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in SCENARIOS]

    tab_sum, tab_client, tab_emp, tab_task = st.tabs(
        ["📊 Scenario Summary", "🏢 Client Transition", "👥 Employee Transition", "📋 Task Detail"])

    # ------------------------------------------------------------------ #
    with tab_sum:
        m_sel = st.selectbox("Month", [lbl for _, lbl in core["months"]], key="sum_month")
        m_idx = [i for i, lbl in core["months"] if lbl == m_sel][0]
        rsel = roles_df[roles_df["month_idx"] == m_idx].copy()

        # ---------- 1) roles: hours + FTEs, current vs scenarios --------- #
        st.subheader("1) Hours & FTEs by role — hours model vs hybrid scenarios")
        st.caption(
            "One row per role. **Actual HC** = active employees on payroll today (HC file, delivery "
            "pods). **Current Hrs / FTEs** = workload demand under today's hours model (who actually "
            "does the work, anchored to the capacity model totals) — NOT headcount. **Hybrid** = all "
            "invoice processing handled by AC1 under daily goals; every other task stays hours-based."
        )
        r1 = rsel[["role", "current_hrs", "current_fte"]].copy()
        r1.insert(1, "actual_hc", r1["role"].map(core["hc_by_role"]).fillna(0).astype(int))
        for k in keys:
            r1[f"FTEs {k}"] = rsel[f"hybrid_fte_{k}"]
            r1[f"Δ {k}"] = rsel[f"delta_{k}"]
        r1 = order_with_subtotals(r1, "role")
        r1 = r1.rename(columns={"role": "Role", "actual_hc": "Actual HC (active)",
                                "current_hrs": "Required Hrs/month (hours model)",
                                "current_fte": "Required FTEs (hours model)"})
        st.dataframe(r1.style.format({c: "{:,.1f}" for c in r1.columns[1:]}),
                     use_container_width=True, hide_index=True)

        # ---------- 2) invoice transfer flow ----------------------------- #
        st.subheader("2) Invoice transfer — what moves and who receives it")
        giv = rsel[rsel["invoice_tix_transferred"] > 0][
            ["role", "invoice_tix_transferred", "invoice_hrs_transferred"]].copy()
        moved_tix = giv.loc[giv["role"] != "Accountant I", "invoice_tix_transferred"].sum()
        moved_hrs = giv.loc[giv["role"] != "Accountant I", "invoice_hrs_transferred"].sum()
        ac1_tix = giv.loc[giv["role"] == "Accountant I", "invoice_tix_transferred"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Invoices/month moved TO AC1 (from other roles)", f"{moved_tix:,.0f}",
                  f"{moved_hrs:,.0f} hrs/month released", delta_color="off")
        c2.metric("AC1 own invoices: hours → daily goals", f"{ac1_tix:,.0f}")
        c3.metric("Total invoices under goals", f"{moved_tix + ac1_tix:,.0f}")
        giv["destination"] = np.where(giv["role"] == "Accountant I",
                                      "Stays with AC1 — switches from hours to daily goals",
                                      "→ Transferred to Accountant I (goal-based)")
        giv["ftes_freed"] = giv["invoice_hrs_transferred"] / fte_div_of(p)
        giv = giv.rename(columns={"role": "Role (does it today)",
                                  "invoice_tix_transferred": "Invoices/month",
                                  "invoice_hrs_transferred": "Hours/month",
                                  "ftes_freed": "FTEs freed in that role"})
        giv = giv[["Role (does it today)", "Invoices/month", "Hours/month",
                   "FTEs freed in that role", "destination"]]
        tot_g = giv.select_dtypes("number").sum()
        giv = pd.concat([giv, pd.DataFrame([{"Role (does it today)": ">>> TOTAL", **tot_g.to_dict(),
                                             "destination": ""}])], ignore_index=True)
        st.dataframe(giv.style.format({"Invoices/month": "{:,.0f}", "Hours/month": "{:,.0f}",
                                       "FTEs freed in that role": "{:,.2f}"}),
                     use_container_width=True, hide_index=True)
        st.caption(
            f"FTEs freed = hours that leave the role ÷ {fte_div_of(p):,.0f} hrs per FTE "
            f"(7.5h × {p.working_days} days) — the AC1 row is its own volume switching to goals, "
            "not a transfer."
        )

        st.subheader("2b) Sr+ transfer — tasks Sr. Accountants & above hand to their ideal roles")
        st.caption(
            "Srs keep only their **Other-type** tasks and tasks whose ideal role is Sr; roles "
            "above Sr keep nothing (unknown process/task combos fall to the Sr). Everything "
            "else moves down to the role that should do it."
        )
        s1, s2, s3 = st.columns(3)
        s1.metric("Tickets/month handed down by Sr+",
                  f"{rsel['sr_tix_transferred'].sum():,.0f}")
        s2.metric("Hours/month handed down",
                  f"{rsel['sr_hrs_transferred'].sum():,.0f}")
        s3.metric("Sr bench Ops Rhythm hrs/month",
                  f"{rsel['ops_rhythm_hrs'].sum():,.0f}",
                  f"{len(core['sr_roster'])} Srs, avg {np.mean(list(core['sr_direct_reports'].values())):.1f} direct reports",
                  delta_color="off")
        fd = fte_div_of(p)
        cA, cB = st.columns(2)
        srcs = rsel[rsel["sr_hrs_transferred"] > 0][
            ["role", "sr_tix_transferred", "sr_hrs_transferred"]].copy()
        srcs["ftes"] = srcs["sr_hrs_transferred"] / fd
        srcs.columns = ["Hands down (source)", "Tickets/month", "Hours/month", "FTEs freed"]
        srcs = pd.concat([srcs, pd.DataFrame([{"Hands down (source)": ">>> TOTAL",
                                               **srcs.select_dtypes("number").sum().to_dict()}])],
                         ignore_index=True)
        cA.dataframe(srcs.style.format({"Tickets/month": "{:,.0f}", "Hours/month": "{:,.0f}",
                                        "FTEs freed": "{:,.2f}"}),
                     use_container_width=True, hide_index=True)
        dsts = rsel[rsel["sr_hrs_received"] > 0][["role", "sr_hrs_received"]].copy()
        dsts["ftes"] = dsts["sr_hrs_received"] / fd
        dsts.columns = ["Receives (ideal role)", "Hours/month", "FTEs to add"]
        dsts = pd.concat([dsts, pd.DataFrame([{"Receives (ideal role)": ">>> TOTAL",
                                               **dsts.select_dtypes("number").sum().to_dict()}])],
                         ignore_index=True)
        cB.dataframe(dsts.style.format({"Hours/month": "{:,.0f}", "FTEs to add": "{:,.2f}"}),
                     use_container_width=True, hide_index=True)

        # ---------- 3) scenario detail: hour workload after transfer ----- #
        st.subheader("3) Scenario detail — hour workload per role after the transfer")
        sc_sel = st.selectbox("Scenario", keys, index=0, key="sum_scenario")
        r3 = rsel[["role", "current_hrs", "current_fte", "invoice_tix_transferred",
                   "invoice_hrs_transferred", "sr_hrs_transferred", "sr_hrs_received",
                   "ops_rhythm_hrs", "hybrid_hour_workload",
                   f"new_inv_hrs_{sc_sel}", f"hybrid_hrs_{sc_sel}",
                   f"hybrid_fte_{sc_sel}", f"delta_{sc_sel}"]].copy()
        r3.insert(3, "invoices_day", r3["invoice_tix_transferred"] / p.working_days)
        r3["delta_hrs"] = r3[f"hybrid_hrs_{sc_sel}"] - r3["current_hrs"]
        r3 = order_with_subtotals(r3, "role")
        r3 = r3[["role", "current_hrs", "current_fte", "invoices_day", "invoice_tix_transferred",
                 "invoice_hrs_transferred", "sr_hrs_transferred", "sr_hrs_received",
                 "hybrid_hour_workload", f"new_inv_hrs_{sc_sel}", "ops_rhythm_hrs",
                 f"hybrid_hrs_{sc_sel}", "delta_hrs", f"hybrid_fte_{sc_sel}", f"delta_{sc_sel}"]]
        r3.columns = ["Role", "Current Hrs", "Current FTEs",
                      "Invoices/day → goals", "Invoices/month → goals",
                      "Invoice hrs out (today's pace)", "Sr+ hrs handed down",
                      "Hrs received (ideal role)", "Remaining hour-based Hrs",
                      "New invoice hrs @ goal pace (AC1)", "Ops Rhythm hrs (Sr)",
                      f"Hybrid total Hrs ({sc_sel})",
                      "Δ Hrs vs current", f"Hybrid FTEs ({sc_sel})", "Δ FTEs"]
        st.dataframe(r3.style.format({"Invoices/day → goals": "{:,.0f}",
                                      "Invoices/month → goals": "{:,.0f}",
                                      **{c: "{:,.1f}" for c in r3.columns[1:]
                                         if "Invoices" not in c}}),
                     use_container_width=True, hide_index=True)
        st.caption(
            "**Invoices/day → goals** = invoices each role processes today that move to AC1 daily "
            "goals (goals were defined in invoices/day per PMS). **Invoice hrs out** = those invoices "
            "at today's pace — what leaves each role. **New invoice hrs @ goal pace** = the same "
            "invoices re-priced at the scenario goal (AC1 only) — compare the two to see the "
            "efficiency gain. **Hybrid total Hrs** = remaining hour-based work + new invoice hours; "
            "**Δ Hrs vs current** negative means the role needs fewer hours than today. For AC1, "
            "Hybrid FTEs = invoice FTEs from goals + FTEs for remaining hour-based tasks (in Mixed "
            "AP, the 2h/day of invoice AC1s absorb part of those hours first)."
        )

        # ---------- 4) total & AC1 evolution across months --------------- #
        st.subheader("4) FTEs per month — total (all roles) and AC1 only")
        tot_m = roles_df.groupby(["month_idx", "month"])[
            ["current_fte"] + [f"hybrid_fte_{k}" for k in keys]].sum().reset_index()
        tot_m_show = tot_m.drop(columns="month_idx")
        tot_m_show.columns = ["Month", "Current (hours model)"] + [f"Hybrid {k}" for k in keys]
        st.markdown("**Total FTEs — all roles**")
        st.dataframe(tot_m_show.style.format({c: "{:,.1f}" for c in tot_m_show.columns[1:]}),
                     use_container_width=True, hide_index=True)

        st.markdown("**AC1 FTEs only — invoice goals vs hours model**")
        disp = summary[["month", "invoices_month", "ac1_fte_hours_model"] +
                       [f"ac1_total_fte_{k}" for k in keys]].copy()
        disp.columns = (["Month", "Invoices / month", "AC1 FTEs (hours model)"] +
                        [f"AC1 FTEs ({k})" for k in keys])
        st.dataframe(disp.style.format({c: "{:,.1f}" for c in disp.columns[1:]}),
                     use_container_width=True, hide_index=True)
        st.caption(
            "Note: this AC1 view sizes the *ideal AC1 task bucket* (capacity model roles); the role "
            "table in section 1 sizes the *people holding the AC1 title today* — they also carry "
            "work above their role, so the two AC1 numbers differ by design."
        )
        chart = tot_m.set_index("month")[["current_fte"] + [f"hybrid_fte_{k}" for k in keys]]
        chart.columns = ["Current (hours model)"] + keys
        st.line_chart(chart)

        # ---------- 5) AC1 by pod ---------------------------------------- #
        st.subheader(f"5) AC1 FTEs by POD — {m_sel}")
        st.caption("AC1 FTEs required in each POD (ideal AC1 task bucket): hours model vs the 4 scenarios.")
        pod_view = (cs[cs["month_idx"] == m_idx]
                    .groupby("pod")[["ac1_fte_hours_model"] + [f"ac1_total_fte_{k}" for k in keys]]
                    .sum().round(2))
        pod_view.columns = ["AC1 FTEs (hours model)"] + [f"AC1 FTEs ({k})" for k in keys]
        st.dataframe(pod_view, use_container_width=True)

        with st.expander("Role hours & FTEs — every month (long table)"):
            st.dataframe(
                roles_df.style.format({c: "{:,.1f}" for c in roles_df.select_dtypes("number").columns
                                       if c != "month_idx"}),
                use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ #
    with tab_client:
        st.subheader("Per-client requirement — hours model vs the 4 hybrid scenarios")
        m_sel2 = st.selectbox("Month", [lbl for _, lbl in core["months"]], key="cli_month")
        m_idx2 = [i for i, lbl in core["months"] if lbl == m_sel2][0]
        cdf = cs[cs["month_idx"] == m_idx2].copy()
        cols = ["client", "pod", "pms", "mrr", "invoices_day", "ac1_fte_hours_model"] + \
               [f"ac1_total_fte_{k}" for k in keys] + \
               ["ac1_other_hours", "other_roles_hours_today", "other_roles_fte_today",
                "other_roles_fte_hybrid", "other_roles_fte_delta"]
        show = cdf[cols].sort_values("invoices_day", ascending=False)
        show.columns = ["Client", "POD", "PMS", "MRR ($)", "Invoices/day",
                        "AC1 FTEs (hours)"] + [f"AC1 FTEs ({k})" for k in keys] + \
                       ["AC1 other hrs", "Other roles Hrs (today)", "Other roles FTEs (today)",
                        "Other roles FTEs (hybrid)", "Δ Other roles FTEs"]
        st.dataframe(show.style.format({c: "{:,.2f}" for c in show.columns[3:]}),
                     use_container_width=True, hide_index=True, height=520)
        st.caption(
            "**Other roles** = every role except AC1, from today's actual assignment at each "
            "client. Hybrid = they hand their invoice processing to AC1, so the delta is the same "
            "in all 4 scenarios (the scenario choice only changes the AC1 columns)."
        )

        st.subheader("Role breakdown for one client")
        d1, d2 = st.columns(2)
        cli_sel = d1.selectbox(
            "Client",
            cdf.sort_values("invoices_day", ascending=False)["client"].tolist(),
            key="cli_drill")
        sc_cli = d2.selectbox("Scenario", keys, index=0, key="cli_scenario")
        crf = client_role_ftes(core, cs, p)
        one = crf[(crf["client"] == cli_sel) & (crf["month_idx"] == m_idx2)].copy()
        one = one[["role", "current_hrs", "current_fte", "invoices_day_out",
                   "invoices_month_out", "invoice_hrs_out", "remaining_hrs",
                   f"hybrid_fte_{sc_cli}", f"delta_fte_{sc_cli}"]].sort_values(
                       "current_fte", ascending=False)
        tot1 = one.select_dtypes("number").sum()
        one = pd.concat([one, pd.DataFrame([{"role": ">>> TOTAL", **tot1.to_dict()}])],
                        ignore_index=True)
        one.columns = ["Role", "Current Hrs", "Current FTEs", "Invoices/day → goals",
                       "Invoices/month → goals", "Invoice hrs out", "Remaining Hrs",
                       f"Hybrid FTEs ({sc_cli})", "Δ FTEs"]
        st.dataframe(one.style.format({c: "{:,.2f}" for c in one.columns[1:]}),
                     use_container_width=True, hide_index=True)
        st.caption(
            "Per-role staffing at this client under today's hours model vs the selected scenario. "
            "The AC1 row receives the client's full invoice volume at the scenario goal. The full "
            "client x role x month table is exported to Excel as 'Client_Role_FTEs'."
        )

    # ------------------------------------------------------------------ #
    with tab_emp:
        c1, c2, c3 = st.columns(3)
        touch = c1.selectbox("Touch scenario", ["Medium Touch", "Low Touch"])
        mode = c2.selectbox("AP mode", ["Full AP", "Mixed AP"], index=1)
        m_sel3 = c3.selectbox("Month", [lbl for _, lbl in core["months"]], key="emp_month")
        m_idx3 = [i for i, lbl in core["months"] if lbl == m_sel3][0]

        emp_out, assign, ac1_state, nj_inv, bal = employee_transition(core, cs, p, touch, mode, m_idx3)

        st.subheader("Employee load — current vs hybrid")
        e_show = emp_out[["email", "role", "pod", "start_date", "current_busy_hrs", "capacity_hrs", "current_util",
                          "invoice_hrs_removed", "hybrid_hour_load", "hybrid_capacity_hrs",
                          "hybrid_util", "inv_day_fraction_used", "pms_count", "pms_list",
                          "personal_avg_inv_day", "excess_hrs", "slack_hrs"]].copy()
        e_show = e_show.sort_values(["pod", "role", "email"])
        st.dataframe(
            e_show.style.format({
                "current_busy_hrs": "{:,.0f}", "capacity_hrs": "{:,.0f}", "current_util": "{:.0%}",
                "invoice_hrs_removed": "{:,.0f}", "hybrid_hour_load": "{:,.0f}",
                "hybrid_capacity_hrs": "{:,.0f}", "hybrid_util": "{:.0%}",
                "inv_day_fraction_used": "{:.0%}", "personal_avg_inv_day": "{:,.1f}",
                "excess_hrs": "{:,.0f}", "slack_hrs": "{:,.0f}",
            }, na_rep="—"),
            use_container_width=True, hide_index=True, height=480,
        )

        st.subheader("AC1 invoice assignments (POD-contained, max PMS per AC1)")
        if not assign.empty:
            st.dataframe(
                assign.sort_values(["pod", "email"]).style.format(
                    {"invoices_day": "{:,.1f}", "day_fraction": "{:.0%}",
                     "goal_day": "{:,.1f}", "base_goal_day": "{:,.1f}"}),
                use_container_width=True, hide_index=True, height=360,
            )
        else:
            st.info("No invoice demand this month.")

        st.subheader("New Joiners & availability — POD x Role (this month)")
        b_show = bal[(bal["nj_needed"] > 0) | (bal["available_fte"] > 0.25)]
        if b_show.empty:
            st.success("No New Joiners needed and no material availability this month.")
        else:
            st.dataframe(b_show.style.format({"excess": "{:,.0f}", "slack": "{:,.0f}",
                                              "net_hrs": "{:,.0f}", "available_fte": "{:,.2f}"}),
                         use_container_width=True, hide_index=True)

        st.subheader("Sr. Accountants — status, team and availability")
        sr_det = sr_detail(core, p, m_idx3)
        sug_df, sr_after, extra_sr, cli_moves = sr_reorg(core, p, m_idx3)
        n_avail = int((sr_det["status"] == "🟢 Available").sum())
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Sr. Accountants on payroll", f"{len(sr_det):,}")
        q2.metric("With availability (hours)", f"{n_avail:,}",
                  f"{sr_det.loc[sr_det['room_hrs'] > 0, 'room_hrs'].sum():,.0f} free hrs/month",
                  delta_color="off")
        q3.metric(f"Spans outside the {p.sr_span_min}–{p.sr_span_max} band",
                  f"{int((sr_det['span_status'] != '✅ in band').sum()):,}",
                  f"{int((~sr_det['span_status'].str.startswith('⬇️')).sum() - (sr_det['span_status'] == '✅ in band').sum())} above · "
                  f"{int((sr_det['span_status'].str.startswith('⬇️')).sum())} below",
                  delta_color="off")
        q4.metric("Extra Srs suggested", f"{len(extra_sr):,}")
        st.caption(
            "Room = 7.5h × working days − Ops Rhythm (35 + 1.5 × direct reports, from the HC "
            "file) − the tasks the Sr keeps under the hybrid (Other-type + Sr-ideal). "
            "Span band 7–9 direct reports comes from the capacity model."
        )
        st.dataframe(
            sr_det.style.format({"ops_rhythm_hrs": "{:,.1f}", "kept_task_hrs": "{:,.1f}",
                                 "total_load_hrs": "{:,.1f}", "capacity_hrs": "{:,.1f}",
                                 "room_hrs": "{:,.1f}", "assigned_mrr": "${:,.0f}"}),
            use_container_width=True, hide_index=True, height=380)

        st.subheader("Suggested reporting reorganization (pod-contained)")
        acts = sug_df["action"].value_counts().to_dict()
        st.caption(
            f"{len(sug_df)} employees below Sr. "
            f"{acts.get('✅ keep', 0)} keep their Sr · "
            f"{sum(v for k, v in acts.items() if k.startswith('➕'))} today report to a non-Sr · "
            f"{sum(v for k, v in acts.items() if k.startswith('🔁'))} move (their Sr hit the "
            f"span/hours limit) · {sum(v for k, v in acts.items() if k.startswith('🆕'))} need a new Sr."
        )
        if len(extra_sr):
            st.warning(
                "Extra Sr. Accountants needed: "
                + " · ".join(f"{pod}: {n}" for pod, n in
                             extra_sr.groupby("pod").size().items())
                + " — the pod's Srs are at the span limit (or out of hours)."
            )
        st.markdown("**Per employee** — placements prefer the Sr who already owns the clients they work on")
        st.dataframe(sug_df, use_container_width=True, hide_index=True, height=320)

        st.markdown("**Per Sr after the reorg** — reports, clients and hours")
        st.dataframe(
            sr_after.style.format({"ops_rhythm_after": "{:,.1f}",
                                   "kept_task_hrs_before": "{:,.1f}",
                                   "kept_task_hrs_after": "{:,.1f}",
                                   "total_load_hrs": "{:,.1f}", "room_after_hrs": "{:,.1f}"}),
            use_container_width=True, hide_index=True, height=340)

        st.markdown("**Client book transfers** — a client follows the team that works it")
        if cli_moves.empty:
            st.info("No client transfers suggested: every client already sits with the Sr whose team works it.")
        else:
            blocked = cli_moves["note"].astype(str).str.startswith("⚠️")
            st.caption(
                f"{int((~blocked).sum())} clients move to the Sr whose reports do most of the "
                f"work (their Sr-level hours move with them). "
                + (f"{int(blocked.sum())} stay put — the receiving Sr has no hours to absorb them."
                   if blocked.any() else "")
            )
            st.dataframe(cli_moves.style.format({"sr_hrs_moved": "{:,.1f}",
                                                 "team_hrs_on_client": "{:,.1f}"}),
                         use_container_width=True, hide_index=True, height=320)

        with st.expander("NJ plan & availability — every projected month (this scenario)"):
            if st.button("Compute full NJ plan (all months)"):
                njp = nj_plan_all_months(core, cs, p, touch, mode)
                st.session_state["nj_plan"] = njp
            njp = st.session_state.get("nj_plan")
            if njp is not None and not njp.empty:
                st.dataframe(njp.style.format({"excess": "{:,.0f}", "slack": "{:,.0f}",
                                               "net_hrs": "{:,.0f}", "available_fte": "{:,.2f}"}),
                             use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ #
    with tab_task:
        st.subheader("Employee task handbook — volume, AHT and hours per month")
        st.caption(
            "Exactly what each person works on: POD x employee x client x process x subtype x "
            "activity, with volume and hours for every projected month. Hybrid view re-assigns "
            "invoice processing to the AC1s per the invoice assignment."
        )
        c1, c2, c3, c4 = st.columns(4)
        t_touch = c1.selectbox("Touch scenario", ["Medium Touch", "Low Touch"], key="td_touch")
        t_mode = c2.selectbox("AP mode", ["Full AP", "Mixed AP"], index=1, key="td_mode")
        t_msel = c3.selectbox("Assignment month", [lbl for _, lbl in core["months"]], key="td_month")
        t_view = c4.selectbox("View", ["Hybrid (proposed)", "Current (today)"], key="td_view")
        t_midx = [i for i, lbl in core["months"] if lbl == t_msel][0]

        task_cur, task_hyb, moves, nj_roster, cur_moves, cur_njs, freed = employee_task_detail(
            core, cs, p, t_touch, t_mode, t_midx)
        is_hybrid = t_view.startswith("Hybrid")
        tdf = task_hyb if is_hybrid else task_cur
        v_moves = moves if is_hybrid else cur_moves
        v_njs = nj_roster if is_hybrid else cur_njs

        m1, m2, m3, m4 = st.columns(4)
        lbl_moves = ("Tasks moved off overloaded people" if is_hybrid
                     else "New-client tasks assigned")
        m1.metric(lbl_moves, f"{len(v_moves):,}")
        m2.metric("Hours rebalanced / month",
                  f"{v_moves['hours_month'].sum():,.0f}" if len(v_moves) else "0")
        m3.metric("New Joiners created (with task lists)",
                  f"{int(v_njs['nj_count'].sum()) if len(v_njs) else 0}")
        m4.metric("People freed by consolidation",
                  f"{len(freed) if is_hybrid and freed is not None else 0}",
                  f"{freed['hours_released'].sum():,.0f} hrs redistributed"
                  if is_hybrid and freed is not None and len(freed) else "",
                  delta_color="off")
        with st.expander("Reassignment log (who hands what to whom) & NJ roster"):
            if len(v_njs):
                st.markdown("**New Joiners needed** — filter Employee by their name to see their task list")
                st.dataframe(v_njs, use_container_width=True, hide_index=True)
            if len(v_moves):
                st.dataframe(v_moves, use_container_width=True, hide_index=True, height=320)
        tdf = tdf.copy()
        tdf.insert(2, "direct_manager",
                   tdf["email"].str.strip().str.lower().map(core["manager_by_email"]).fillna(""))

        st.markdown("**HC by POD — actual vs required** (from this view's task detail after redistribution)")
        hrs_cols_all = [c for c in tdf.columns if str(c).startswith("Hrs ")]
        opb = ops_by_pod(core, p)
        pr = required_hc(tdf, hrs_cols_all, p, by=["pod", "role"], ops_by_pod_map=opb)
        req_cols = [c.replace("Hrs ", "Req ") for c in hrs_cols_all]
        pr.columns = ["pod", "role"] + req_cols
        pr["Actual HC"] = [core["hc_pod_role"].get((pk, r), 0) for pk, r in zip(pr["pod"], pr["role"])]
        sel_col = f"Req {dict(core['months'])[t_midx]}"
        pr["Δ (month sel.)"] = pr["Actual HC"] - pr[sel_col]

        blocks = []
        for pod_k, gpo in pr.groupby("pod"):
            sub = gpo.sum(numeric_only=True)
            blocks.append(pd.DataFrame([{"pod": pod_k, "role": ">>> POD TOTAL",
                                         **sub.to_dict()}]))
            blocks.append(gpo.sort_values("Δ (month sel.)"))
        tot = pr.sum(numeric_only=True)
        blocks.append(pd.DataFrame([{"pod": ">>> ALL PODS", "role": "", **tot.to_dict()}]))
        pod_role = pd.concat(blocks, ignore_index=True)[
            ["pod", "role", "Actual HC"] + req_cols + ["Δ (month sel.)"]]

        def _hl(row):
            if str(row["role"]).startswith(">>>") or str(row["pod"]).startswith(">>>"):
                return ["font-weight: bold"] * len(row)
            if row["Δ (month sel.)"] < -0.25:
                return ["color: #ff6b6b"] * len(row)
            return [""] * len(row)

        st.dataframe(
            pod_role.style.apply(_hl, axis=1).format({c: "{:,.1f}" for c in pod_role.columns[2:]}),
            use_container_width=True, hide_index=True, height=480)
        st.caption(
            f"Required = capacity-model hours ÷ {fte_div_of(p):,.0f} hrs per FTE (7.5h × "
            f"{p.working_days} days); task hours are grossed by each role's utilization & "
            "absenteeism uplift, and Sr rows add their pod's Ops Rhythm. Includes NJ virtual "
            "employees. Positive Δ = surplus. Red rows = the role gaps that generate New "
            "Joiners — a pod can show total surplus while a specific role is short, because "
            "work only spills upward (AC1→AC2→GA), never down."
        )

        tdf_full = tdf.copy()  # unfiltered view for the Excel export

        f1, f2, f3, f4 = st.columns(4)
        pods = ["All"] + sorted(tdf["pod"].dropna().unique())
        pod_f = f1.selectbox("POD", pods, key="td_pod")
        if pod_f != "All":
            tdf = tdf[tdf["pod"] == pod_f]
        mgrs = ["All"] + sorted(m for m in tdf["direct_manager"].unique() if m)
        mgr_f = f2.selectbox("Direct manager", mgrs, key="td_mgr")
        if mgr_f != "All":
            tdf = tdf[tdf["direct_manager"] == mgr_f]
        emps = ["All"] + sorted(tdf["email"].dropna().unique())
        emp_f = f3.selectbox("Employee", emps, key="td_emp")
        if emp_f != "All":
            tdf = tdf[tdf["email"] == emp_f]
        clis = ["All"] + sorted(tdf["client"].dropna().unique())
        cli_f = f4.selectbox("Client", clis, key="td_cli")
        if cli_f != "All":
            tdf = tdf[tdf["client"] == cli_f]

        if pod_f != "All":
            hrs_cols_p = [c for c in tdf.columns if str(c).startswith("Hrs ")]
            fd_p = fte_div_of(p)

            st.markdown(f"**HC by role — {pod_f}** (actual on payroll vs required by this view's workload)")
            req = required_hc(tdf, hrs_cols_p, p, by=["role"]).set_index("role")
            if "Sr. Accountant" in req.index:
                req.loc["Sr. Accountant"] += ops_by_pod(core, p).get(pod_f, 0.0) / fd_p
            req.columns = [c.replace("Hrs ", "Req HC ") for c in req.columns]
            req.insert(0, "Actual HC", [core["hc_pod_role"].get((pod_f, r), 0) for r in req.index])
            sel_req_col = f"Req HC {dict(core['months'])[t_midx]}"
            req["Δ (month sel.)"] = req["Actual HC"] - req[sel_req_col]
            req = req.reindex([r for r in PROD_ROLES + ["Sr. Accountant"] + sorted(ABOVE_SR_ROLES)
                               if r in req.index])
            prod_r = req.loc[[r for r in PROD_ROLES if r in req.index]]
            req = pd.concat([prod_r,
                             pd.DataFrame([prod_r.sum(numeric_only=True)],
                                          index=[">>> SUBTOTAL AC1–GA II"]),
                             req.loc[[r for r in req.index if r not in PROD_ROLES]],
                             pd.DataFrame([req.sum(numeric_only=True)],
                                          index=[">>> TOTAL (incl. Sr+)"])])
            st.dataframe(req.style.format("{:,.1f}"), use_container_width=True)
            st.caption(
                f"Required HC = capacity-model hours ÷ {fd_p:,.0f} hrs per FTE. NJ virtual "
                "employees are included. Positive Δ = surplus."
            )

            st.markdown(f"**Hours & FTEs to move — {pod_f}** (invoices to AC1 · Sr+ hands down)")
            et_p = core["emp_task"].merge(
                core["factors"][[t_midx]].rename(columns={t_midx: "f"}),
                left_on="client", right_index=True, how="left")
            et_p = et_p[et_p["pod"] == pod_f].copy()
            et_p["cap_hrs"] = et_p["hours"].fillna(0) * et_p["f"].fillna(1.0) * et_p["uplift"]
            keeps_p = (et_p["type"] == "Other") | (et_p["ideal_role"] == "Sr. Accountant")
            shed_p = (~et_p["is_invoice_proc"]) & (
                et_p["role"].isin(ABOVE_SR_ROLES)
                | ((et_p["role"] == "Sr. Accountant") & ~keeps_p))
            inv_out = et_p[et_p["is_invoice_proc"]].groupby("role")["cap_hrs"].sum()
            inv_tix = et_p[et_p["is_invoice_proc"]].groupby("role")["tickets"].sum()
            sr_out = et_p[shed_p].groupby("role")["cap_hrs"].sum()
            dst_p = et_p.loc[shed_p, "ideal_role"].where(
                et_p.loc[shed_p, "ideal_role"].isin(PROD_ROLES + ["Sr. Accountant"]),
                "Sr. Accountant")
            sr_in = et_p.loc[shed_p, "cap_hrs"].groupby(dst_p).sum()
            mv_roles = [r for r in PROD_ROLES + ["Sr. Accountant"] + sorted(ABOVE_SR_ROLES)
                        if r in set(inv_out.index) | set(sr_out.index) | set(sr_in.index)]
            mv = pd.DataFrame({
                "Role": mv_roles,
                "Invoices/month → AC1": [float(inv_tix.get(r, 0.0)) for r in mv_roles],
                "Invoice hrs out": [float(inv_out.get(r, 0.0)) for r in mv_roles],
                "Invoice FTEs freed": [float(inv_out.get(r, 0.0)) / fd_p for r in mv_roles],
                "Sr+ hrs handed down": [float(sr_out.get(r, 0.0)) for r in mv_roles],
                "Sr+ FTEs freed": [float(sr_out.get(r, 0.0)) / fd_p for r in mv_roles],
                "Hrs received (ideal role)": [float(sr_in.get(r, 0.0)) for r in mv_roles],
                "FTEs to add": [float(sr_in.get(r, 0.0)) / fd_p for r in mv_roles],
            })
            mv = pd.concat([mv, pd.DataFrame([{"Role": ">>> TOTAL",
                                               **mv.select_dtypes("number").sum().to_dict()}])],
                           ignore_index=True)
            st.dataframe(mv.style.format({"Invoices/month → AC1": "{:,.0f}",
                                          "Invoice hrs out": "{:,.0f}",
                                          "Sr+ hrs handed down": "{:,.0f}",
                                          "Hrs received (ideal role)": "{:,.0f}",
                                          "Invoice FTEs freed": "{:,.2f}",
                                          "Sr+ FTEs freed": "{:,.2f}",
                                          "FTEs to add": "{:,.2f}"}),
                         use_container_width=True, hide_index=True)

            if is_hybrid and freed is not None and len(freed):
                fr_pod = freed[freed["pod"] == pod_f]
                if len(fr_pod):
                    st.markdown(f"**People freed by the redistribution — {pod_f}**")
                    st.caption(
                        "Their whole workload fits in colleagues of the same POD with room "
                        "(respecting each task's ideal role), so they become available for "
                        "relocation, new clients or a different role."
                    )
                    st.dataframe(fr_pod.style.format({"hours_released": "{:,.1f}"}),
                                 use_container_width=True, hide_index=True)

            sr_pod = sr_detail(core, p, t_midx)
            sr_pod = sr_pod[sr_pod["pod"] == pod_f]
            if len(sr_pod):
                st.markdown(f"**Sr. Accountant availability — {pod_f}**")
                free_h = float(sr_pod.loc[sr_pod["room_hrs"] > 0, "room_hrs"].sum())
                st.caption(
                    f"{len(sr_pod)} Srs · {int((sr_pod['status'] == '🟢 Available').sum())} with "
                    f"availability · {free_h:,.0f} free hrs/month "
                    f"(≈ {free_h / fd_p:,.1f} FTEs). Room = 7.5h × {p.working_days} days − Ops "
                    "Rhythm − the tasks they keep."
                )
                st.dataframe(
                    sr_pod[["sr", "direct_reports", "span_status", "ops_rhythm_hrs",
                            "kept_task_hrs", "room_hrs", "status", "clients_assigned",
                            "assigned_mrr"]].style.format(
                        {"ops_rhythm_hrs": "{:,.1f}", "kept_task_hrs": "{:,.1f}",
                         "room_hrs": "{:,.1f}", "assigned_mrr": "${:,.0f}"}),
                    use_container_width=True, hide_index=True)

            st.markdown(f"**Required HC by client — {pod_f}**")
            cli_req = required_hc(tdf, hrs_cols_p, p, by=["client"]).set_index("client")
            cli_req.columns = [c.replace("Hrs ", "Req HC ") for c in cli_req.columns]
            cm_p = core["client_master"].set_index("client")
            w_start = month_period(dict(core["months"])[core["months"][0][0]])[0]
            w_end = month_period(dict(core["months"])[core["months"][-1][0]])[1]
            flags = {}
            for cl in cli_req.index:
                if cl not in cm_p.index:
                    continue
                gl = pd.to_datetime(cm_p.loc[cl, "go_live"], errors="coerce")
                fsd = pd.to_datetime(cm_p.loc[cl, "final_service"], errors="coerce")
                if pd.notna(gl) and gl >= w_start:
                    flags[cl] = f"🆕 starts {gl:%b %d, %Y}"
                if pd.notna(fsd) and w_start <= fsd <= w_end:
                    flags[cl] = (flags.get(cl, "") + f" 🔚 ends {fsd:%b %d, %Y}").strip()
            new_cl = [c for c, f in flags.items() if "starts" in f]
            churn_cl = [c for c, f in flags.items() if "ends" in f]
            last_col = cli_req.columns[-1]
            head = pd.DataFrame([
                {"client": ">>> TOTAL POD (all clients)", **cli_req.sum(numeric_only=True).to_dict()},
                {"client": f">>> NEW clients ({len(new_cl)})",
                 **cli_req.loc[cli_req.index.isin(new_cl)].sum(numeric_only=True).to_dict()},
                {"client": f">>> CHURN clients ({len(churn_cl)})",
                 **cli_req.loc[cli_req.index.isin(churn_cl)].sum(numeric_only=True).to_dict()},
                {"client": ">>> TOTAL AFTER CHURN (last month)",
                 **{c: (cli_req[last_col].sum() if c == last_col else np.nan)
                    for c in cli_req.columns}},
            ]).set_index("client")
            body = cli_req.sort_values(cli_req.columns[0], ascending=False)
            body.index = [f"{c} {flags[c]}" if c in flags else c for c in body.index]
            st.dataframe(pd.concat([head, body]).style.format("{:,.2f}", na_rep="—"),
                         use_container_width=True, height=420)
            st.caption(
                f"All {len(body)} clients of the pod. Header rows: total, the new clients, the "
                "churning clients, and the total left in the last projected month (after churn)."
            )

        if emp_f != "All":
            emp_row = core["employees"][core["employees"]["email"] == emp_f]
            cap_e = (float(emp_row[f"cap_M{t_midx}"].iloc[0]) * p.working_days / core["wd_export"]
                     if len(emp_row) and pd.notna(emp_row[f"cap_M{t_midx}"].iloc[0]) else None)
            cap_txt = f" — monthly capacity ≈ {cap_e:,.0f} hrs" if cap_e else ""
            st.markdown(f"**Hours by client — {emp_f}**{cap_txt}")
            hrs_cols = [c for c in tdf.columns if str(c).startswith("Hrs ")]
            se = tdf.groupby("client").agg(
                tasks=("subtype", "count"), **{c: (c, "sum") for c in hrs_cols})
            se = se.sort_values(hrs_cols[0], ascending=False).reset_index()
            tot_se = se.select_dtypes("number").sum()
            se = pd.concat([se, pd.DataFrame([{"client": ">>> TOTAL", **tot_se.to_dict()}])],
                           ignore_index=True)
            st.dataframe(se.style.format({c: "{:,.1f}" for c in hrs_cols} | {"tasks": "{:,.0f}"}),
                         use_container_width=True, hide_index=True)
            st.caption("Total hours this person works per client, each month (all their tasks summed).")

        st.dataframe(tdf, use_container_width=True, hide_index=True, height=520)
        st.caption(
            f"{len(tdf):,} task rows. Hours are productive hours — directly comparable to a "
            "person's monthly capacity. Assigned invoice rows are priced at each person's goal "
            "pace and capped by their remaining capacity."
        )

        st.divider()
        njp = st.session_state.get("nj_plan")
        emp_out_x, assign_x, _, _, _ = employee_transition(core, cs, p, t_touch, t_mode, t_midx)
        # required HC by client (all pods, from the unfiltered active view)
        cli_role_x = tdf_full.groupby(["client", "role"])[hrs_cols_all].sum().reset_index()
        for c in hrs_cols_all:
            cli_role_x[c] = cli_role_x[c] / cli_role_x["role"].map(
                lambda r: role_cap_pd.get(r, med_cap_pd))
        client_req_x = cli_role_x.groupby("client")[hrs_cols_all].sum()
        client_req_x.columns = [c.replace("Hrs ", "Req HC ") for c in client_req_x.columns]
        client_req_x = client_req_x.sort_values(client_req_x.columns[0], ascending=False)
        sr_det_x = sr_detail(core, p, t_midx)
        pend_x, sr_after_x, _, cli_mv_x = sr_reorg(core, p, t_midx)
        xls = build_excel(summary, roles_df, cs, emp_out_x, assign_x, njp, task_cur, task_hyb, p,
                          client_roles=client_role_ftes(core, cs, p),
                          moves=moves, nj_roster=nj_roster,
                          pod_role_hc=pod_role, client_req_hc=client_req_x,
                          cur_moves=cur_moves, cur_njs=cur_njs,
                          pending=pend_x, sr_avail=sr_det_x, sr_after=sr_after_x,
                          sr_client_moves=cli_mv_x, freed_people=freed,
                          unclassified=core.get("unclassified_tasks"))
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            "⬇️ Download Excel (Summary + Roles + Client/Employee Transition + Task Detail)",
            data=xls,
            file_name=f"Hybrid_Transition_{t_touch.split()[0]}_{t_mode.split()[0]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        if c_dl2.button("🧾 Generate HTML report for managers"):
            from hybrid_report_html import build_manager_report
            with st.spinner("Building self-contained HTML report..."):
                st.session_state["html_report"] = build_manager_report(
                    core, p, t_touch, t_mode, t_midx, summary, roles_df, cs,
                    task_cur, task_hyb, moves, nj_roster, cur_moves, cur_njs,
                    pod_role, xls, freed=freed)
        if st.session_state.get("html_report"):
            st.download_button(
                "⬇️ Download HTML report (managers — self-contained, no app needed)",
                data=st.session_state["html_report"],
                file_name=f"Hybrid_Transition_Report_{t_touch.split()[0]}_{t_mode.split()[0]}.html",
                mime="text/html",
            )


if __name__ == "__main__":
    main()
