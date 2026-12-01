"""Capacity Overview — Hybrid Transition, by POD — report generator.

Builds ONE Excel workbook with a "Company_Total" sheet plus one sheet per
POD (same row structure as Capacity_Overview_Waterfall), comparing:

  - Baseline (today)
  - Hybrid — Hand-down ON   (Sr+ shed everything but Other/Sr-ideal work)
  - Hybrid — Hand-down OFF  (Sr+ keep today's tasks; only invoices move)

Required HC (FTEs) is computed end-to-end with the Hybrid tool's own
methodology (bottom-up, hours_shr anchored to Client_Role_Detail) — pods
reconcile exactly to the company total. Actual HC comes from the Actual HC
file (pod department) via core["hc_pod_role_by_month"] — projected month by
month from each person's Start Date (added) and Contract End Date (dropped),
NOT a flat "today" snapshot repeated across every month, and NOT from
core["employees"] (that one is sourced from the Employee_Level sheet of the
capacity export, a separate/stale snapshot).

  GUI :  python capacity_overview_by_pod.py
  CLI :  python capacity_overview_by_pod.py --cli --export <xlsx> --vol <xlsx> --hc <xlsx>
                                            [--month 2] [--touch "Medium Touch"] [--mode "Mixed AP"]
                                            --out <folder>
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

logging.getLogger("streamlit").setLevel(logging.ERROR)
os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")

SETTINGS_FILE = Path(__file__).with_name(".capacity_overview_by_pod.json")
TOUCHES = ["Medium Touch", "Low Touch"]
MODES = ["Mixed AP", "Full AP"]
DEFAULTS = {
    "export": "", "vol": "", "hc": "", "out": "",
    "touch": "Medium Touch", "mode": "Mixed AP", "month_idx": 1,
}


# --------------------------------------------------------------------------- #
# Pod-aware replica of hybrid_transition.role_scenarios — same formulas, same
# FTE convention (hours_shr / 7.5h x wd, anchored to crd_totals), just with
# `pod` added to every groupby so per-POD sheets reconcile exactly with the
# company-wide totals.
# --------------------------------------------------------------------------- #
def role_scenarios_by_pod(core, cs, p, hand_down=True):
    import pandas as pd
    import hybrid_transition as ht

    et = core["emp_task"]
    fac = core["factors"]
    months = core["months"]
    fte_div = ht.FTE_HOURS_PER_DAY * p.working_days
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in ht.SCENARIOS]

    inv_fte_by_month_pod = cs.groupby(["month_idx", "pod"])[[f"ac1_inv_fte_{k}" for k in keys]].sum()

    et = et.merge(fac, left_on="client", right_index=True, how="left")

    keeps_sr = (et["type"] == "Other") | (et["ideal_role"] == "Sr. Accountant")
    if hand_down:
        shed_mask = (~et["is_invoice_proc"]) & (
            et["role"].isin(ht.ABOVE_SR_ROLES)
            | ((et["role"] == "Sr. Accountant") & ~keeps_sr)
        )
    else:
        shed_mask = pd.Series(False, index=et.index)
    shed_dst = et.loc[shed_mask, "ideal_role"].where(
        et.loc[shed_mask, "ideal_role"].isin(ht.PROD_ROLES + ["Sr. Accountant"]),
        "Sr. Accountant")

    sr_dr = core.get("sr_direct_reports", {})
    sr_roster = core.get("sr_roster")
    ops_by_pod_total = {}
    if sr_roster is not None and len(sr_roster):
        for pod_, grp in sr_roster.groupby("pod"):
            ops_by_pod_total[pod_] = sum(
                ht.ops_rhythm_hours(sr_dr.get(e, 0), p.working_days) for e in grp["email"])

    rows = []
    for i, lbl in months:
        f = et[i].fillna(1.0)
        hours_m = et["hours_shr"] * f
        anchor = core["crd_totals"][i] / hours_m.sum() if hours_m.sum() > 0 else 1.0

        by_role = hours_m.groupby([et["pod"], et["role"]]).sum() * anchor
        inv_by_role = (hours_m[et["is_invoice_proc"]]
                       .groupby([et.loc[et["is_invoice_proc"], "pod"],
                                 et.loc[et["is_invoice_proc"], "role"]]).sum() * anchor)

        tix_m = et["tickets"].fillna(0) * f
        inv_tix_by_role = tix_m[et["is_invoice_proc"]].groupby(
            [et.loc[et["is_invoice_proc"], "pod"], et.loc[et["is_invoice_proc"], "role"]]).sum()

        shed_h = hours_m[shed_mask]
        shed_out_by_src = shed_h.groupby([et.loc[shed_mask, "pod"], et.loc[shed_mask, "role"]]).sum() * anchor
        shed_tix_by_src = tix_m[shed_mask].groupby(
            [et.loc[shed_mask, "pod"], et.loc[shed_mask, "role"]]).sum()
        recv_by_dst = shed_h.groupby([et.loc[shed_mask, "pod"], shed_dst]).sum() * anchor

        for (pod_, role) in sorted(by_role.index):
            h_cur = float(by_role.get((pod_, role), 0.0))
            h_inv = float(inv_by_role.get((pod_, role), 0.0))
            shed_out = float(shed_out_by_src.get((pod_, role), 0.0))
            recv = float(recv_by_dst.get((pod_, role), 0.0))
            if role in ht.ABOVE_SR_ROLES:
                remaining = (h_cur - h_inv) if not hand_down else 0.0
            elif role == "Sr. Accountant":
                remaining = (h_cur - h_inv - shed_out) + recv
            else:
                remaining = (h_cur - h_inv) + recv
            ops_role = ops_by_pod_total.get(pod_, 0.0) if role == "Sr. Accountant" else 0.0
            row = {
                "month_idx": i, "month": lbl, "pod": pod_, "role": role,
                "current_hrs": h_cur, "current_fte": h_cur / fte_div,
                "invoice_hrs_transferred": h_inv,
                "invoice_tix_transferred": float(inv_tix_by_role.get((pod_, role), 0.0)),
                "sr_hrs_transferred": shed_out,
                "sr_tix_transferred": float(shed_tix_by_src.get((pod_, role), 0.0)),
                "sr_hrs_received": recv,
                "ops_rhythm_hrs": ops_role,
                "hybrid_hour_workload": remaining,
            }
            for (touch, mode), k in zip(ht.SCENARIOS, keys):
                if role == "Accountant I":
                    if (i, pod_) in inv_fte_by_month_pod.index:
                        inv_people = float(inv_fte_by_month_pod.loc[(i, pod_), f"ac1_inv_fte_{k}"])
                    else:
                        inv_people = 0.0
                    new_inv_hrs = inv_people * p.ap_hours(mode) * p.working_days
                    spare = inv_people * p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
                    row[f"inv_people_{k}"] = inv_people
                    row[f"spare_inv_hrs_{k}"] = spare
                    row[f"new_inv_hrs_{k}"] = new_inv_hrs
                    row[f"hybrid_hrs_{k}"] = remaining + new_inv_hrs
                    row[f"hybrid_fte_{k}"] = (remaining + new_inv_hrs) / fte_div
                else:
                    row[f"hybrid_fte_{k}"] = (remaining + ops_role) / fte_div
                    row[f"new_inv_hrs_{k}"] = 0.0
                    row[f"inv_people_{k}"] = 0.0
                    row[f"spare_inv_hrs_{k}"] = 0.0
                    row[f"hybrid_hrs_{k}"] = remaining + ops_role
            rows.append(row)
    import pandas as pd
    out = pd.DataFrame(rows)
    for k in keys:
        out[f"delta_{k}"] = out[f"hybrid_fte_{k}"] - out["current_fte"]
    return out


# --------------------------------------------------------------------------- #
# Pod-aware, hand-down-aware replica of hybrid_transition.client_role_ftes.
# Same base numbers (current_hrs/current_fte are hand_down-invariant — they
# describe today's actual assignment). The one thing this function models
# that hand_down controls: whether above-Sr non-invoice hours fold into the
# client's own Sr row (hand_down=True, matches client_role_ftes today) or
# stay with the above-Sr role (hand_down=False, "Sr and above keep today's
# work"). Company/POD role-level totals (Company_Total / per-POD sheets)
# already carry the full Sr→ideal-role shed; this client view captures the
# part of hand-down that is meaningfully attributable to a single client.
# --------------------------------------------------------------------------- #
def client_role_ftes_hd(core, cs, p, hand_down=True):
    import numpy as np
    import pandas as pd
    import hybrid_transition as ht

    months = core["months"]
    fte_div = ht.FTE_HOURS_PER_DAY * p.working_days
    keys = [f"{t.split()[0]}-{m.split()[0]}" for t, m in ht.SCENARIOS]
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
            "invoices_month_out": invt, "invoice_hrs_out": invh,
            "remaining_hrs": cur - invh,
        })
        df = df.merge(
            cs[cs["month_idx"] == i][["client"] + [f"ac1_inv_fte_{k}" for k in keys]],
            on="client", how="left")
        ac1 = df["role"] == "Accountant I"
        above = df["role"].isin(ht.ABOVE_SR_ROLES)
        sr = df["role"] == "Sr. Accountant"
        if hand_down:
            sr_add = df.loc[above].groupby("client")["remaining_hrs"].sum()
            sr_extra = df["client"].map(sr_add).fillna(0.0).where(sr, 0.0)
            eff_remaining = df["remaining_hrs"].where(~above, 0.0) + sr_extra
        else:
            sr_add = pd.Series(dtype=float)
            eff_remaining = df["remaining_hrs"]
        for (touch, mode), k in zip(ht.SCENARIOS, keys):
            hyb = eff_remaining / fte_div
            inv_fte = df[f"ac1_inv_fte_{k}"].fillna(0.0)
            absorb = inv_fte * p.other_hours(mode) * p.working_days * (1 - p.shrinkage)
            leftover = (eff_remaining - absorb).clip(lower=0)
            df[f"hybrid_fte_{k}"] = np.where(ac1, inv_fte + leftover / fte_div, hyb)
        if hand_down and len(sr_add):
            missing = sr_add.index.difference(df.loc[sr, "client"])
            if len(missing):
                add = pd.DataFrame({
                    "client": list(missing), "role": "Sr. Accountant",
                    "month_idx": i, "month": lbl,
                    "current_hrs": 0.0, "current_fte": 0.0,
                    "invoices_month_out": 0.0, "invoice_hrs_out": 0.0, "remaining_hrs": 0.0,
                })
                for k in keys:
                    add[f"hybrid_fte_{k}"] = sr_add.loc[list(missing)].values / fte_div
                df = pd.concat([df, add], ignore_index=True)
        frames.append(df.drop(columns=[f"ac1_inv_fte_{k}" for k in keys], errors="ignore"))
    return pd.concat(frames, ignore_index=True)


def sr_shed_destination_by_pod(core, p):
    """Hours a Sr. Accountant must stop doing (not Other, not Sr-ideal),
    by (month, pod, destination role) — only Sr as the SOURCE (excludes the
    above-Sr roles, which are tracked separately). Hand-down ON only; OFF is
    always zero by definition."""
    import pandas as pd
    import hybrid_transition as ht

    et = core["emp_task"].merge(core["factors"], left_on="client", right_index=True, how="left")
    keeps_sr = (et["type"] == "Other") | (et["ideal_role"] == "Sr. Accountant")
    sr_shed_mask = (~et["is_invoice_proc"]) & (et["role"] == "Sr. Accountant") & (~keeps_sr)
    shed_dst = et.loc[sr_shed_mask, "ideal_role"].where(
        et.loc[sr_shed_mask, "ideal_role"].isin(ht.PROD_ROLES + ["Sr. Accountant"]), "Sr. Accountant")

    rows = []
    for i, lbl in core["months"]:
        f = et[i].fillna(1.0)
        hours_m = et["hours_shr"] * f
        anchor = core["crd_totals"][i] / hours_m.sum() if hours_m.sum() > 0 else 1.0
        sr_shed_h = hours_m[sr_shed_mask] * anchor
        g = sr_shed_h.groupby([et.loc[sr_shed_mask, "pod"], shed_dst]).sum()
        for (pod_, dst), h in g.items():
            rows.append({"month_idx": i, "pod": pod_, "dst_role": dst, "hours": float(h)})
    return pd.DataFrame(rows, columns=["month_idx", "pod", "dst_role", "hours"])


# --------------------------------------------------------------------------- #
# Report pipeline                                                            #
# --------------------------------------------------------------------------- #
def read_month_labels(export_path: str):
    import pandas as pd
    from hybrid_transition import parse_months
    crd = pd.read_excel(export_path, sheet_name="Client_Role_Detail", nrows=1)
    return parse_months(crd)


def generate_report(cfg: dict, log=print) -> dict:
    import pandas as pd
    import hybrid_transition as ht
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    export, vol, hc = cfg["export"], cfg["vol"], cfg["hc"]
    for label, path in (("Capacity export", export), ("Volume/AHT", vol), ("Actual HC", hc)):
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"{label} file not found: {path or '(empty)'}")

    p = ht.Params()
    touch, mode = cfg["touch"], cfg["mode"]
    key = f"{touch.split()[0]}-{mode.split()[0]}"

    log("Loading workbooks and deriving the model core...")
    core = ht.build_core(export, vol, hc)
    months = core["months"]
    month_idxs = [i for i, _ in months]
    month_labels = [l.split('(')[1].rstrip(')') for _, l in months]
    m_idx = int(cfg["month_idx"])
    if m_idx not in month_idxs:
        m_idx = month_idxs[0]

    log("Scenario math (clients and roles)...")
    cs = ht.client_scenarios(core, p)

    log(f"Role scenarios by POD ({touch} / {mode}, hand-down ON)...")
    rON = role_scenarios_by_pod(core, cs, p, hand_down=True)
    log(f"Role scenarios by POD ({touch} / {mode}, hand-down OFF)...")
    rOFF = role_scenarios_by_pod(core, cs, p, hand_down=False)

    log("Sr. Accountant hand-down destinations...")
    sr_dst = sr_shed_destination_by_pod(core, p)
    DST_ROLES = sorted(sr_dst["dst_role"].unique().tolist(),
                       key=lambda r: {"Accountant I": 0, "Accountant II": 1,
                                      "General Accountant": 2, "General Accountant II": 3,
                                      "Sr. Accountant": 4}.get(r, 9))

    log("Client-level FTEs (hand-down ON / OFF)...")
    cliON = client_role_ftes_hd(core, cs, p, hand_down=True)
    cliOFF = client_role_ftes_hd(core, cs, p, hand_down=False)
    client_pod = core["client_master"][["client", "pod"]].drop_duplicates("client")
    cliON = cliON.merge(client_pod, on="client", how="left")
    cliOFF = cliOFF.merge(client_pod, on="client", how="left")

    GA_COMBINED = ["General Accountant", "General Accountant II"]
    AC1_SR = ["Accountant I", "Accountant II"] + GA_COMBINED + ["Sr. Accountant"]
    ROLE_ROWS = [("Accountant I", "ac1"), ("Accountant II", "ac2"), (None, "ga"), ("Sr. Accountant", "sr")]

    REQ = {
        "Baseline (today)": {"df": rON, "hrs_col": "current_hrs", "fte_col": "current_fte"},
        "Hybrid — Hand-down ON": {"df": rON, "hrs_col": f"hybrid_hrs_{key}", "fte_col": f"hybrid_fte_{key}"},
        "Hybrid — Hand-down OFF": {"df": rOFF, "hrs_col": f"hybrid_hrs_{key}", "fte_col": f"hybrid_fte_{key}"},
    }
    SCEN_NAMES = list(REQ.keys())

    # Actual HC MUST come from the Actual HC file (pod department) via
    # core["hc_pod_role_by_month"] — NOT core["employees"] (that one is
    # sourced from the Employee_Level sheet of the capacity EXPORT, a
    # separate/stale snapshot that does not reconcile with the real roster).
    # Projected per month: someone is counted in from their Start Date and
    # dropped from their Contract End Date, so future hires/departures
    # already on the HC file land on the month they actually take effect
    # instead of being frozen at today's snapshot for every month.
    ACTUAL_HC_BY_MONTH = core.get("hc_pod_role_by_month") or {i: core["hc_pod_role"] for i in month_idxs}
    ACTUAL_HC = pd.DataFrame(
        [{"month_idx": i, "pod": pod_, "role": role_, "n": n}
         for i, pr in ACTUAL_HC_BY_MONTH.items() for (pod_, role_), n in pr.items()]
    )
    PODS = sorted(ACTUAL_HC["pod"].dropna().unique().tolist(), key=lambda s: (len(s), s))
    ALL_TASK_PODS = sorted(rON["pod"].dropna().unique().tolist())
    EXTRA_PODS = [pd_ for pd_ in ALL_TASK_PODS if pd_ not in PODS]
    ALL_ROLES = sorted(rON["role"].unique().tolist())

    def _as_pod_list(pod):
        return pod if isinstance(pod, (list, tuple, set)) else [pod]

    def series_for(scenario, pod, role_list, col_kind):
        cfg_s = REQ[scenario]
        df = cfg_s["df"]
        col = cfg_s["hrs_col"] if col_kind == "hrs" else cfg_s["fte_col"]
        pods = _as_pod_list(pod)
        sub = df[df["pod"].isin(pods) & df["role"].isin(role_list)]
        g = sub.groupby("month_idx")[col].sum()
        return {i: float(g.get(i, 0.0)) for i in month_idxs}

    def vals_from_dict(d):
        return [round(d.get(i, 0.0), 1) for i in month_idxs]

    def const(v):
        return [round(v, 1)] * len(month_idxs)

    wb = Workbook()
    wb.remove(wb.active)

    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=11)
    grp_fill = PatternFill("solid", fgColor="D9E1F2")
    grp_font = Font(bold=True, size=11)
    sub_font = Font(italic=True, color="404040")
    scen_fill = {"Baseline (today)": PatternFill("solid", fgColor="F2F2F2"),
                 "Hybrid — Hand-down ON": PatternFill("solid", fgColor="E2EFDA"),
                 "Hybrid — Hand-down OFF": PatternFill("solid", fgColor="FCE4D6")}
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ncols = 2 + len(month_idxs)

    def build_sheet(ws, title, pod, show_clients=False):
        r = 1
        ws.cell(r, 1, title).font = Font(bold=True, size=13)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
        r += 1
        ws.cell(r, 1, f"{touch} · {mode} · same formulas/FTE convention across every sheet "
                      "(hours_shr / 7.5h×wd, anchored to Client_Role_Detail) — pods reconcile "
                      "exactly to Company_Total").font = Font(italic=True, size=9, color="808080")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
        r += 2

        ws.cell(r, 1, "Metric").font = hdr_font
        ws.cell(r, 1).fill = hdr_fill
        ws.cell(r, 2, "Scenario").font = hdr_font
        ws.cell(r, 2).fill = hdr_fill
        for j, lbl in enumerate(month_labels):
            c = ws.cell(r, 3 + j, lbl)
            c.font = hdr_font
            c.fill = hdr_fill
            c.alignment = Alignment(horizontal="center")
        r += 1
        first_data_row = r

        def write_group_title(text):
            nonlocal r
            c = ws.cell(r, 1, text)
            c.font = grp_font
            c.fill = grp_fill
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
            r += 1

        def write_rows(label, rowvals_by_scenario, bold=False, is_delta=False):
            nonlocal r
            for sname, rowvals in rowvals_by_scenario:
                c0 = ws.cell(r, 1, label)
                c1 = ws.cell(r, 2, sname)
                c0.font = Font(bold=True) if bold else sub_font
                c1.font = Font(bold=True) if bold else sub_font
                c0.fill = scen_fill[sname]
                c1.fill = scen_fill[sname]
                for j, v in enumerate(rowvals):
                    cell = ws.cell(r, 3 + j, v)
                    cell.number_format = "#,##0.0"
                    cell.fill = scen_fill[sname]
                    cell.border = border
                    if is_delta:
                        cell.font = Font(color="C00000", bold=bold) if v < 0 else Font(color="006100", bold=bold)
                c0.border = border
                c1.border = border
                r += 1

        write_group_title("━ Required Hours (total, all roles incl. above-Sr)")
        write_rows("Required Hours", [(s, vals_from_dict(series_for(s, pod, ALL_ROLES, "hrs"))) for s in SCEN_NAMES], bold=True)
        r += 1

        write_group_title("━ Required HC (FTEs) — AC1 → Sr")
        write_rows("Required HC (FTEs) — total", [(s, vals_from_dict(series_for(s, pod, AC1_SR, "fte"))) for s in SCEN_NAMES], bold=True)
        role_series = {}
        for label, rkey in ROLE_ROWS:
            role_list = GA_COMBINED if label is None else [label]
            disp = "General Accountant (+GA II)" if label is None else label
            role_series[rkey] = {s: series_for(s, pod, role_list, "fte") for s in SCEN_NAMES}
            write_rows(f"  · {disp}", [(s, vals_from_dict(role_series[rkey][s])) for s in SCEN_NAMES])
        r += 1

        pods_here = _as_pod_list(pod)
        act_sub = ACTUAL_HC[ACTUAL_HC["pod"].isin(pods_here)]

        def actual_series(role_list):
            if act_sub.empty:
                return {i: 0 for i in month_idxs}
            g = act_sub[act_sub["role"].isin(role_list)].groupby("month_idx")["n"].sum()
            return {i: int(g.get(i, 0)) for i in month_idxs}

        act_ac1 = actual_series(["Accountant I"])
        act_ac2 = actual_series(["Accountant II"])
        act_ga = actual_series(GA_COMBINED)
        act_sr = actual_series(["Sr. Accountant"])
        act_tot = {i: act_ac1[i] + act_ac2[i] + act_ga[i] + act_sr[i] for i in month_idxs}

        def series_vals(d):
            return [d.get(i, 0) for i in month_idxs]

        def write_single_row(label, rowvals, bold=False):
            nonlocal r
            c0 = ws.cell(r, 1, label)
            c1 = ws.cell(r, 2, "(same for every scenario)")
            c0.font = Font(bold=True) if bold else sub_font
            c1.font = Font(italic=True, size=9, color="808080")
            for j, v in enumerate(rowvals):
                cell = ws.cell(r, 3 + j, v)
                cell.number_format = "#,##0"
                cell.border = border
            c0.border = border
            c1.border = border
            r += 1

        write_group_title("━ Actual HC (real roster, projected month by month from Start Date / "
                          "Contract End Date — same for every scenario, shown once)")
        write_single_row("Actual HC — total", series_vals(act_tot), bold=True)
        write_single_row("  · Accountant I (actual)", series_vals(act_ac1))
        write_single_row("  · Accountant II (actual)", series_vals(act_ac2))
        write_single_row("  · General Acc. (actual, +GA II)", series_vals(act_ga))
        write_single_row("  · Sr. Accountant (actual)", series_vals(act_sr))
        r += 1

        write_group_title("━ HC Δ (Actual − Required) — positive = surplus/freed, negative = short")

        def delta_rows(act_series, rkey):
            return [(s, [round(act_series.get(i, 0) - role_series[rkey][s].get(i, 0.0), 1)
                        for i in month_idxs]) for s in SCEN_NAMES]

        tot_delta = [(s, [round(act_tot.get(i, 0) - v, 1)
                          for i, v in zip(month_idxs, vals_from_dict(series_for(s, pod, AC1_SR, "fte")))])
                     for s in SCEN_NAMES]
        write_rows("HC Δ — total", tot_delta, bold=True, is_delta=True)
        write_rows("  · Δ Accountant I", delta_rows(act_ac1, "ac1"), is_delta=True)
        write_rows("  · Δ Accountant II", delta_rows(act_ac2, "ac2"), is_delta=True)
        write_rows("  · Δ General Accountant (+GA II)", delta_rows(act_ga, "ga"), is_delta=True)
        write_rows("  · Δ Sr. Accountant", delta_rows(act_sr, "sr"), is_delta=True)
        r += 1

        write_group_title("━ Hybrid-specific: what moves under each scenario (n/a for Baseline)")
        hyb_only = [s for s in SCEN_NAMES if s != "Baseline (today)"]

        def hyb_series(s, col):
            cfg_s = REQ[s]
            df = cfg_s["df"]
            pods = _as_pod_list(pod)
            sub = df[df["pod"].isin(pods)]
            g = sub.groupby("month_idx")[col].sum()
            return {i: float(g.get(i, 0.0)) for i in month_idxs}

        write_rows("Invoice hours moved to AC1 (goal-based)",
                   [(s, vals_from_dict(hyb_series(s, "invoice_hrs_transferred"))) for s in hyb_only])
        write_rows("Sr+ hours handed down to ideal role",
                   [(s, vals_from_dict(hyb_series(s, "sr_hrs_transferred"))) for s in hyb_only])

        # destination breakdown of Sr. Accountant's OWN shed hours (excludes
        # above-Sr, tracked in the total above but not split by destination
        # here) — Hand-down ON only; OFF is zero by definition.
        pods_here_dst = _as_pod_list(pod)
        sub_dst = sr_dst[sr_dst["pod"].isin(pods_here_dst)]
        for dst_role in DST_ROLES:
            on_vals = {}
            for i in month_idxs:
                m = sub_dst[(sub_dst["month_idx"] == i) & (sub_dst["dst_role"] == dst_role)]
                on_vals[i] = float(m["hours"].sum())
            write_rows(f"  · Sr. Accountant → {dst_role}",
                      [("Hybrid — Hand-down ON", vals_from_dict(on_vals)),
                       ("Hybrid — Hand-down OFF", const(0.0))])

        if show_clients:
            r += 1
            write_group_title("━ Required FTE by Client — Baseline vs Hybrid ON vs Hybrid OFF "
                              "(AC1→Sr; above-Sr fold into Sr row is the hand-down component "
                              "this client view can attribute to one client)")
            pods_here = _as_pod_list(pod)
            cli_pod_on = cliON[cliON["pod"].isin(pods_here)]
            cli_pod_off = cliOFF[cliOFF["pod"].isin(pods_here)]
            clients_here = sorted(cli_pod_on["client"].dropna().unique().tolist())
            # order by Baseline FTE at the selected month, richest first
            order_key = (cli_pod_on[cli_pod_on["month_idx"] == m_idx]
                        .groupby("client")["current_fte"].sum())
            clients_here = sorted(clients_here, key=lambda c: -order_key.get(c, 0.0))
            for client in clients_here:
                cb = cli_pod_on[cli_pod_on["client"] == client]
                co = cli_pod_off[cli_pod_off["client"] == client]
                base_series = cb.groupby("month_idx")["current_fte"].sum()
                on_series = cb.groupby("month_idx")[f"hybrid_fte_{key}"].sum()
                off_series = co.groupby("month_idx")[f"hybrid_fte_{key}"].sum()
                rowvals = [
                    ("Baseline (today)", [round(float(base_series.get(i, 0.0)), 1) for i in month_idxs]),
                    ("Hybrid — Hand-down ON", [round(float(on_series.get(i, 0.0)), 1) for i in month_idxs]),
                    ("Hybrid — Hand-down OFF", [round(float(off_series.get(i, 0.0)), 1) for i in month_idxs]),
                ]
                write_rows(client, rowvals)

        ws.column_dimensions["A"].width = 42
        ws.column_dimensions["B"].width = 22
        for j in range(len(month_idxs)):
            ws.column_dimensions[get_column_letter(3 + j)].width = 14
        ws.freeze_panes = f"C{first_data_row}"

    # Company_Total must cover every pod seen in EITHER source (task data or
    # the Actual HC file) — some pods are HC-only (e.g. a pod split that the
    # capacity export hasn't picked up yet: "Pod 10A" exists in the HC file
    # but its task rows still say "Pod 10"). Filtering by task-pods alone
    # silently dropped those people from the Actual HC total.
    ALL_PODS_UNION = sorted(set(ALL_TASK_PODS) | set(PODS), key=lambda s: (len(s), s))
    mismatched = sorted(set(PODS) - set(ALL_TASK_PODS))
    if mismatched:
        log(f"WARNING: pod(s) in the Actual HC file with no matching task data yet "
            f"(the capacity export's POD field hasn't caught up): {mismatched}. "
            f"Their Actual HC still counts in Company_Total; their Required side will "
            f"show as 0 until the export is regenerated with the new pod split.")

    log("Building Company_Total...")
    ws_company = wb.create_sheet("Company_Total")
    build_sheet(ws_company, "Capacity Overview — Hybrid Transition — COMPANY TOTAL", ALL_PODS_UNION)

    for pod in PODS:
        log(f"Building {pod}...")
        ws = wb.create_sheet(pod.replace(" ", "_"))
        build_sheet(ws, f"Capacity Overview — Hybrid Transition — {pod}", pod, show_clients=True)

    log("Building Clients...")
    ws_clients = wb.create_sheet("Clients")
    ws_clients.cell(1, 1, "All Clients — Productive Hours (Processing + Review) and FTE by Month (Baseline)").font = \
        Font(bold=True, size=13)
    ws_clients.merge_cells(start_row=1, start_column=1, end_row=1, end_column=2 + 2 * len(month_idxs))
    ws_clients.cell(2, 1, "Baseline (today, actual assignment) · Hours = Processing + Review productive hours "
                         "(hours_shr, uplift-adjusted) · FTE = Hours ÷ (7.5h × working days)").font = \
        Font(italic=True, size=9, color="808080")
    ws_clients.merge_cells(start_row=2, start_column=1, end_row=2, end_column=2 + 2 * len(month_idxs))
    hr = 4
    ws_clients.cell(hr, 1, "Client").font = hdr_font
    ws_clients.cell(hr, 1).fill = hdr_fill
    ws_clients.cell(hr, 2, "Pod").font = hdr_font
    ws_clients.cell(hr, 2).fill = hdr_fill
    for j, lbl in enumerate(month_labels):
        c = ws_clients.cell(hr, 3 + j, f"Hours — {lbl}")
        c.font = hdr_font; c.fill = hdr_fill; c.alignment = Alignment(horizontal="center")
    off = 3 + len(month_idxs)
    for j, lbl in enumerate(month_labels):
        c = ws_clients.cell(hr, off + j, f"FTE — {lbl}")
        c.font = hdr_font; c.fill = hdr_fill; c.alignment = Alignment(horizontal="center")
    ws_clients.freeze_panes = f"C{hr + 1}"

    cli_hrs = cliON.groupby(["client", "pod", "month_idx"])["current_hrs"].sum().reset_index()
    cli_fte = cliON.groupby(["client", "pod", "month_idx"])["current_fte"].sum().reset_index()
    order_key_all = (cliON[cliON["month_idx"] == m_idx].groupby("client")["current_hrs"].sum())
    all_clients = sorted(cliON["client"].dropna().unique().tolist(), key=lambda c: -order_key_all.get(c, 0.0))
    row = hr + 1
    for client in all_clients:
        pod_val = client_pod.set_index("client")["pod"].get(client, "")
        ws_clients.cell(row, 1, client)
        ws_clients.cell(row, 2, pod_val if isinstance(pod_val, str) else "")
        hg = cli_hrs[cli_hrs["client"] == client].set_index("month_idx")["current_hrs"]
        fg = cli_fte[cli_fte["client"] == client].set_index("month_idx")["current_fte"]
        for j, i in enumerate(month_idxs):
            ws_clients.cell(row, 3 + j, round(float(hg.get(i, 0.0)), 1)).number_format = "#,##0.0"
            ws_clients.cell(row, off + j, round(float(fg.get(i, 0.0)), 1)).number_format = "#,##0.0"
        row += 1
    ws_clients.column_dimensions["A"].width = 32
    ws_clients.column_dimensions["B"].width = 10
    for j in range(2 * len(month_idxs)):
        ws_clients.column_dimensions[get_column_letter(3 + j)].width = 13

    if EXTRA_PODS:
        ws = wb.create_sheet("Unassigned_or_NewClient")
        build_sheet(ws, "Capacity Overview — Hybrid Transition — Unassigned / New-client leftover "
                        "(" + ", ".join(EXTRA_PODS) + ")", EXTRA_PODS)

    out_dir = Path(cfg["out"]) if cfg.get("out") else Path(export).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    tag = f"{touch.split()[0]}_{mode.split()[0]}"
    out_path = out_dir / f"Capacity_Overview_Hybrid_byPOD_{tag}_{stamp}.xlsx"
    wb.save(out_path)
    log(f"Report saved: {out_path}")
    return {"xlsx": str(out_path)}


def open_path(path: str):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.run(["open", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# GUI                                                                         #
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
    root.title("Capacity Overview — Hybrid Transition by POD")
    root.geometry("760x560")
    try:
        ttk.Style().theme_use("vista")
    except Exception:
        pass

    V = {}
    for k, v in cfg.items():
        if isinstance(v, int):
            V[k] = tk.IntVar(value=v)
        else:
            V[k] = tk.StringVar(value=v)
    month_labels = {}
    month_var = tk.StringVar(value="")

    main = ttk.Frame(root, padding=12)
    main.pack(fill="both", expand=True)
    ttk.Label(main, text="Capacity Overview — Hybrid Transition by POD", font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(main, text="Pick the three inputs, the month, the invoice scenario and the output "
                         "folder — one workbook comes out with a Company_Total sheet and one "
                         "sheet per POD (Baseline vs Hybrid ON vs Hybrid OFF).",
              foreground="#555", wraplength=720, justify="left").pack(anchor="w", pady=(0, 10))

    ff = ttk.LabelFrame(main, text="Input files", padding=10)
    ff.pack(fill="x")
    ff.columnconfigure(1, weight=1)

    def load_months():
        try:
            months = read_month_labels(V["export"].get())
        except Exception:
            months = []
        month_labels.clear()
        for idx, lbl in months:
            month_labels[lbl] = idx
        combo["values"] = list(month_labels.keys())
        if month_labels:
            wanted = cfg.get("month_idx", 1)
            match = next((lbl for lbl, i in month_labels.items() if i == wanted), None)
            month_var.set(match or list(month_labels.keys())[0])

    def pick_file(var, title):
        def _do():
            init = str(Path(var.get()).parent) if var.get() else ""
            path = filedialog.askopenfilename(title=title, initialdir=init or None,
                                              filetypes=[("Excel", "*.xlsx *.xlsm"), ("All", "*.*")])
            if path:
                var.set(path)
                if var is V["export"]:
                    load_months()
        return _do

    rows = [("Capacity projection export", "export"),
            ("Volume / AHT input", "vol"),
            ("Actual HC (Weekly Report)", "hc")]
    for i, (label, key) in enumerate(rows):
        ttk.Label(ff, text=label).grid(row=i, column=0, sticky="w", pady=3)
        ttk.Entry(ff, textvariable=V[key]).grid(row=i, column=1, sticky="ew", padx=6)
        ttk.Button(ff, text="Browse…", command=pick_file(V[key], label)).grid(row=i, column=2)

    pf = ttk.LabelFrame(main, text="Scenario", padding=10)
    pf.pack(fill="x", pady=(10, 0))
    ttk.Label(pf, text="Month").grid(row=0, column=0, sticky="w", pady=3)
    combo = ttk.Combobox(pf, textvariable=month_var, state="readonly", width=28)
    combo.grid(row=0, column=1, sticky="w", padx=6)
    ttk.Label(pf, text="Touch").grid(row=1, column=0, sticky="w", pady=3)
    ttk.Combobox(pf, textvariable=V["touch"], values=TOUCHES, state="readonly", width=28).grid(
        row=1, column=1, sticky="w", padx=6)
    ttk.Label(pf, text="AP Mode").grid(row=2, column=0, sticky="w", pady=3)
    ttk.Combobox(pf, textvariable=V["mode"], values=MODES, state="readonly", width=28).grid(
        row=2, column=1, sticky="w", padx=6)

    of = ttk.LabelFrame(main, text="Output folder", padding=10)
    of.pack(fill="x", pady=(10, 0))
    of.columnconfigure(0, weight=1)
    ttk.Entry(of, textvariable=V["out"]).grid(row=0, column=0, sticky="ew", padx=(0, 6))

    def pick_out():
        path = filedialog.askdirectory(title="Choose the output folder",
                                       initialdir=V["out"].get() or None)
        if path:
            V["out"].set(path)

    ttk.Button(of, text="Browse…", command=pick_out).grid(row=0, column=1)

    log_box = tk.Text(main, height=10, wrap="word", state="disabled",
                      background="#f7f7f7", relief="flat")
    log_box.pack(fill="both", expand=True, pady=(10, 0))

    def log(msg):
        def _do():
            log_box.configure(state="normal")
            log_box.insert("end", msg + "\n")
            log_box.see("end")
            log_box.configure(state="disabled")
        root.after(0, _do)

    btns = ttk.Frame(main)
    btns.pack(fill="x", pady=(10, 0))
    gen_btn = ttk.Button(btns, text="Generate report")
    gen_btn.pack(side="left")
    open_btn = ttk.Button(btns, text="Open report", state="disabled")
    open_btn.pack(side="left", padx=6)
    folder_btn = ttk.Button(btns, text="Open folder", state="disabled")
    folder_btn.pack(side="left")

    result = {}

    def on_generate():
        if not month_labels:
            messagebox.showerror("Missing month", "Pick the Capacity export first so the month list loads.")
            return
        if not V["out"].get():
            messagebox.showerror("Missing output folder", "Choose an output folder.")
            return
        gen_btn.configure(state="disabled")
        open_btn.configure(state="disabled")
        folder_btn.configure(state="disabled")
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")

        def work():
            try:
                cfg2 = dict(cfg)
                for k in ("export", "vol", "hc", "out", "touch", "mode"):
                    cfg2[k] = V[k].get()
                cfg2["month_idx"] = month_labels.get(month_var.get(), 1)
                SETTINGS_FILE.write_text(json.dumps(cfg2), encoding="utf-8")
                res = generate_report(cfg2, log=log)
                result.update(res)
                log("✔ Done.")
                root.after(0, lambda: (open_btn.configure(state="normal"),
                                       folder_btn.configure(state="normal")))
            except Exception:
                log("✖ Failed:\n" + traceback.format_exc())
            finally:
                root.after(0, lambda: gen_btn.configure(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    gen_btn.configure(command=on_generate)
    open_btn.configure(command=lambda: open_path(result.get("xlsx", "")))
    folder_btn.configure(command=lambda: open_path(str(Path(result.get("xlsx", ".")).parent)))

    if V["export"].get():
        load_months()
    log("Select the three input files, the scenario, and an output folder, then press Generate.")
    root.mainloop()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Generate the Capacity Overview — Hybrid by POD report")
    ap.add_argument("--cli", action="store_true", help="run without the GUI")
    ap.add_argument("--export"); ap.add_argument("--vol"); ap.add_argument("--hc")
    ap.add_argument("--out"); ap.add_argument("--month", type=int)
    ap.add_argument("--touch", choices=TOUCHES); ap.add_argument("--mode", choices=MODES)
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
    for src, key in [(a.export, "export"), (a.vol, "vol"), (a.hc, "hc"), (a.out, "out"),
                     (a.month, "month_idx"), (a.touch, "touch"), (a.mode, "mode")]:
        if src is not None:
            cfg[key] = src
    generate_report(cfg, log=print)


if __name__ == "__main__":
    main()
