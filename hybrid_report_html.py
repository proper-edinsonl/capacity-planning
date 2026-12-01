"""Standalone HTML report for managers — generated from hybrid_transition.py.

Self-contained single file: overview one-pager, per-POD insights, read-only
task-detail viewer with filters, dictionary/how-to, and the full Excel
embedded as a download. No server needed — open in any browser.
"""

import base64
import json
from datetime import datetime

import numpy as np
import pandas as pd


ROLE_ORDER = ["Accountant I", "Accountant II", "General Accountant",
              "General Accountant II", "Sr. Accountant",
              "Principal Accountant", "Assistant Manager", "Accounting Manager"]


def _role_rank(role):
    return ROLE_ORDER.index(role) if role in ROLE_ORDER else len(ROLE_ORDER)


def _intern(series, table):
    out = []
    for v in series.fillna(""):
        v = str(v)
        if v not in table:
            table[v] = len(table)
        out.append(table[v])
    return out


def _pack_tasks(df, months, manager_by_email, lookups):
    hrs_cols = [f"Hrs {lbl}" for _, lbl in months]
    vol_cols = [f"Vol {lbl}" for _, lbl in months]
    mgr = df["email"].astype(str).str.strip().str.lower().map(manager_by_email).fillna("")
    rows = []
    packed = zip(
        _intern(df["pod"], lookups), _intern(df["email"], lookups), _intern(mgr, lookups),
        _intern(df["role"], lookups), _intern(df.get("ideal_role", pd.Series("", index=df.index)), lookups),
        _intern(df["client"], lookups), _intern(df["type"], lookups),
        _intern(df["subtype"], lookups), _intern(df["pms"], lookups),
        _intern(df["activity"], lookups),
        df["aht_min"].fillna(0).round(1),
        *[df[c].fillna(0).round(1) for c in vol_cols],
        *[df[c].fillna(0).round(1) for c in hrs_cols],
    )
    for tup in packed:
        rows.append(list(tup))
    return rows


def build_manager_report(core, p, touch, mode, month_idx, summary, roles_df, cs,
                         task_cur, task_hyb, moves, nj_roster, cur_moves, cur_njs,
                         pod_role_hc, excel_bytes, freed=None, hand_down: bool = True) -> str:
    months = core["months"]
    month_labels = [lbl for _, lbl in months]
    sel_label = dict(months)[month_idx]
    key = f"{touch.split()[0]}-{mode.split()[0]}"
    keys = ["Medium-Full", "Medium-Mixed", "Low-Full", "Low-Mixed"]
    fte_div = 7.5 * p.working_days

    # Actual HC projected AT the focus month (month_idx) — people already on
    # the HC file are added from their Start Date and dropped from their
    # Contract End Date, instead of freezing everyone at today's snapshot.
    hc_by_role_m = core.get("hc_by_role_by_month", {}).get(month_idx, core["hc_by_role"])
    hc_pod_role_m = core.get("hc_pod_role_by_month", {}).get(month_idx, core["hc_pod_role"])

    # ------------------------------------------------------------- overview
    rsel = roles_df[roles_df["month_idx"] == month_idx]
    hours_today = float(rsel["current_hrs"].sum())
    fte_today = float(rsel["current_fte"].sum())
    actual_hc = int(sum(hc_by_role_m.values()))
    inv_moved = float(rsel.loc[rsel["role"] != "Accountant I", "invoice_tix_transferred"].sum())
    inv_ac1 = float(rsel.loc[rsel["role"] == "Accountant I", "invoice_tix_transferred"].sum())

    PROD_SET = {"Accountant I", "Accountant II", "General Accountant", "General Accountant II"}
    ABOVE_SR = {"Assistant Manager", "Principal Accountant", "Accounting Manager"}
    prod_set = PROD_SET
    fte_by_month_prod = (roles_df[roles_df["role"].isin(prod_set)]
                         .groupby(["month_idx", "month"])
                         [["current_fte"] + [f"hybrid_fte_{k}" for k in keys]]
                         .sum().reset_index().sort_values("month_idx"))
    fte_table_prod = [
        [r["month"], round(r["current_fte"], 1)] + [round(r[f"hybrid_fte_{k}"], 1) for k in keys]
        for _, r in fte_by_month_prod.iterrows()
    ]
    fte_by_month = (roles_df.groupby(["month_idx", "month"])
                    [["current_fte"] + [f"hybrid_fte_{k}" for k in keys]]
                    .sum().reset_index().sort_values("month_idx"))
    hrs_by_month = (roles_df.groupby(["month_idx", "month"])
                    [["current_hrs"] + [f"hybrid_hrs_{k}" for k in keys]]
                    .sum().reset_index().sort_values("month_idx"))
    fte_table = [
        [r["month"], round(r["current_fte"], 1)] + [round(r[f"hybrid_fte_{k}"], 1) for k in keys]
        for _, r in fte_by_month.iterrows()
    ]
    hrs_table = [
        [r["month"], round(r["current_hrs"], 0)] + [round(r[f"hybrid_hrs_{k}"], 0) for k in keys]
        for _, r in hrs_by_month.iterrows()
    ]

    rsel_sorted = rsel.assign(_rk=rsel["role"].map(_role_rank)).sort_values("_rk")

    def _role_row(r, label=None):
        row = [label or r["role"], int(hc_by_role_m.get(r.get("role", ""), 0)) if label is None
               else int(r["actual_hc"]),
               round(r["current_hrs"], 0), round(r["current_fte"], 1)]
        for k in keys:
            row.append(round(r[f"hybrid_fte_{k}"], 1))
            row.append(round(r[f"hybrid_fte_{k}"] - r["current_fte"], 1))
        return row

    prod_set_rt = {"Accountant I", "Accountant II", "General Accountant",
                   "General Accountant II"}
    num_cols = ["current_hrs", "current_fte"] + [f"hybrid_fte_{k}" for k in keys]
    role_table, sub_acc, sub_hc = [], {c: 0.0 for c in num_cols}, 0
    for _, r in rsel_sorted.iterrows():
        role_table.append(_role_row(r))
        if r["role"] in prod_set_rt:
            sub_hc += int(hc_by_role_m.get(r["role"], 0))
            for c in num_cols:
                sub_acc[c] += float(r[c])
    # production subtotal (AC1..GA II) inserted before the Sr block
    sub = dict(sub_acc); sub["actual_hc"] = sub_hc
    insert_at = sum(1 for r in role_table if r[0] in prod_set_rt)
    role_table.insert(insert_at, _role_row(pd.Series(sub), label=">>> SUBTOTAL AC1–GA II"))
    tot = {c: float(rsel[c].sum()) for c in num_cols}
    tot["actual_hc"] = int(sum(hc_by_role_m.values()))
    role_table.append(_role_row(pd.Series(tot), label=">>> TOTAL (incl. Sr+)"))

    # reaching-the-goal decomposition by role: transfer effect vs goal effect.
    # "Transfer only" prices the invoices at TODAY's pace (pure hour move to
    # AC1); the scenario columns re-price them at the goal (below-goal people
    # raised to goal). The difference is the productivity gain of hitting goal.
    total_inv_hrs_today = float(rsel["invoice_hrs_transferred"].sum())
    goal_table = []
    for _, r in rsel_sorted.iterrows():
        base = r["hybrid_hour_workload"] / fte_div
        if r["role"] == "Accountant I":
            transfer_only = (r["hybrid_hour_workload"] + total_inv_hrs_today) / fte_div
        else:
            transfer_only = base
        row = [r["role"], round(r["current_fte"], 1), round(transfer_only, 1)]
        for k in keys:
            at_goal = r[f"hybrid_fte_{k}"]
            row.append(round(at_goal, 1))
            row.append(round(at_goal - transfer_only, 1))
        goal_table.append(row)

    # goal sensitivity: FTEs scale inversely with the invoice goal
    inv_fte_sel = {k: float(cs[cs["month_idx"] == month_idx][f"ac1_inv_fte_{k}"].sum()) for k in keys}
    tot_sel = {k: float(rsel[f"hybrid_fte_{k}"].sum()) for k in keys}
    sensitivity = []
    for mult in [1.0, 1.1, 1.2, 1.35, 1.5]:
        row = [f"{mult:.0%}"]
        for k in keys:
            inv_k = inv_fte_sel[k] / mult
            row.append(round(tot_sel[k] - inv_fte_sel[k] + inv_k, 1))
        sensitivity.append(row)

    nj_total = int(nj_roster["nj_count"].sum()) if nj_roster is not None and len(nj_roster) else 0

    # Sr. Accountants: status, teams and suggested reorg (needed by the plan)
    from hybrid_transition import sr_detail, sr_reorg
    srd = sr_detail(core, p, month_idx, keep_all=not hand_down)
    sr_moves, sr_after, sr_extra, sr_cli = sr_reorg(core, p, month_idx, keep_all=not hand_down)

    # ---- hiring vs release plan, by role -------------------------------- #
    # HIRE  = the New Joiners the redistribution had to create (hour work,
    #         invoice AC1s and extra Srs).  RELEASE = people the consolidation
    #         emptied out because their pod has surplus in that role.
    hire = {}
    if nj_roster is not None and len(nj_roster):
        for _, r in nj_roster.iterrows():
            hire[r["role"]] = hire.get(r["role"], 0) + int(r["nj_count"])
    nj_inv_ac1 = int(task_hyb.loc[task_hyb["email"].astype(str).str.startswith("NJ ")
                                  & task_hyb["email"].astype(str).str.contains("Accountant I #"),
                                  "email"].nunique())
    if nj_inv_ac1:
        hire["Accountant I"] = hire.get("Accountant I", 0) + nj_inv_ac1
    if len(sr_extra):
        hire["Sr. Accountant"] = hire.get("Sr. Accountant", 0) + int(len(sr_extra))
    release = {}
    if freed is not None and len(freed):
        for _, r in freed.iterrows():
            release[r["role"]] = release.get(r["role"], 0) + 1
    hire_pods, rel_pods = {}, {}
    if nj_roster is not None and len(nj_roster):
        for _, r in nj_roster.iterrows():
            hire_pods.setdefault(r["role"], []).append(f'{r["pod"]}×{int(r["nj_count"])}')
    if freed is not None and len(freed):
        for role_k, gg in freed.groupby("role"):
            rel_pods[role_k] = [f"{pk}×{n}" for pk, n in gg.groupby("pod").size().items()]
    plan_rows = []
    for role in ROLE_ORDER:
        h, rl = hire.get(role, 0), release.get(role, 0)
        if not h and not rl:
            continue
        plan_rows.append([role, h, ", ".join(hire_pods.get(role, [])) or "—",
                          rl, ", ".join(rel_pods.get(role, [])) or "—", h - rl])
    hiring_plan = {
        "rows": plan_rows,
        "hire_total": int(sum(hire.values())),
        "release_total": int(sum(release.values())),
        "net": int(sum(hire.values()) - sum(release.values())),
    }

    # model context: per-person monthly capacity per role (embeds the capacity
    # model's utilization & absenteeism) shown as hrs and % of an 8h day
    wd_scale_ctx = p.working_days / core["wd_export"]
    capacities = []
    for role in ROLE_ORDER:
        v = core["role_cap_m1"].get(role)
        if v is None or pd.isna(v):
            continue
        cap_m = float(v) * wd_scale_ctx
        capacities.append([role, round(cap_m, 0), f"{cap_m / (p.working_days * 8):.0%}"])

    overview = {
        "hours_today": round(hours_today, 0),
        "hours_hybrid": round(float(rsel[f"hybrid_hrs_{key}"].sum()), 0),
        "fte_today": round(fte_today, 1),
        "fte_hybrid": round(float(rsel[f"hybrid_fte_{key}"].sum()), 1),
        "actual_hc": actual_hc,
        "inv_total": round(inv_moved + inv_ac1, 0),
        "inv_moved": round(inv_moved, 0),
        "nj_total": nj_total,
        "moves": int(len(moves)) if moves is not None else 0,
        "hours_rebalanced": round(float(moves["hours_month"].sum()), 0) if moves is not None and len(moves) else 0,
        "fte_table": fte_table,
        "hrs_table": hrs_table,
        "role_table": role_table,
        "fte_table_prod": fte_table_prod,
        "sensitivity": sensitivity,
        "goal_table": goal_table,
        "capacities": capacities,
        "hiring_plan": hiring_plan,
        "fte_split": {
            "today": [round(float(rsel[rsel["role"].isin(PROD_SET)]["current_fte"].sum()), 1),
                      round(float(rsel[rsel["role"] == "Sr. Accountant"]["current_fte"].sum()), 1),
                      round(float(rsel[rsel["role"].isin(ABOVE_SR)]["current_fte"].sum()), 1)],
            "hybrid": [round(float(rsel[rsel["role"].isin(PROD_SET)][f"hybrid_fte_{key}"].sum()), 1),
                       round(float(rsel[rsel["role"] == "Sr. Accountant"][f"hybrid_fte_{key}"].sum()), 1),
                       round(float(rsel[rsel["role"].isin(ABOVE_SR)][f"hybrid_fte_{key}"].sum()), 1)],
        },
        "hc_breakdown": {
            "rows": [[r, int(hc_by_role_m.get(r, 0))] for r in ROLE_ORDER
                     if hc_by_role_m.get(r, 0)],
            "prod": int(sum(hc_by_role_m.get(r, 0) for r in
                            ["Accountant I", "Accountant II", "General Accountant",
                             "General Accountant II"])),
            "sr": int(hc_by_role_m.get("Sr. Accountant", 0)),
            "above": int(sum(hc_by_role_m.get(r, 0)
                             for r in ("Assistant Manager", "Principal Accountant",
                                       "Accounting Manager"))),
        },
        "sr_transfer": {
            "srcs": [[r["role"], round(r["sr_tix_transferred"], 0),
                      round(r["sr_hrs_transferred"], 0)]
                     for _, r in rsel_sorted.iterrows() if r.get("sr_hrs_transferred", 0) > 0],
            "dsts": [[r["role"], round(r["sr_hrs_received"], 0),
                      round(r["sr_hrs_received"] / fte_div, 2)]
                     for _, r in rsel_sorted.iterrows() if r.get("sr_hrs_received", 0) > 0],
            "srcs_ftes": [[r["role"], round(r["sr_tix_transferred"], 0),
                           round(r["sr_hrs_transferred"], 0),
                           round(r["sr_hrs_transferred"] / fte_div, 2)]
                          for _, r in rsel_sorted.iterrows() if r.get("sr_hrs_transferred", 0) > 0],
            "ops_total": round(float(rsel["ops_rhythm_hrs"].sum()), 0),
            "n_srs": int(len(core["sr_roster"])),
        },
        "inv_transfer": {
            "srcs": [[r["role"], round(r["invoice_tix_transferred"], 0),
                      round(r["invoice_hrs_transferred"], 0),
                      round(r["invoice_hrs_transferred"] / fte_div, 2)]
                     for _, r in rsel_sorted.iterrows()
                     if r.get("invoice_tix_transferred", 0) > 0],
        },
        "shift_block": [[k, round(inv_moved + inv_ac1, 0),
                         round(float(rsel[f"new_inv_hrs_{k}"].sum()), 0),
                         round((inv_moved + inv_ac1)
                               / max(float(rsel[f"new_inv_hrs_{k}"].sum()) * (1 - p.shrinkage), 1), 1),
                         round(float(rsel[f"new_inv_hrs_{k}"].sum()) / fte_div, 1),
                         round(float(rsel[f"inv_people_{k}"].sum()), 1),
                         round(float(rsel[f"spare_inv_hrs_{k}"].sum()), 0),
                         round(float(rsel[f"inv_people_{k}"].sum())
                               - float(rsel[f"spare_inv_hrs_{k}"].sum()) / fte_div, 1)]
                        for k in keys],
        "nj_by": ([[r["pod"], r["role"], int(r["nj_count"])]
                   for _, r in nj_roster.iterrows()]
                  if nj_roster is not None and len(nj_roster) else []),
    }

    # ------------------------------------------------------------- pods
    hrs_cols = [f"Hrs {lbl}" for lbl in month_labels]
    wd_scale = p.working_days / core["wd_export"]
    role_cap = {r: float(v) * wd_scale for r, v in core["role_cap_m1"].items()}
    med_cap = float(np.median(list(role_cap.values()))) if role_cap else 130.0

    from hybrid_transition import (month_period, ops_rhythm_hours, FTE_HOURS_PER_DAY,
                                   PROD_ROLES, ABOVE_SR_ROLES, fte_div_of, capacity_hours)
    # ONE convention everywhere: capacity-model hours / (7.5h x working days)
    sr_ops_pod = {}
    for _, s in core["sr_roster"].iterrows():
        sr_ops_pod[s["pod"]] = sr_ops_pod.get(s["pod"], 0.0) + ops_rhythm_hours(
            core["sr_direct_reports"].get(s["email"], 0), p.working_days)
    sr_fte_hrs = fte_div_of(p)
    fd = sr_fte_hrs
    # projection window for new/churn flags
    w_start = month_period(month_labels[0])[0]
    w_end = month_period(month_labels[-1])[1]
    cmx = core["client_master"]
    cm_idx = cmx.set_index("client")

    # capacity hours per task row (productive x role uplift)
    caph = capacity_hours(task_hyb, hrs_cols)
    caph_cur = capacity_hours(task_cur, hrs_cols)
    srd_all = srd

    # per-pod movement of work: invoices to AC1 and Sr+ handed down
    etm = core["emp_task"].merge(core["factors"][[month_idx]].rename(columns={month_idx: "f"}),
                                 left_on="client", right_index=True, how="left")
    etm["cap_hrs"] = etm["hours"].fillna(0) * etm["f"].fillna(1.0) * etm["uplift"]
    keeps_sr_m = (etm["type"] == "Other") | (etm["ideal_role"] == "Sr. Accountant")
    shed_m = (~etm["is_invoice_proc"]) & (
        etm["role"].isin(ABOVE_SR_ROLES)
        | ((etm["role"] == "Sr. Accountant") & ~keeps_sr_m))
    etm["dst"] = etm["ideal_role"].where(
        etm["ideal_role"].isin(PROD_ROLES + ["Sr. Accountant"]), "Sr. Accountant")

    pods = {}
    for pod, g in task_hyb.groupby("pod"):
        gi = g.index
        rr = (caph.loc[gi].groupby(g["role"]).sum())
        rr = rr.loc[sorted(rr.index, key=_role_rank)]
        role_rows = []
        for role, r in rr.iterrows():
            add = sr_ops_pod.get(pod, 0.0) if role == "Sr. Accountant" else 0.0
            req = [round((float(r[c]) + add) / fd, 2) for c in hrs_cols]
            hc = int(hc_pod_role_m.get((pod, role), 0))
            role_rows.append([role, hc] + req)

        # movement table for this pod (capacity hours + FTEs)
        ep = etm[etm["pod"] == pod]
        inv_h = ep[ep["is_invoice_proc"]].groupby("role")["cap_hrs"].sum()
        inv_t = ep[ep["is_invoice_proc"]].groupby("role")["tickets"].sum()
        sh = ep[shed_m.reindex(ep.index, fill_value=False)]
        sr_out = sh.groupby("role")["cap_hrs"].sum()
        sr_in = sh.groupby("dst")["cap_hrs"].sum()
        mv_roles = [r for r in PROD_ROLES + ["Sr. Accountant"] + sorted(ABOVE_SR_ROLES)
                    if r in set(inv_h.index) | set(sr_out.index) | set(sr_in.index)]
        move_rows = [[r, round(float(inv_t.get(r, 0)), 0), round(float(inv_h.get(r, 0)), 0),
                      round(float(inv_h.get(r, 0)) / fd, 2),
                      round(float(sr_out.get(r, 0)), 0), round(float(sr_out.get(r, 0)) / fd, 2),
                      round(float(sr_in.get(r, 0)), 0), round(float(sr_in.get(r, 0)) / fd, 2)]
                     for r in mv_roles]

        # every client of the pod, with new / churn flags
        cl_h = caph.loc[gi].groupby(g["client"]).sum() / fd
        flags, new_cl, churn_cl = {}, [], []
        for cl in cl_h.index:
            if cl not in cm_idx.index:
                continue
            gl = pd.to_datetime(cm_idx.loc[cl, "go_live"], errors="coerce")
            fsd = pd.to_datetime(cm_idx.loc[cl, "final_service"], errors="coerce")
            tag = ""
            if pd.notna(gl) and gl >= w_start:
                tag += f"🆕 starts {gl:%b %d, %Y}"
                new_cl.append(cl)
            if pd.notna(fsd) and w_start <= fsd <= w_end:
                tag += (" " if tag else "") + f"🔚 ends {fsd:%b %d, %Y}"
                churn_cl.append(cl)
            if tag:
                flags[cl] = tag
        sel_c = f"Hrs {sel_label}"
        cl_sorted = cl_h.sort_values(sel_c, ascending=False)
        client_rows = [[cl, flags.get(cl, "")] + [round(float(cl_sorted.loc[cl, c]), 2)
                                                  for c in hrs_cols]
                       for cl in cl_sorted.index]
        n_m = len(hrs_cols)
        totals = [round(float(cl_h[c].sum()), 2) for c in hrs_cols]
        new_tot = [round(float(cl_h.loc[cl_h.index.isin(new_cl), c].sum()), 2) for c in hrs_cols]
        chu_tot = [round(float(cl_h.loc[cl_h.index.isin(churn_cl), c].sum()), 2) for c in hrs_cols]
        client_head = [
            [">>> TOTAL POD (all clients)", f"{len(cl_sorted)} clients"] + totals,
            [f">>> NEW clients ({len(new_cl)})", "start inside the projection"] + new_tot,
            [f">>> CHURN clients ({len(churn_cl)})", "end inside the projection"] + chu_tot,
            [">>> TOTAL AFTER CHURN (last month)", month_labels[-1]]
            + [None] * (n_m - 1) + [totals[-1]],
        ]
        flags_list = ([[c, "new", flags[c]] for c in new_cl]
                      + [[c, "churn", flags[c]] for c in churn_cl])
        njs = ([[r["role"], int(r["nj_count"])] for _, r in nj_roster[nj_roster["pod"] == pod].iterrows()]
               if nj_roster is not None and len(nj_roster) else [])
        mv = int((moves["pod"] == pod).sum()) if moves is not None and len(moves) else 0
        fr = ([[r["employee"], r["role"], round(float(r["hours_released"]), 1),
                int(r["tasks_moved"]), r["receivers"]]
               for _, r in freed[freed["pod"] == pod].iterrows()]
              if freed is not None and len(freed) else [])
        srp = srd_all[srd_all["pod"] == pod] if srd_all is not None else None
        sr_rows = ([[r["sr"], int(r["direct_reports"]), r["span_status"],
                     round(float(r["ops_rhythm_hrs"]), 1), round(float(r["kept_task_hrs"]), 1),
                     round(float(r["room_hrs"]), 1), r["status"], int(r["clients_assigned"]),
                     float(r["assigned_mrr"])] for _, r in srp.iterrows()]
                   if srp is not None and len(srp) else [])
        # staffing plan for this pod: hire (NJs) vs release (freed people)
        p_hire = {}
        if nj_roster is not None and len(nj_roster):
            for _, r in nj_roster[nj_roster["pod"] == pod].iterrows():
                p_hire[r["role"]] = p_hire.get(r["role"], 0) + int(r["nj_count"])
        n_inv = task_hyb[(task_hyb["pod"] == pod)
                         & task_hyb["email"].astype(str).str.contains("Accountant I #")]
        if len(n_inv):
            p_hire["Accountant I"] = p_hire.get("Accountant I", 0) + int(n_inv["email"].nunique())
        if len(sr_extra):
            n_sr = int((sr_extra["pod"] == pod).sum())
            if n_sr:
                p_hire["Sr. Accountant"] = p_hire.get("Sr. Accountant", 0) + n_sr
        p_rel = {}
        if freed is not None and len(freed):
            for role_k, n in freed[freed["pod"] == pod].groupby("role").size().items():
                p_rel[role_k] = int(n)
        plan_pod = [[r, p_hire.get(r, 0), p_rel.get(r, 0), p_hire.get(r, 0) - p_rel.get(r, 0)]
                    for r in ROLE_ORDER if p_hire.get(r, 0) or p_rel.get(r, 0)]

        pods[pod] = {"plan": plan_pod,
                     "roles": role_rows, "njs": njs, "moves": mv,
                     "flags": flags_list, "move_rows": move_rows,
                     "client_head": client_head, "client_rows": client_rows,
                     "freed": fr, "srs": sr_rows,
                     "ops_hrs": round(sr_ops_pod.get(pod, 0.0), 0)}

    # same per-pod x role requirement for the CURRENT view (task-detail viewer)
    pods_current = {}
    for pod, g in task_cur.groupby("pod"):
        rr = caph_cur.loc[g.index].groupby(g["role"]).sum()
        rr = rr.loc[sorted(rr.index, key=_role_rank)]
        rows_c = []
        for role, r in rr.iterrows():
            add = sr_ops_pod.get(pod, 0.0) if role == "Sr. Accountant" else 0.0
            rows_c.append([role, int(hc_pod_role_m.get((pod, role), 0))]
                          + [round((float(r[c]) + add) / fd, 2) for c in hrs_cols])
        cl_c = caph_cur.loc[g.index].groupby(g["client"]).sum() / fd
        pods_current[pod] = {
            "roles": rows_c,
            "client_rows": [[cl, "", *[round(float(cl_c.loc[cl, c]), 2) for c in hrs_cols]]
                            for cl in cl_c.sort_values(f"Hrs {sel_label}", ascending=False).index],
        }

    # ------------------------------------------------------------- tasks
    lookups = {}
    tasks_cur = _pack_tasks(task_cur, months, core["manager_by_email"], lookups)
    tasks_hyb = _pack_tasks(task_hyb, months, core["manager_by_email"], lookups)
    strings = [""] * len(lookups)
    for s, i in lookups.items():
        strings[i] = s

    # ---- Sr. Accountants payload (computed above) ------------------------- #
    rep_cols = [c for c in srd.columns if c.startswith("rep_")]
    srs_payload = {
        "rows": [[r["pod"], r["sr"], int(r["direct_reports"])]
                 + [int(r[c]) for c in rep_cols]
                 + [r["ops_rhythm_hrs"], r["kept_task_hrs"], r["room_hrs"],
                    r["status"], r["span_status"], int(r["clients_assigned"]),
                    float(r["assigned_mrr"])]
                 for _, r in srd.iterrows()],
        "rep_cols": [c.replace("rep_", "") for c in rep_cols],
        "n": int(len(srd)),
        "n_avail": int((srd["status"] == "🟢 Available").sum()),
        "free_hrs": round(float(srd.loc[srd["room_hrs"] > 0, "room_hrs"].sum()), 0),
        "n_above": int(srd["span_status"].str.startswith("⬆️").sum()),
        "n_below": int(srd["span_status"].str.startswith("⬇️").sum()),
        "moves": [[r["pod"], r["employee"], r["role"], r["current_manager"],
                   r["current_manager_role"], r["suggested_sr"],
                   float(r.get("shared_client_hrs", 0) or 0), r["action"]]
                  for _, r in sr_moves.iterrows() if not str(r["action"]).startswith("✅")],
        "n_keep": int(sr_moves["action"].astype(str).str.startswith("✅").sum()),
        "n_total_people": int(len(sr_moves)),
        "after": [[r["pod"], r["sr"], int(r["reports_before"]), int(r["reports_after"]),
                   int(r["clients_before"]), int(r["clients_after"]),
                   r["ops_rhythm_after"], r["kept_task_hrs_after"], r["room_after_hrs"],
                   r["span_after"], bool(r["is_new_sr"]), r["clients_after_list"]]
                  for _, r in sr_after.iterrows()],
        "cli_moves": ([[r["pod"], r["client"], r["current_sr"], r["suggested_sr"],
                        float(r["sr_hrs_moved"]), float(r["team_hrs_on_client"]), r["note"]]
                       for _, r in sr_cli.iterrows()] if len(sr_cli) else []),
        "extra": ([[pod, int(n)] for pod, n in sr_extra.groupby("pod").size().items()]
                  if len(sr_extra) else []),
        "span_min": p.sr_span_min, "span_max": p.sr_span_max,
    }

    role_caps_pl = {r: round(float(v) * wd_scale, 1) for r, v in core["role_cap_m1"].items()}
    role_caps_pl["Sr. Accountant"] = round(sr_fte_hrs, 1)
    payload = {
        "role_caps": role_caps_pl,
        "sr_fte_hrs": round(sr_fte_hrs, 1),
        "med_cap": round(med_cap, 1),
        "hc_pod_role": {f"{pk}||{r}": int(n) for (pk, r), n in hc_pod_role_m.items()},
        "meta": {
            "touch": touch, "mode": mode, "month": sel_label,
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "working_days": p.working_days, "shrinkage": p.shrinkage,
            "full_ap_hours": p.full_ap_hours, "mixed_ap_hours": p.mixed_ap_hours,
            "mixed_other_hours": p.mixed_other_hours, "key": key,
        },
        "months": month_labels,
        "overview": overview,
        "srs": srs_payload,
        "pods": pods,
        "pods_current": pods_current,
        "fte_hrs": round(fd, 1),
        "strings": strings,
        "tasks_current": tasks_cur,
        "tasks_hybrid": tasks_hyb,
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    excel_b64 = base64.b64encode(excel_bytes).decode()
    return (_TEMPLATE
            .replace("__DATA__", data_json.replace("</", "<\\/"))
            .replace("__EXCEL__", excel_b64))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Hybrid Transition — Manager Report</title>
<style>
:root{--bg:#0f1116;--card:#181b23;--tx:#e8eaf0;--mut:#9aa1b0;--acc:#4da3ff;--good:#3ddc84;--bad:#ff6b6b;--bd:#2a2f3a}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--tx)}
header{padding:18px 28px;border-bottom:1px solid var(--bd);display:flex;flex-wrap:wrap;gap:14px;align-items:center}
h1{font-size:20px;margin:0}
.badge{background:#22304a;color:var(--acc);border:1px solid #33507a;border-radius:14px;padding:3px 12px;font-size:12px}
.suggest{background:#1d2b1f;color:var(--good);border:1px solid #2c4a30;border-radius:8px;padding:8px 14px;font-size:13px;margin:14px 28px 0}
nav{display:flex;gap:4px;padding:12px 28px 0;border-bottom:1px solid var(--bd)}
nav button{background:none;border:none;color:var(--mut);padding:10px 16px;font-size:14px;cursor:pointer;border-bottom:2px solid transparent}
nav button.on{color:var(--tx);border-color:var(--acc)}
main{padding:20px 28px 60px}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 18px;min-width:170px}
.card .v{font-size:26px;font-weight:700}.card .l{font-size:12px;color:var(--mut);margin-top:2px}
.card .d{font-size:12px;margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 18px}
th,td{border:1px solid var(--bd);padding:6px 10px;text-align:right;white-space:nowrap}
th{background:#1c2029;position:sticky;top:0}
td:first-child,th:first-child{text-align:left}
.neg{color:var(--bad);font-weight:600}.pos{color:var(--good)}
.wrap{overflow-x:auto;max-height:560px;overflow-y:auto;border:1px solid var(--bd);border-radius:8px}
h2{font-size:17px;margin:26px 0 6px}h3{font-size:15px;margin:18px 0 4px}
p,li{font-size:14px;line-height:1.55;color:#c9cedb;max-width:980px}
select{background:var(--card);color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:7px 10px;font-size:13px;margin:4px 10px 4px 0}
label{font-size:12px;color:var(--mut)}
.fbar{display:flex;flex-wrap:wrap;gap:16px;margin:10px 0}
.f{display:flex;flex-direction:column;min-width:160px}
.f label{margin-bottom:3px}.f select{margin:0;max-width:320px}
.btn{display:inline-block;background:#1d3a5f;color:#cfe6ff;border:1px solid #33507a;border-radius:8px;padding:10px 18px;font-size:14px;text-decoration:none;cursor:pointer}
.note{font-size:12px;color:var(--mut)}
dt{font-weight:700;margin-top:12px}dd{margin:2px 0 0 0;font-size:13.5px;color:#c9cedb}
.tag{font-size:11px;border:1px solid var(--bd);border-radius:10px;padding:1px 8px;color:var(--mut);margin-left:6px}
</style></head><body>
<header>
  <h1>Hybrid Transition — Manager Report</h1>
  <span class="badge" id="b-scn"></span><span class="badge" id="b-mon"></span>
  <span class="badge" id="b-gen"></span>
  <a class="btn" id="dl-xls" download="Hybrid_Transition_Full_Export.xlsx" style="margin-left:auto">&#11015; Download full Excel</a>
</header>
<div class="suggest">&#10003; This report contains a <b>suggested task distribution</b> based on the hybrid model — invoices to Accountant I under daily goals, everything else rebalanced by ideal role within each POD.</div>
<nav>
  <button data-t="ov" class="on">Overview (1-pager)</button>
  <button data-t="pod">POD Insights</button>
  <button data-t="sr">Sr. Accountants</button>
  <button data-t="td">Task Detail</button>
  <button data-t="dic">How to use &amp; Dictionary</button>
</nav>
<main>
<section id="t-ov"></section>
<section id="t-pod" style="display:none"></section>
<section id="t-sr" style="display:none"></section>
<section id="t-td" style="display:none"></section>
<section id="t-dic" style="display:none"></section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const S=D.strings, M=D.months, K=['Medium-Full','Medium-Mixed','Low-Full','Low-Mixed'];
document.getElementById('b-scn').textContent='Scenario: '+D.meta.touch+' / '+D.meta.mode;
document.getElementById('b-mon').textContent='Focus month: '+D.meta.month;
document.getElementById('b-gen').textContent='Generated '+D.meta.generated;
document.getElementById('dl-xls').href='data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,__EXCEL__';
const fmt=(x,d=1)=>Number(x).toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:0});
function tbl(head,rows,cls){let h='<div class="wrap"><table><thead><tr>'+head.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>';
 for(const r of rows){h+='<tr>'+r.map((c,i)=>{let s='';if(cls){s=cls(c,i,r)||''}return '<td class="'+s+'">'+c+'</td>'}).join('')+'</tr>'}
 return h+'</tbody></table></div>'}
/* ---------------- tabs ---------------- */
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));b.classList.add('on');
 ['ov','pod','sr','td','dic'].forEach(t=>document.getElementById('t-'+t).style.display=(t===b.dataset.t)?'':'none');});
/* ---------------- overview ---------------- */
const O=D.overview,selKey=D.meta.key;
let ov='<h2>What is happening</h2><p>The operation is moving from a pure <b>hours-based model</b> to a <b>hybrid model</b>: '
+'all invoice processing (Invoice, Invoice from WO, Utility Bill) is handled by Accountant I with <b>daily goals per PMS</b>, '
+'while reviews and every other task stay hours-based. Roles above Sr. Accountant hand their ticket work to Srs. '
+'Overloaded people and new clients are redistributed inside each POD respecting each task\'s <b>ideal role</b> (work can go to the ideal role or higher, never lower).</p>';
ov+='<h2>Model run context</h2><div class="cards">'
+'<div class="card"><div class="v">'+D.meta.touch.split(' ')[0]+' / '+D.meta.mode+'</div><div class="l">Scenario run (pre-loaded)</div></div>'
+'<div class="card"><div class="v">'+D.meta.full_ap_hours+'h</div><div class="l">Full AP — invoice hours/day</div></div>'
+'<div class="card"><div class="v">'+D.meta.mixed_ap_hours+'h + '+D.meta.mixed_other_hours+'h</div><div class="l">Mixed AP — invoices + other tasks/day</div></div>'
+'<div class="card"><div class="v">'+(D.meta.shrinkage*100).toFixed(0)+'%</div><div class="l">Shrinkage applied to goals</div></div>'
+'<div class="card"><div class="v">'+D.meta.working_days+'</div><div class="l">Working days / month</div></div>'
+'</div>'
+'<p>Also considered: <b>daily goals per PMS</b> from the goals sheet (linear per invoice hour); <b>high performers keep their own pace</b> when above goal; each task can only be assigned to its <b>ideal role or higher</b>; roles above Sr hand their ticket work to Srs; every person is capped at their monthly capacity; new-client volume is ramped by go-live date and fully assigned. Per-person monthly capacity by role (embeds the capacity model\'s utilization &amp; absenteeism):</p>'
+tbl(['Role','Capacity hrs/month','Effective share of an 8h paid day (utilization &times; absenteeism)'],O.capacities)
+'<p class="note">Example: an Accountant I delivers 134 productive hrs of a 168-hr paid month (21 days &times; 8h) = 80%. Sr. Accountants sit at ~47% because half their day is management and review oversight, not tickets. '
+'These per-person capacities are what cap each individual assignment.</p>'
+'<p><b>One convention for every HC/FTE figure in this report:</b> capacity-model hours ÷ '+fmt(D.fte_hrs,0)+' hrs per FTE '
+'(7.5h × '+D.meta.working_days+' days). Task hours are grossed up by each role\'s utilization &amp; absenteeism, and Sr. Accountants add their Ops Rhythm.</p>';
ov+='<div class="cards">'
+(()=>{const B=O.hc_breakdown;if(!B)return '<div class="card"><div class="v">'+fmt(O.actual_hc,0)+'</div><div class="l">People on payroll today (delivery)</div></div>';
  const short=s=>s.replace('General Accountant II','GA II').replace('General Accountant','GA').replace('Accountant II','AC2').replace('Accountant I','AC1').replace('Sr. Accountant','Sr').replace('Principal Accountant','Principal').replace('Assistant Manager','Asst Mgr').replace('Accounting Manager','Acct Mgr');
  return '<div class="card"><div class="v">'+fmt(O.actual_hc,0)
  +' <span style="font-size:15px;color:var(--mut)">('+fmt((B.prod||0)+(B.sr||0),0)+' up to Sr + '+(B.above||0)+' Sr+)</span></div>'
  +'<div class="l">People on payroll today (delivery)</div>'
  +'<div class="d">'+B.rows.map(r=>short(r[0])+' '+r[1]).join(' · ')+'</div>'
  +'<div class="d"><b>AC1–GA II: '+B.prod+'</b> · Sr '+B.sr+' · above-Sr '+B.above
  +(B.above?' (no ticket work in the hybrid → out of the POD balance, which shows '+(B.prod+B.sr)+')':'')
  +'</div></div>'})()
+(()=>{const s=(O.fte_split||{}).today;const sub=s?'<div class="d"><b>AC1–GA II: '+fmt(s[0])+'</b> · Sr '+fmt(s[1])+' · above-Sr '+fmt(s[2])+'</div>':'';
  return '<div class="card"><div class="v">'+fmt(O.fte_today)+'</div><div class="l">FTEs required today (hours model, '+D.meta.month+')</div>'+sub+'</div>'})()
+(()=>{const s=(O.fte_split||{}).hybrid;const sub=s?'<div class="d"><b>AC1–GA II: '+fmt(s[0])+'</b> · Sr '+fmt(s[1])+' · above-Sr '+fmt(s[2])+'</div>':'';
  return '<div class="card"><div class="v">'+fmt(O.fte_hybrid)+'</div><div class="l">FTEs required under '+selKey+'</div><div class="d '+(O.fte_hybrid<=O.fte_today?'pos':'neg')+'">'+fmt(O.fte_hybrid-O.fte_today)+' vs today</div>'+sub+'</div>'})()
+'<div class="card"><div class="v">'+fmt(O.hours_today,0)+'</div><div class="l">Hours/month today</div></div>'
+'<div class="card"><div class="v">'+fmt(O.hours_hybrid,0)+'</div><div class="l">Hours/month under '+selKey+'</div><div class="d '+(O.hours_hybrid<=O.hours_today?'pos':'neg')+'">'+fmt(O.hours_hybrid-O.hours_today,0)+' hrs</div></div>'
+'<div class="card"><div class="v">'+fmt(O.inv_total,0)+'</div><div class="l">Invoices/month under goals</div><div class="d">'+fmt(O.inv_moved,0)+' move to AC1 from other roles</div></div>'
+(()=>{const H=O.hiring_plan;if(!H)return '<div class="card"><div class="v">'+fmt(O.nj_total,0)+'</div><div class="l">Suggested New Joiners (hour work)</div></div>';
  const sh=s=>s.replace('General Accountant II','GA II').replace('General Accountant','GA').replace('Accountant II','AC2').replace('Accountant I','AC1').replace('Sr. Accountant','Sr');
  const hs=H.rows.filter(r=>r[1]>0).map(r=>sh(r[0])+' '+r[1]).join(' · ')||'none';
  const rs=H.rows.filter(r=>r[3]>0).map(r=>sh(r[0])+' '+r[3]).join(' · ')||'none';
  return '<div class="card"><div class="v neg">'+H.hire_total+'</div><div class="l">To hire (by role)</div><div class="d">'+hs+'</div></div>'
   +'<div class="card"><div class="v pos">'+H.release_total+'</div><div class="l">Freed / to redeploy (by role)</div><div class="d">'+rs+'</div>'
   +'<div class="d"><b>Net '+(H.net>=0?'+':'')+H.net+' people</b></div></div>'})()
+(()=>{const s=O.sr_transfer||{srcs:[],dsts:[]};const h=s.srcs.reduce((a,r)=>a+r[2],0);
  const d=s.dsts.map(r=>r[0].replace('General Accountant','GA').replace('Accountant II','AC2').replace('Accountant I','AC1').replace('Sr. GA','GA')+' +'+fmt(r[1],0)).join(' · ');
  return '<div class="card"><div class="v">'+fmt(h,0)+'</div><div class="l">Hrs/month Srs+ hand to other roles</div><div class="d">'+d+'</div></div>'})()
+(()=>{const B=O.hc_breakdown||{},S=(O.fte_split||{}).hybrid||[0,0,0];
  const hc=(B.prod||0)+(B.sr||0);            // AC1 -> Sr only
  const req=(S[0]||0)+(S[1]||0);             // supervision roles excluded
  const net=hc-req;
  return '<div class="card"><div class="v '+(net>=0?'pos':'neg')+'">'+(net>=0?'+':'')+fmt(net)+'</div>'
  +'<div class="l">Net balance vs payroll — AC1 to Sr ('+selKey+')</div>'
  +'<div class="d '+(net>=0?'pos':'neg')+'">'+fmt(hc,0)+' people vs '+fmt(req)+' required</div>'
  +'<div class="d">excludes '+(B.above||0)+' above-Sr (supervision)</div></div>'})()
+'</div>';
/* Invoice transfer — mirror of the Sr+ table */
const IT=O.inv_transfer||{srcs:[]};
const itRows=IT.srcs.map(r=>[r[0],fmt(r[1],0),fmt(r[2],0),fmt(r[3],2),
  r[0]==='Accountant I'?'Stays with AC1 — switches from hours to daily goals':'&rarr; Transferred to Accountant I (goal-based)']);
if(itRows.length){
  const tt=IT.srcs.reduce((a,r)=>a+r[1],0), th=IT.srcs.reduce((a,r)=>a+r[2],0), tf=IT.srcs.reduce((a,r)=>a+r[3],0);
  itRows.push(['>>> TOTAL',fmt(tt,0),fmt(th,0),fmt(tf,2),'']);
}
ov+='<h2>Invoice transfer — all invoice processing moves to Accountant I</h2>'
+'<p>Who processes the invoices today, the volume, the hours and <b>how many FTEs each role frees</b> '
+'(hours ÷ '+fmt(D.fte_hrs,0)+' hrs per FTE). AC1 keeps its own volume but switches from hours to daily goals per PMS.</p>'
+tbl(['Role (does it today)','Invoices/month','Hours/month','FTEs freed','Destination'],itRows);
/* invoice shift block: same hours, different number of dedicated people */
if(O.shift_block&&O.shift_block.length){
  ov+='<h3>The invoice block by scenario</h3>'
  +'<p><b>The invoice volume is the same in the four scenarios</b> — what changes is the pace. '
  +'A faster goal (Low Touch) does the same invoices in fewer <b>hours</b>. Full AP and Mixed AP have '
  +'identical hours but need a different number of <b>dedicated people</b>, because each person only '
  +'gives '+D.meta.full_ap_hours+'h (Full) or '+D.meta.mixed_ap_hours+'h (Mixed) of their day to invoices — '
  +'and in Mixed AP each of them gives back '+D.meta.mixed_other_hours+'h/day of spare capacity for other tasks.</p>'
  +tbl(['Scenario','Invoices/month (same)','Invoices per productive hour','Invoice hrs/month',
        '= FTEs of hours','AC1 people dedicated','Spare hrs from their day','Net effective people'],
     O.shift_block.map(r=>[r[0],fmt(r[1],0),fmt(r[3],1),fmt(r[2],0),fmt(r[4],1),fmt(r[5],1),fmt(r[6],0),fmt(r[7],1)]))
  +'<p class="note">Net effective people = dedicated people − the spare hours they give back (in FTEs). '
  +'It is the fair way to compare Full AP against Mixed AP.</p>';
}
/* Sr+ transfer summary */
const ST=O.sr_transfer||{srcs:[],dsts:[],srcs_ftes:[],ops_total:0,n_srs:0};
const srS=(ST.srcs_ftes&&ST.srcs_ftes.length?ST.srcs_ftes:ST.srcs);
ov+='<h2>Sr+ transfer — tasks Sr. Accountants &amp; above hand to their ideal roles</h2>'
+'<p>Srs keep only their <b>Other-type</b> tasks and tasks whose ideal role is Sr ('+ST.n_srs+' Srs on payroll, '
+fmt(ST.ops_total,0)+' hrs/month of Ops Rhythm included in their requirement). Everything else moves down — '
+'left: what each Sr+ role frees; right: <b>how many FTEs each receiving role must add</b>:</p>'
+'<div style="display:flex;gap:24px;flex-wrap:wrap"><div style="flex:1;min-width:320px">'
+tbl(['Hands down (source)','Tickets/month','Hours/month','FTEs freed'],
   srS.map(r=>[r[0],fmt(r[1],0),fmt(r[2],0),fmt(r[3]!==undefined?r[3]:r[2]/D.fte_hrs,2)])
   .concat([['>>> TOTAL',fmt(srS.reduce((a,r)=>a+r[1],0),0),fmt(srS.reduce((a,r)=>a+r[2],0),0),
             fmt(srS.reduce((a,r)=>a+(r[3]!==undefined?r[3]:r[2]/D.fte_hrs),0),2)]]))
+'</div><div style="flex:1;min-width:320px">'
+tbl(['Receives (ideal role)','Hours/month','FTEs to add'],
   ST.dsts.map(r=>[r[0],fmt(r[1],0),fmt(r[2]!==undefined?r[2]:r[1]/D.fte_hrs,2)])
   .concat([['>>> TOTAL',fmt(ST.dsts.reduce((a,r)=>a+r[1],0),0),
             fmt(ST.dsts.reduce((a,r)=>a+(r[2]!==undefined?r[2]:r[1]/D.fte_hrs),0),2)]]))
+'</div></div>';
/* minimal per-pod balance with totals */
const selIdxOv=M.indexOf(D.meta.month);
let gSur=0,gShort=0,gHC=0,gReq=0;
let pb='<div class="cards">';
for(const pk of Object.keys(D.pods).sort()){
  const pd0=D.pods[pk];
  const hcT=pd0.roles.reduce((a,r)=>a+r[1],0), reqT=pd0.roles.reduce((a,r)=>a+r[2+selIdxOv],0);
  gHC+=hcT;gReq+=reqT;
  const items=pd0.roles.map(r=>({role:r[0],d:r[1]-r[2+selIdxOv]}));
  items.forEach(x=>{if(x.d>0)gSur+=x.d;else gShort+=-x.d});
  const vis=items.filter(x=>Math.abs(x.d)>=0.5);
  const short=vis.filter(x=>x.d<0).map(x=>'<span class="neg">−'+fmt(-x.d)+' '+x.role.replace('Accountant','Acct')+'</span>');
  const plus=vis.filter(x=>x.d>0).map(x=>'<span class="pos">+'+fmt(x.d)+' '+x.role.replace('Accountant','Acct')+'</span>');
  const net=hcT-reqT;
  pb+='<div class="card"><div class="l" style="font-size:14px;color:var(--tx);font-weight:700">'+pk
    +' <span class="'+(net>=0?'pos':'neg')+'">net '+(net>=0?'+':'')+fmt(net)+'</span></div><div class="d">'
    +(short.length?short.join(' · '):'<span class="pos">no gaps</span>')
    +(plus.length?'<br>'+plus.join(' · '):'')+'</div></div>';
}
pb+='</div>';
const gNet=gHC-gReq;
const nAbove=(O.hc_breakdown||{}).above||0;
ov+='<h2>POD balance — surplus / short by role ('+D.meta.month+')</h2>'
+'<p><b>Total surplus: <span class="pos">+'+fmt(gSur)+' HC</span></b> &nbsp;·&nbsp; <b>Total short: <span class="neg">−'+fmt(gShort)+' HC</span></b>'
+' &nbsp;·&nbsp; <b>Company net: <span class="'+(gNet>=0?'pos':'neg')+'">'+(gNet>=0?'+':'')+fmt(gNet)+' HC</span></b> ('+fmt(gHC,0)+' on payroll vs '+fmt(gReq)+' required).'
+' Surplus and shortage coexist because they sit in different roles/pods and work never flows below its ideal role.</p>'
+(nAbove?('<p class="note">Scope: this balance covers the '+fmt(gHC,0)+' people who hold ticket work — it excludes the '
  +nAbove+' above-Sr managers (Principal / Assistant Manager / Accounting Manager) counted in the '
  +fmt(O.actual_hc,0)+' payroll figure above, because in the hybrid they hand all their ticket work down '
  +'and their time is management, like the Srs\' Ops Rhythm.</p>'):'')
+'<p class="note">Per POD: net balance in the header; gaps and surpluses ≥ 0.5 HC listed. Details in POD Insights.</p>'+pb;
/* hiring vs release plan by role */
const HP=O.hiring_plan;
if(HP&&HP.rows.length){
  ov+='<h2>Staffing plan by role — hire and release</h2>'
  +'<p>What the suggested distribution implies in people: <b class="neg">hire '+HP.hire_total+'</b> where a POD '
  +'runs out of eligible capacity, and <b class="pos">release '+HP.release_total+'</b> whose whole workload fits in '
  +'colleagues with room. <b>Net: '+(HP.net>=0?'+':'')+HP.net+' people.</b> Both sides are POD-specific — a role can '
  +'appear on both lines because the gap and the surplus live in different PODs.</p>'
  +tbl(['Role','Hire','Where (POD)','Release / redeploy','Where (POD)','Net'],
     HP.rows.map(r=>[r[0],r[1],r[2],r[3],r[4],(r[5]>=0?'+':'')+r[5]]),
     (c,i)=>{if(i===1&&Number(c)>0)return 'neg';if(i===3&&Number(c)>0)return 'pos';
             if(i===5){const v=Number(String(c).replace('+',''));return v>0?'neg':(v<0?'pos':'')}return ''})
  +'<p class="note">"Release" does not mean termination by itself — those people become available for '
  +'relocation to another POD, new clients or a different role. Names are in the POD Insights tab.</p>';
}
/* why new HC is required */
const NJB=O.nj_by||[];
if(NJB.length){
  const byRole={};NJB.forEach(([pk,ro,n])=>{byRole[ro]=byRole[ro]||{n:0,pods:[]};byRole[ro].n+=n;byRole[ro].pods.push(pk+(n>1?' ×'+n:''))});
  ov+='<h2>Why new HC is required</h2><p>'
  +Object.entries(byRole).map(([ro,v])=>'<b>'+v.n+' '+ro+'</b> ('+v.pods.join(', ')+')').join(' · ')
  +'. These roles receive the work handed down (invoices leave to AC1, Sr+ tasks land mostly on GAs) and their pods have no one eligible left with capacity — surplus in other roles/pods cannot cover them because tasks only go to the ideal role or higher, inside the same POD.</p>';
}
ov+='<h2>Total FTEs required per month — production roles (AC1–GA II, without Srs)</h2>'
+tbl(['Month','Today (hours model)',...K],O.fte_table_prod,(c,i,r)=>i>1&&Number(String(c).replace(/,/g,''))<r[1]?'pos':'');
ov+='<h2>Total FTEs required per month — all roles (incl. Sr+, ops rhythm in)</h2>'
+tbl(['Month','Today (hours model)',...K],O.fte_table,(c,i,r)=>i>1&&Number(String(c).replace(/,/g,''))<r[1]?'pos':'');
ov+='<h2>Total workload hours per month</h2>'+tbl(['Month','Today',...K],O.hrs_table);
const roleHead=['Role','Actual HC','Hours today','FTEs today'];
K.forEach(k=>{roleHead.push('FTEs '+k);roleHead.push('&Delta; '+k)});
ov+='<h2>By role — '+D.meta.month+'</h2>'
+tbl(roleHead,O.role_table,(c,i)=>{
  if(i>=5&&(i-5)%2===0){const v=Number(String(c).replace(/,/g,''));if(v<-0.05)return 'pos';if(v>0.05)return 'neg';}
  return ''})
+'<p class="note">&Delta; = hybrid FTEs minus FTEs today. Green = the role needs fewer people under that scenario; red = it needs more (AC1 absorbs the invoices).</p>';
const gHead=['Role','FTEs today','Transfer only (today\'s pace)'];
K.forEach(k=>{gHead.push('At goal '+k);gHead.push('&Delta; goal effect')});
ov+='<h2>Reaching the goal — impact by role ('+D.meta.month+')</h2>'
+'<p>Every hybrid number in this report <b>already assumes people below the goal are raised to it</b> (and people above keep their own pace). This table separates the two effects: '
+'<b>Transfer only</b> = invoices move to AC1 but stay at today\'s pace; <b>At goal</b> = the same invoices at the goal pace. The green &Delta; is the pure productivity gain of hitting the goal.</p>'
+tbl(gHead,O.goal_table,(c,i)=>{
  if(i>=4&&(i-4)%2===0){const v=Number(String(c).replace(/,/g,''));if(v<-0.05)return 'pos';if(v>0.05)return 'neg';}
  return ''})
+'<p class="note">Only Accountant I shows a goal effect — invoices are its block. Other roles change by the transfer alone (their &Delta; is 0).</p>';
ov+='<h2>What if we raise the invoice goals further?</h2><p>Beyond reaching today\'s goals: if the goals themselves are raised, AC1 needs shrink proportionally. Total FTEs (all roles, '+D.meta.month+') at higher goal levels:</p>'
+tbl(['Goal level',...K],O.sensitivity)
+'<p class="note">Example: at 120%, the Appfolio Medium-Touch goal of 75 invoices/day becomes 90/day. Only the invoice block scales; hour-based work is unchanged.</p>';
document.getElementById('t-ov').innerHTML=ov;
/* ---------------- pod insights ---------------- */
const pods=Object.keys(D.pods).sort();
let ph='<h2>POD insights</h2><div class="fbar"><div class="f"><label>Select POD</label><select id="podsel">'+pods.map(p=>'<option>'+p+'</option>').join('')+'</select></div></div><div id="podout"></div>';
document.getElementById('t-pod').innerHTML=ph;
const selIdx=M.indexOf(D.meta.month);
function renderPod(){const p=document.getElementById('podsel').value,pd=D.pods[p];
 const hc=pd.roles.reduce((a,r)=>a+r[1],0);const req=pd.roles.reduce((a,r)=>a+r[2+selIdx],0);
 const gaps=pd.roles.filter(r=>r[1]-r[2+selIdx]<-0.25),sur=pd.roles.filter(r=>r[1]-r[2+selIdx]>0.5);
 const surT=pd.roles.reduce((a,r)=>a+Math.max(0,r[1]-r[2+selIdx]),0);
 const shortT=pd.roles.reduce((a,r)=>a+Math.max(0,r[2+selIdx]-r[1]),0);
 let h='<div class="cards">'
 +'<div class="card"><div class="v">'+fmt(hc,0)+'</div><div class="l">Actual HC</div></div>'
 +'<div class="card"><div class="v">'+fmt(req)+'</div><div class="l">Required ('+D.meta.month+')</div><div class="d '+(hc>=req?'pos':'neg')+'">net '+(hc>=req?'+':'')+fmt(hc-req)+'</div></div>'
 +'<div class="card"><div class="v pos">+'+fmt(surT)+'</div><div class="l">Total surplus (by role)</div><div class="d neg">total short −'+fmt(shortT)+'</div></div>'
 +'<div class="card"><div class="v">'+pd.njs.reduce((a,n)=>a+n[1],0)+'</div><div class="l">Suggested New Joiners</div></div>'
 +'<div class="card"><div class="v">'+fmt(pd.moves,0)+'</div><div class="l">Tasks rebalanced</div></div>'
 +'<div class="card"><div class="v '+((pd.freed||[]).length?'pos':'')+'">'+((pd.freed||[]).length)+'</div><div class="l">People freed by redistribution</div></div>'
 +(()=>{const s=pd.srs||[];const fh=s.reduce((a,r)=>a+Math.max(0,r[5]),0);
   return '<div class="card"><div class="v">'+fmt(fh,0)+'</div><div class="l">Sr free hrs/month ('+s.length+' Srs)</div><div class="d">≈ '+fmt(fh/D.fte_hrs,1)+' FTEs</div></div>'})()
 +'</div>';
 h+='<p>'+(gaps.length? '<b>Role gaps:</b> '+gaps.map(r=>r[0]+' ('+fmt(r[1]-r[2+selIdx])+')').join(', ')+'. Work cannot flow down the hierarchy, so surplus in other roles does not cover these — they generate the suggested New Joiners.' : 'No role gaps this month.')
 +(sur.length? ' <b>Surplus:</b> '+sur.map(r=>r[0]+' (+'+fmt(r[1]-r[2+selIdx])+')').join(', ')+'.':'')+'</p>';
 /* roles table with production subtotal (AC1..GA II), Sr block apart, and total */
 const PRODSET=['Accountant I','Accountant II','General Accountant','General Accountant II'];
 const nM=M.length;
 const sumRows=(rows,label)=>{const s=[label,rows.reduce((a,r)=>a+r[1],0)];
   for(let i=0;i<nM;i++)s.push(Math.round(rows.reduce((a,r)=>a+r[2+i],0)*100)/100);return s};
 const prodR=pd.roles.filter(r=>PRODSET.includes(r[0]));
 const restR=pd.roles.filter(r=>!PRODSET.includes(r[0]));
 const roleRows=[...prodR];
 if(prodR.length)roleRows.push(sumRows(prodR,'>>> SUBTOTAL AC1–GA II'));
 roleRows.push(...restR);
 roleRows.push(sumRows(pd.roles,'>>> TOTAL (incl. Sr+)'));
 h+='<h3>HC by role — actual vs required per month</h3>'
 +tbl(['Role','Actual HC',...M.map(m=>'Req '+m)],roleRows,(c,i,r)=>{
   if(String(r[0]).startsWith('>>>'))return '';
   return i===2+selIdx&&r[1]-Number(String(c).replace(/,/g,''))<-0.25?'neg':''});
 /* staffing plan for this pod */
 if(pd.plan&&pd.plan.length){
   const th=pd.plan.reduce((a,r)=>a+r[1],0), tr=pd.plan.reduce((a,r)=>a+r[2],0);
   h+='<h3>Staffing plan — hire and release in '+p+'</h3>'
   +'<p><b class="neg">Hire '+th+'</b> · <b class="pos">Release / redeploy '+tr+'</b> · <b>Net '+((th-tr)>=0?'+':'')+(th-tr)+' people</b>. '
   +'Hires appear where this POD runs out of eligible capacity for a role; releases are people whose whole workload fits in colleagues with room.</p>'
   +tbl(['Role','Hire','Release / redeploy','Net'],
      pd.plan.map(r=>[r[0],r[1],r[2],(r[3]>=0?'+':'')+r[3]])
        .concat([['>>> TOTAL',th,tr,((th-tr)>=0?'+':'')+(th-tr)]]),
      (c,i)=>{if(i===1&&Number(c)>0)return 'neg';if(i===2&&Number(c)>0)return 'pos';return ''});
 }
 if(pd.njs.length)h+='<h3>Suggested New Joiners</h3>'+tbl(['Role','Count'],pd.njs);
 /* people freed by the redistribution */
 if(pd.freed&&pd.freed.length){
   h+='<h3>People freed by the redistribution</h3>'
   +'<p>Their whole workload fits in colleagues of this POD who still have room (respecting each '
   +'task\'s ideal role, never escalating to a Sr). They become available for relocation, new '
   +'clients or a different role — <b>'+pd.freed.length+' person(s), '
   +fmt(pd.freed.reduce((a,r)=>a+r[2],0),0)+' hrs/month redistributed</b>.</p>'
   +tbl(['Employee','Role','Hours released','Tasks moved','Who takes their work'],
      pd.freed.map(r=>[r[0],r[1],fmt(r[2],1),r[3],r[4]]));
 }
 /* Sr availability in this pod */
 if(pd.srs&&pd.srs.length){
   const freeH=pd.srs.reduce((a,r)=>a+Math.max(0,r[5]),0);
   const nAv=pd.srs.filter(r=>String(r[6]).startsWith('🟢')).length;
   h+='<h3>Sr. Accountant availability — '+p+'</h3>'
   +'<p>'+pd.srs.length+' Srs · <b>'+nAv+' with availability</b> · '+fmt(freeH,0)+' free hrs/month '
   +'(≈ '+fmt(freeH/D.fte_hrs,1)+' FTEs). Room = 7.5h × '+D.meta.working_days+' days − Ops Rhythm '
   +'(35 + 1.5 × direct reports) − the tasks they keep.</p>'
   +tbl(['Sr. Accountant','Direct reports','Span','Ops Rhythm hrs','Kept task hrs','Room hrs','Status','Clients','MRR'],
      pd.srs.map(r=>[r[0],r[1],r[2],fmt(r[3],1),fmt(r[4],1),fmt(r[5],1),r[6],r[7],'$'+fmt(r[8],0)]),
      (c,i)=>i===5?(Number(String(c).replace(/,/g,''))>0?'pos':'neg'):'');
 }
 /* hours & FTEs to move inside this pod */
 if(pd.move_rows&&pd.move_rows.length){
   const mr=pd.move_rows.map(r=>[r[0],fmt(r[1],0),fmt(r[2],0),fmt(r[3],2),fmt(r[4],0),fmt(r[5],2),fmt(r[6],0),fmt(r[7],2)]);
   const sums=[1,2,3,4,5,6,7].map(i=>pd.move_rows.reduce((a,r)=>a+r[i],0));
   mr.push(['>>> TOTAL',fmt(sums[0],0),fmt(sums[1],0),fmt(sums[2],2),fmt(sums[3],0),fmt(sums[4],2),fmt(sums[5],0),fmt(sums[6],2)]);
   h+='<h3>Hours &amp; FTEs to move — '+p+'</h3>'
   +'<p>What the <b>AC1s take over</b> (invoices) and what the <b>Sr+ stop doing</b> (handed to the ideal role), in capacity hours and FTEs.</p>'
   +tbl(['Role','Invoices/month → AC1','Invoice hrs out','Invoice FTEs freed','Sr+ hrs handed down','Sr+ FTEs freed','Hrs received (ideal role)','FTEs to add'],mr);
 }
 /* new / churn clients + whether required HC varies because of them */
 const fl=pd.flags||[];
 if(fl.length){
   const reqTot=M.map((_,i)=>pd.roles.reduce((a,r)=>a+r[2+i],0));
   const mn=Math.min(...reqTot),mx=Math.max(...reqTot);
   const varies=(mx-mn)>=0.5;
   h+='<h3>New &amp; churn clients in the projection</h3><p>'
   +fl.map(f=>(f[1]==='new'?'&#127381; <b>'+f[0]+'</b> '+f[2]:'&#128683; <b>'+f[0]+'</b> '+f[2])).join(' &nbsp;·&nbsp; ')
   +'.<br>'+(varies
     ?('Because of them, this POD\'s required HC <b>varies during the projection</b>: from '+fmt(mn)+' to '+fmt(mx)+' HC (see the monthly columns above).')
     :('Required HC stays flat (~'+fmt(mn)+' HC) — their effect is absorbed by the rest of the book.'))+'</p>';
 }
 /* every client of the pod: totals first, then the full list */
 const ch=(pd.client_head||[]).map(r=>[r[0],r[1],...r.slice(2).map(v=>v===null?'—':fmt(v,2))]);
 const cr=(pd.client_rows||[]).map(r=>[r[0],r[1],...r.slice(2).map(v=>fmt(v,2))]);
 h+='<h3>Required HC by client — every client of the POD</h3>'
 +tbl(['Client','Note',...M.map(m=>'Req HC '+m)],ch.concat(cr));
 document.getElementById('podout').innerHTML=h;}
document.getElementById('podsel').onchange=renderPod;renderPod();
/* ---------------- Sr. Accountants ---------------- */
(()=>{const SR=D.srs;if(!SR){return}
 let h='<h2>Sr. Accountants — status, team and availability</h2>'
 +'<div class="cards">'
 +'<div class="card"><div class="v">'+fmt(SR.n,0)+'</div><div class="l">Sr. Accountants on payroll</div></div>'
 +'<div class="card"><div class="v pos">'+fmt(SR.n_avail,0)+'</div><div class="l">With availability (hours)</div><div class="d">'+fmt(SR.free_hrs,0)+' free hrs/month</div></div>'
 +'<div class="card"><div class="v">'+fmt(SR.n_above+SR.n_below,0)+'</div><div class="l">Spans outside the '+SR.span_min+'–'+SR.span_max+' band</div><div class="d">'+SR.n_above+' above · '+SR.n_below+' below</div></div>'
 +'<div class="card"><div class="v '+(SR.extra.length?'neg':'pos')+'">'+SR.extra.reduce((a,e)=>a+e[1],0)+'</div><div class="l">Extra Srs suggested</div><div class="d">'+(SR.extra.length?SR.extra.map(e=>e[0]+': '+e[1]).join(' · '):'current bench is enough')+'</div></div>'
 +'</div>'
 +'<p>Room = 7.5h × '+D.meta.working_days+' days − <b>Ops Rhythm</b> (35 + 1.5 × direct reports) − the tasks the Sr keeps under the hybrid (Other-type + Sr-ideal). '
 +'The <b>'+SR.span_min+'–'+SR.span_max+' direct-report band</b> comes from the capacity model.</p>'
 +'<h3>Every Sr — who reports to them and how much room is left</h3>'
 +tbl(['POD','Sr. Accountant','Direct reports',...SR.rep_cols.map(c=>'↳ '+c),'Ops Rhythm hrs','Kept task hrs','Room hrs','Status (hours)','Span','Clients','MRR'],
   SR.rows.map(r=>{const n=SR.rep_cols.length;
     return [r[0],r[1],r[2],...r.slice(3,3+n),fmt(r[3+n]),fmt(r[4+n]),fmt(r[5+n]),r[6+n],r[7+n],r[8+n],'$'+fmt(r[9+n],0)]}),
   (c,i,r)=>{const n=SR.rep_cols.length;
     if(i===5+n)return Number(String(c).replace(/,/g,''))>0?'pos':'neg';
     if(i===7+n)return String(c).startsWith('✅')?'':'neg';return ''});
 h+='<h3>Suggested reporting reorganization</h3>'
 +'<p>'+fmt(SR.n_total_people,0)+' people below Sr. <b>'+fmt(SR.n_keep,0)+' keep</b> their current Sr; the '+fmt(SR.moves.length,0)+' below need a change — '
 +'either they report to a non-Sr today, or their Sr is at the span/hours limit. Placements prefer the Sr who already owns the clients that person works on, and every move stays inside the POD.</p>'
 +(SR.moves.length?tbl(['POD','Employee','Role','Reports to today','Their role','Suggested Sr','Shared client hrs','Action'],
    SR.moves.map(r=>[r[0],r[1],r[2],r[3],r[4],r[5],fmt(r[6]),r[7]]),
    (c,i)=>i===7&&String(c).startsWith('🆕')?'neg':''):'<p class="pos">No changes needed.</p>');
 if(SR.cli_moves&&SR.cli_moves.length){
   const blocked=SR.cli_moves.filter(r=>String(r[6]).startsWith('⚠️')).length;
   h+='<h3>Client book transfers — a client follows the team that works it</h3>'
   +'<p>'+fmt(SR.cli_moves.length-blocked,0)+' clients move to the Sr whose reports do most of the work; their Sr-level hours move with them.'
   +(blocked?' '+fmt(blocked,0)+' stay put because the receiving Sr has no hours to absorb them.':'')+'</p>'
   +tbl(['POD','Client','Current Sr','Suggested Sr','Sr hrs moved','Team hrs on client','Note'],
     SR.cli_moves.map(r=>[r[0],r[1],r[2],r[3],fmt(r[4]),fmt(r[5]),r[6]]),
     (c,i)=>i===6&&String(c).startsWith('⚠️')?'neg':'');
 }
 h+='<h3>Result per Sr after the reorganization</h3>'
 +tbl(['POD','Sr. Accountant','Reports before','Reports after','Clients before','Clients after','Ops Rhythm after','Kept task hrs after','Room after','Span after','Clients (after)'],
   SR.after.map(r=>[(r[10]?'🆕 ':'')+r[0],r[1],r[2],r[3],r[4],r[5],fmt(r[6]),fmt(r[7]),fmt(r[8]),r[9],r[11]]),
   (c,i)=>i===9?(String(c).startsWith('✅')?'':'neg'):'');
 document.getElementById('t-sr').innerHTML=h})();
/* ---------------- task detail viewer ---------------- */
const COLS=['POD','Employee','Direct manager','Role','Ideal role','Client','Type','Subtype','PMS','Activity','AHT (min)'];
const NHEAD=[...COLS,...M.map(m=>'Vol '+m),...M.map(m=>'Hrs '+m)];
let view='hybrid';
function rowsOf(){return view==='hybrid'?D.tasks_hybrid:D.tasks_current}
function opts(rows,ix){const s=new Set();rows.forEach(r=>s.add(S[r[ix]]));return ['All',...[...s].filter(x=>x).sort()]}
function selHtml(id,label,values,cur){return '<div class="f"><label>'+label+'</label><select id="'+id+'">'+values.map(v=>'<option'+(v===cur?' selected':'')+'>'+v+'</option>').join('')+'</select></div>'}
let F={pod:'All',mgr:'All',emp:'All',cli:'All'};
function filtered(){let rows=rowsOf();
 if(F.pod!=='All')rows=rows.filter(r=>S[r[0]]===F.pod);
 if(F.mgr!=='All')rows=rows.filter(r=>S[r[2]]===F.mgr);
 if(F.emp!=='All')rows=rows.filter(r=>S[r[1]]===F.emp);
 if(F.cli!=='All')rows=rows.filter(r=>S[r[5]]===F.cli);
 return rows}
function renderTD(){let rows=rowsOf();
 let h='<h2>Task detail — read-only viewer</h2><div class="fbar">'
 +'<div class="f"><label>View</label><select id="f-view"><option value="hybrid"'+(view==='hybrid'?' selected':'')+'>Hybrid (proposed)</option><option value="current"'+(view==='current'?' selected':'')+'>Current (today)</option></select></div>';
 h+=selHtml('f-pod','POD',opts(rows,0),F.pod);
 let r2=F.pod==='All'?rows:rows.filter(r=>S[r[0]]===F.pod);
 h+=selHtml('f-mgr','Direct manager',opts(r2,2),F.mgr);
 let r3=F.mgr==='All'?r2:r2.filter(r=>S[r[2]]===F.mgr);
 h+=selHtml('f-emp','Employee',opts(r3,1),F.emp);
 let r4=F.emp==='All'?r3:r3.filter(r=>S[r[1]]===F.emp);
 h+=selHtml('f-cli','Client',opts(r4,5),F.cli);
 h+='</div>';
 const rows_f=filtered();
 const nm=M.length;
 const tot=M.map((_,i)=>rows_f.reduce((a,r)=>a+r[11+nm+i],0));
 h+='<p class="note">'+fmt(rows_f.length,0)+' task rows. Total hours: '+M.map((m,i)=>m.split(' ')[0]+': '+fmt(tot[i],0)).join(' | ')+'</p>';
 if(F.pod!=='All'){
  /* pre-computed in the capacity convention (same numbers as POD Insights) */
  const src=(view==='hybrid'?D.pods:D.pods_current)[F.pod];
  const selI=M.indexOf(D.meta.month);
  if(src){
   const rrows=src.roles.map(r=>[r[0],r[1],...r.slice(2).map(x=>fmt(x,1)),fmt(r[1]-r[2+selI],1)]);
   h+='<h3>HC by role — '+F.pod+' ('+(view==='hybrid'?'hybrid':'current')+' view)</h3>'
   +tbl(['Role','Actual HC',...M.map(m=>'Req '+m),'&Delta; ('+D.meta.month.split(' ')[0]+')'],rrows,
     (c,i,r)=>i===2+nm&&Number(String(c).replace(/,/g,''))<-0.25?'neg':'');
   const crows=(src.client_rows||[]).map(r=>[r[0]+(r[1]?' '+r[1]:''),...r.slice(2).map(x=>fmt(x,2))]);
   h+='<h3>Required HC by client — '+F.pod+'</h3>'+tbl(['Client',...M.map(m=>'Req HC '+m)],crows);
  }
 }
 if(F.emp!=='All'){const byc={};rows_f.forEach(r=>{const c=S[r[5]];byc[c]=byc[c]||Array(nm).fill(0);M.forEach((_,i)=>byc[c][i]+=r[11+nm+i])});
  const sumrows=Object.entries(byc).map(([c,v])=>[c,...v.map(x=>fmt(x))]).sort((a,b)=>Number(String(b[1]).replace(/,/g,''))-Number(String(a[1]).replace(/,/g,'')));
  h+='<h3>Hours by client — '+F.emp+'</h3>'+tbl(['Client',...M.map(m=>'Hrs '+m)],sumrows);}
 const LIM=800;
 h+=(rows_f.length>LIM?'<p class="note">Showing first '+LIM+' rows — refine filters to narrow down.</p>':'');
 h+=tbl(NHEAD,rows_f.slice(0,LIM).map(r=>{
   const head=[S[r[0]],S[r[1]],S[r[2]],S[r[3]],S[r[4]],S[r[5]],S[r[6]],S[r[7]],S[r[8]],S[r[9]],r[10]];
   const nums=r.slice(11).map(x=>fmt(x));return [...head,...nums];}));
 document.getElementById('t-td').innerHTML=h;
 document.getElementById('f-view').onchange=e=>{view=e.target.value;F={pod:'All',mgr:'All',emp:'All',cli:'All'};renderTD()};
 [['f-pod','pod'],['f-mgr','mgr'],['f-emp','emp'],['f-cli','cli']].forEach(([id,k])=>{
   document.getElementById(id).onchange=e=>{F[k]=e.target.value;if(k==='pod'){F.mgr='All';F.emp='All';F.cli='All'}if(k==='mgr'){F.emp='All';F.cli='All'}renderTD()}});}
renderTD();
/* ---------------- dictionary ---------------- */
document.getElementById('t-dic').innerHTML=`
<h2>How to use this report</h2>
<ol>
<li><b>Overview</b>: the executive one-pager — how many hours and people the operation needs today vs under each hybrid scenario, and what happens if invoice goals are raised.</li>
<li><b>POD Insights</b>: pick your POD. Check the role gaps (red) — those generate the suggested New Joiners even when the POD total shows surplus, because tasks can only move to the ideal role or higher.</li>
<li><b>Task Detail</b>: filter by POD &rarr; manager &rarr; employee to see exactly what each person would work on (client, task, volume, hours per month). Select an employee to get their hours-per-client summary. "NJ Pod X Role #n" rows are the concrete task lists proposed for new hires.</li>
<li><b>Download full Excel</b> (top right): all 15 sheets — summaries, client transition, employee transition, task detail, reassignment logs.</li>
</ol>
<h2>Dictionary</h2>
<dl>
<dt>Hours model (Current / Today)</dt><dd>Staffing is sized by the hours each task takes. Example: 13,060 invoices at ~3.8 min each = 823 hrs/month = 5.2 FTEs.</dd>
<dt>Hybrid model</dt><dd>Invoices are sized by <b>daily goals</b> per PMS for Accountant I; everything else stays hours-based. Example: a Medium-Touch Appfolio AC1 in Full AP must process 75 invoices/day in 6 hours.</dd>
<dt>Full AP / Mixed AP</dt><dd>Full AP = the AC1 dedicates ${D.meta.full_ap_hours}h/day to invoices. Mixed AP = ${D.meta.mixed_ap_hours}h/day invoices + ${D.meta.mixed_other_hours}h/day other tasks. Full needs fewer heads for the same invoices.</dd>
<dt>Medium / Low Touch</dt><dd>Two goal levels from the goals sheet. Low Touch goals are higher (more invoices/day per person), so they need fewer AC1s.</dd>
<dt>FTE</dt><dd>Full-time equivalent: ${'7.5'}h productive per working day (${D.meta.working_days} days/month). 1.5 FTEs = one and a half people worth of workload.</dd>
<dt>Capacity</dt><dd>The monthly productive hours one person can deliver (typically ~130-140 hrs). Nobody in the suggested distribution exceeds their capacity.</dd>
<dt>Shrinkage (${(D.meta.shrinkage*100).toFixed(0)}%)</dt><dd>Time lost to breaks, meetings, training. Goals are discounted by it.</dd>
<dt>Ideal role</dt><dd>The role that should do each task (from the volume input). A task can be done by its ideal role or one level up (AC1 &rarr; AC2 &rarr; GA &rarr; GA II), never lower and never escalated to a Sr — Srs are supervisors. Only tasks whose ideal role IS Sr land on a Sr. Tasks with no ideal role in the sheet are resolved to the role that does most of that work across Proper (by hours), capped at Sr.</dd>
<dt>High performer rule</dt><dd>If someone already processes more invoices/day than the goal, they keep their own average; people below are raised to the goal.</dd>
<dt>Reassigned from / rebalancing</dt><dd>Tasks moved off overloaded people to peers with spare capacity (same POD, ideal role or higher, preferring who already works that client).</dd>
<dt>NJ (New Joiner)</dt><dd>A suggested hire. Created only when a POD has no eligible capacity left for a role's work. Each NJ comes with a concrete task list in Task Detail.</dd>
<dt>UNASSIGNED</dt><dd>New-client work with no owner yet (client not live / Sr pending). The suggested distribution assigns 100% of it.</dd>
<dt>Required HC</dt><dd>Task hours of a role &divide; that role's monthly capacity. Example: 21.9 hrs of GA work per day-equivalent in Pod 8 vs 20 GAs on payroll = gap of 1.9.</dd>
</dl>
<p class="note">Generated by hybrid_transition.py — parameters: ${D.meta.working_days} working days, ${(D.meta.shrinkage*100).toFixed(0)}% shrinkage, scenario ${D.meta.touch} / ${D.meta.mode}, focus month ${D.meta.month}.</p>`;
</script></body></html>
"""
