"""
Cascade ROI -> version con METAS DE FACTURAS para Accountant I.

Entrada : Capacity_Projection_Cascade_ROI_*.xlsx  (un solo archivo)
Salida  : 1) Capacity_Projection_Cascade_ROI_<fecha>_<hora>_Invoices.xlsx   el cascade con el HC requerido recalculado
          2) ..._Invoices_Comparison.html   comparacion Proper / Super POD / POD / Manager, por rol, cliente y mes

Modelo (todo por POD y por mes)
  * Facturas = Process AP, Sub-process en INVOICE_SUBTYPES, solo PROCESAMIENTO (el review no cambia).
  * Meta AC1: GOAL_PER_DAY facturas/dia en INVOICE_HRS h/dia  (=> AHT meta = INVOICE_HRS*60/GOAL_PER_DAY min).
    Quien ya es mas rapido que la meta conserva su ritmo: AHT nuevo = min(AHT actual, AHT meta).
  * Los AC1 se llenan del mas rapido al mas lento (ritmo = AHT en facturas del mes base, con >= MIN_TIX facturas).
  * Capacidad AC1 = HC actual de AC1 del POD (fila 'Accountant I (actual)' de cada WF) x AC1_PROD_HRS h/dia x dias habiles.
  * Orden de llenado:  1) facturas propias de los AC1 (a ritmo meta)
                       2) facturas de otros roles (MOVE_ORDER) hasta llenar INVOICE_HRS h/dia por AC1
                       3) el resto del tiempo (AC1_PROD_HRS) con las tareas que el AC1 ya tiene
                       4) lo que no cabe se reasigna al rol (AC2 / GA / GA II) que mas hace esa tarea en todo Proper
  * Conversion horas -> HC: se mantiene la convencion del archivo (horas con shrinkage / (7.5 h x dias habiles)).
    Horas productivas = horas con shrinkage / uplift del rol (de Baseline_Audit).
    AC1 pasa a 7.5/AC1_PROD_HRS (un AC1 entrega AC1_PROD_HRS horas productivas por dia); el resto de roles conserva su uplift.
  * PODs sin HC actual de AC1 (No POD, Pending) no cambian. Clientes sin linea de AC1 en Client_Role_Detail no mueven facturas.

Uso
  GUI : python cascade_ac1_goals.py
  CLI : python cascade_ac1_goals.py --cascade X.xlsx --out carpeta [--goal 60 --inv-hrs 5 --prod-hrs 6.8 --keep-file-uplift]
"""
import argparse
import itertools
import json
import math
import os
import re
import sys
import threading
import traceback
from collections import defaultdict
from datetime import datetime

import numpy as np
import openpyxl
import pandas as pd

INVOICE_SUBTYPES = {"billback", "credit card expense", "invoice", "invoice from wo", "non-standard invoice",
                    "reimbursement", "rubs", "utility bill"}
AC1, AC2, GA, GA2, SR = "Accountant I", "Accountant II", "General Accountant", "General Accountant II", "Sr. Accountant"
TASK_ROLES = [AC1, AC2, GA, GA2]       # 'Tasks HC' = AC1 + AC2 + GA + GA II (GA II cuenta como General Accountant en el HC actual)
STD_ROLES = (AC1, AC2, GA, GA2, SR)      # cualquier otro rol (Accounting Manager, Principal, ...) se carga como Sr. Accountant
HC_ROWS = {AC1: "Accountant I", AC2: "Accountant II", GA: "General Accountant", SR: "Sr. Accountant"}
MIN_TIX = 100          # facturas minimas en el mes base para creerle el ritmo a un AC1
TOTAL_ROW = ">>> CLIENT TOTAL"
POD_TOTAL = ">>> POD TOTAL"
HOURS_SUFFIX = ["Base Hours", "Auto Saving (Hrs)", "Auto Saving ($)", "Post-Auto Hours",
                "Adjustments (+) Hrs", "Adjustments (-) Hrs", "Final Hours", "Final FTEs"]


class Params:
    def __init__(self, goal_per_day=60.0, invoice_hrs=5.0, ac1_prod_hrs=6.8,
                 move_order=(SR, GA2, GA, AC2), dest_roles=(AC2, GA, GA2), keep_uplift=False, ga2_hours=6.0):
        self.goal_per_day = goal_per_day
        self.invoice_hrs = invoice_hrs
        self.ac1_prod_hrs = ac1_prod_hrs
        self.move_order = list(move_order)
        self.dest_roles = list(dest_roles)
        self.ga2_hours = ga2_hours               # horas/dia de un GA II (75% de 8 h); HC GA II = horas / (ga2_hours x dias habiles)
        self.keep_uplift = keep_uplift          # True: AC1 conserva el uplift actual del archivo (sin 7.5/prod_hrs)

    @property
    def goal_aht(self):
        return self.invoice_hrs * 60.0 / self.goal_per_day


# ----------------------------------------------------------------------------- helpers
def ws_df(ws):
    rows = ws.iter_rows(values_only=True)
    head = next(rows)
    return pd.DataFrame(list(rows), columns=list(head))


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def dec_places(v):
    if not num(v) or float(v) == int(v):
        return 2
    s = repr(float(v))
    return len(s.split(".")[1]) if "." in s and "e" not in s else 6


def rnd_like(new, old):
    """Redondea 'new': 4 decimales si el original tenia mas de 2 (WF por POD), si no 2 (un 352.9 es 352.90 sin ceros)."""
    return round(float(new), 4 if dec_places(old) > 2 else 2)


def months_from(df):
    out = []
    for c in df.columns:
        m = re.match(r"^M(\d+) \((\w+ \d{4})\) - Final Hours$", str(c))
        if m:
            out.append((int(m.group(1)), f"M{m.group(1)} ({m.group(2)})", m.group(2)))
    return out


# ----------------------------------------------------------------------------- load
def load(path, log):
    log("Loading workbook (takes ~1 min)...")
    wb = openpyxl.load_workbook(path)
    crd = ws_df(wb["Client_Role_Detail"])
    base = ws_df(wb["Baseline_Audit"])
    months = months_from(crd)
    if not months:
        raise ValueError("Client_Role_Detail without 'Mx (Month YYYY) - Final Hours' columns.")
    return wb, crd, base, months


def read_wf_block(ws, r0=1, r1=80):
    """{label_limpio: (fila, [7 valores])} para el bloque de waterfall de una hoja WF/Overview."""
    out = {}
    start = None
    for r in range(r0, min(r1, ws.max_row) + 1):
        a = ws.cell(r, 1).value
        if not isinstance(a, str):
            continue
        lab = a.strip().lstrip("━").strip()
        if lab == "Required Hours":
            start = r
        if start is None:
            continue
        if lab not in out:
            out[lab] = r
        if lab == "Working Days":
            break
    return out


# ----------------------------------------------------------------------------- baseline shares
def baseline_shares(base, crd_roles, P, log):
    b = base.copy()
    for c in ["Total Hrs Proc w/ Shrinkage", "Total Hrs Rev w/ Shrinkage", "Prod Hrs Proc (M1)", "Closed Tix (Proc)",
              "AHT Proc (min)", "Active % (M1)"]:
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0)
    b["inv"] = (b["Process"] == "AP") & b["Sub-process"].astype(str).str.strip().str.lower().isin(INVOICE_SUBTYPES)

    proc = b.groupby(["Client", "Processor Role"])["Total Hrs Proc w/ Shrinkage"].sum()
    rev = b.groupby(["Client", "Reviewer Role"])["Total Hrs Rev w/ Shrinkage"].sum()
    proc.index.names = rev.index.names = ["Client", "Role"]
    tot = proc.add(rev, fill_value=0.0)

    inv = b[b["inv"]]
    inv_h = inv.groupby(["Client", "Processor Role"])["Total Hrs Proc w/ Shrinkage"].sum()
    inv_h.index.names = ["Client", "Role"]
    inv = inv.assign(tix_act=inv["Closed Tix (Proc)"] * inv["Active % (M1)"] / 100.0,
                     t_aht=inv["Closed Tix (Proc)"] * inv["AHT Proc (min)"],
                     t_goal=inv["Closed Tix (Proc)"] * np.minimum(inv["AHT Proc (min)"], P.goal_aht))
    g = inv.groupby(["Client", "Processor Role"])[["tix_act", "t_aht", "t_goal"]].sum()
    g.index.names = ["Client", "Role"]
    rho = (g["t_goal"] / g["t_aht"]).where(g["t_aht"] > 0, 1.0)
    tix_inv = g["tix_act"]
    gt = inv.groupby(["Client", "Processor Role"])["Closed Tix (Proc)"].sum()
    gt.index.names = ["Client", "Role"]
    aht_cur = (g["t_aht"] / gt).where(gt > 0, 0.0)          # AHT actual promedio (min) de facturas
    goal_pace = (g["t_goal"] / gt).where(gt > 0, P.goal_aht)  # ritmo con tope de meta (min)

    # AC1 nombrados por POD: ritmo en facturas (AHT con tope de meta) y horas propias de facturas en el mes base
    a1all = b[(b["Processor Role"] == AC1) & b["Processor"].notna()]
    slots = defaultdict(list)
    for (pod, who), grp in a1all.groupby(["POD", "Processor"]):
        gi = grp[grp["inv"] & (grp["Closed Tix (Proc)"] > 0)]
        tix = gi["Closed Tix (Proc)"].sum()
        pace = float((gi["Closed Tix (Proc)"] * np.minimum(gi["AHT Proc (min)"], P.goal_aht)).sum() / tix) if tix >= MIN_TIX else P.goal_aht
        aht = gi["AHT Proc (min)"].where(gi["AHT Proc (min)"] > 0, np.nan)
        own = float((gi["Prod Hrs Proc (M1)"] * np.minimum(aht, P.goal_aht) / aht).fillna(0).sum())
        slots[str(pod).strip()].append(dict(who=who, pace=max(pace, 0.5), own=own))

    ok = b[b["Prod Hrs Proc (M1)"] > 0]
    u = (ok.groupby("Processor Role")["Total Hrs Proc w/ Shrinkage"].sum() / ok.groupby("Processor Role")["Prod Hrs Proc (M1)"].sum())
    uplift = u.to_dict()
    for r in crd_roles:
        uplift.setdefault(r, uplift.get(AC2, 1.3))

    # rol destino por tarea: el que mas horas de procesamiento acumula en todo Proper (solo roles permitidos)
    allowed = b[b["Processor Role"].isin(P.dest_roles) & ~b["inv"]]
    t = allowed.groupby(["Process", "Sub-process", "Processor Role"])["Total Hrs Proc w/ Shrinkage"].sum().reset_index()
    top = {}
    for (pr, sp), grp in t.groupby(["Process", "Sub-process"]):
        top[(pr, sp)] = grp.sort_values("Total Hrs Proc w/ Shrinkage", ascending=False)["Processor Role"].iloc[0]
    # pesos de destino por cliente (a partir de lo que HOY hace el AC1 en ese cliente, sin facturas)
    a1 = b[(b["Processor Role"] == AC1) & ~b["inv"]].copy()
    a1["dest"] = [top.get((p, s), AC2) for p, s in zip(a1["Process"], a1["Sub-process"])]
    w = a1.groupby(["Client", "dest"])["Total Hrs Proc w/ Shrinkage"].sum().unstack(fill_value=0.0)
    for r in P.dest_roles:
        if r not in w.columns:
            w[r] = 0.0
    w = w[P.dest_roles]
    glob = w.sum()
    glob = (glob / glob.sum()) if glob.sum() > 0 else pd.Series({AC2: 1.0}).reindex(P.dest_roles).fillna(0)
    dest_w = {}
    for cl, row in w.iterrows():
        s = row.sum()
        dest_w[cl] = (row / s).to_dict() if s > 0 else glob.to_dict()
    dest_w["__global__"] = glob.to_dict()

    fi = (inv_h.reindex(tot.index).fillna(0.0) / tot.where(tot > 0, 1.0)).where(tot > 0, 0.0).clip(0, 1)
    log(f"Baseline shares: {len(fi)} client-role pairs with invoice processing; uplift " +
        ", ".join(f"{k}={v:.2f}" for k, v in sorted(uplift.items()) if k in (AC1, AC2, GA, SR)))
    return dict(fi=fi.to_dict(), rho=rho.to_dict(), tix=tix_inv.to_dict(), tot=tot.to_dict(), uplift=uplift, dest_w=dest_w,
                aht_cur=aht_cur.to_dict(), goal_pace=goal_pace.to_dict(), slots=dict(slots))


# ----------------------------------------------------------------------------- AC1 roster / calendar
def ac1_actual_by_pod(wb, months):
    """HC actual de AC1 por POD y mes (fila '· Accountant I (actual)' de cada hoja WF_POD x)."""
    out = {}
    for name in wb.sheetnames:
        if not name.startswith("WF_POD "):
            continue
        ws = wb[name]
        lab = read_wf_block(ws, 1, 80)
        r = lab.get("· Accountant I (actual)")
        vals = [ws.cell(r, 2 + i).value if r else None for i in range(len(months))]
        out["POD " + name[len("WF_POD "):]] = [float(v) if num(v) else 0.0 for v in vals]
    return out


def working_days(wb, months):
    ws = wb["Capacity_Overview_Waterfall"]
    lab = read_wf_block(ws, 1, 80)
    r = lab.get("Working Days")
    return [float(ws.cell(r, 2 + i).value) if r and num(ws.cell(r, 2 + i).value) else 22.0 for i in range(len(months))]


# ----------------------------------------------------------------------------- core transform
def transform(crd, months, sh, nac1, wd, P, log):
    """Devuelve (crd_nuevo, movimientos). Solo recalcula las filas de rol; los totales se rehacen despues."""
    new = crd.copy()
    roles = new[new["Required Role"] != TOTAL_ROW]
    idx_by = defaultdict(dict)                      # pod -> (client, role) -> indice
    for i, r in roles.iterrows():
        idx_by[r["POD"]][(r["Client"], r["Required Role"])] = i
    up = sh["uplift"]
    k_ac1 = up[AC1] if P.keep_uplift else 7.5 / P.ac1_prod_hrs
    moves = []
    for mi, (mn, mlab, _) in enumerate(months):
        fcol = f"{mlab} - Final Hours"
        for pod, rows in idx_by.items():
            n_ac1 = nac1.get(pod, [0.0] * len(months))[mi]
            if n_ac1 <= 0:
                continue
            H = {k: float(crd.at[i, fcol] or 0.0) for k, i in rows.items()}
            fi = {k: sh["fi"].get(k, 0.0) for k in rows}
            Hinv = {k: H[k] * fi[k] for k in rows}
            Pinv = {k: Hinv[k] / up[k[1]] for k in rows}
            Pnp = {k: Pinv[k] * sh["rho"].get(k, 1.0) for k in rows}
            Poth = {k: (H[k] - Hinv[k]) / up[k[1]] for k in rows}
            clients_ac1 = {c for (c, r) in rows if r == AC1}
            own = sum(Pnp[k] for k in rows if k[1] == AC1)
            cap_inv = n_ac1 * P.invoice_hrs * wd[mi]
            cap_tot = n_ac1 * P.ac1_prod_hrs * wd[mi]
            # --- AC1 del POD como "slots" ordenados del mas rapido al mas lento
            named = sh["slots"].get(pod, [])
            kk = len(named)
            if kk == 0:
                sl = [dict(pace=P.goal_aht, w=n_ac1, own=0.0)]
            elif n_ac1 >= kk:
                sl = [dict(pace=x["pace"], w=1.0, own=x["own"]) for x in named]
                if n_ac1 - kk > 1e-9:
                    sl.append(dict(pace=P.goal_aht, w=n_ac1 - kk, own=0.0))
            else:
                sl = [dict(pace=x["pace"], w=n_ac1 / kk, own=x["own"]) for x in named]
            own_base = sum(x["own"] for x in sl)
            wsum = sum(x["w"] for x in sl)
            for x in sl:
                x["own_m"] = own * (x["own"] / own_base if own_base > 0 else x["w"] / wsum)
                x["free"] = max(0.0, x["w"] * P.invoice_hrs * wd[mi] - x["own_m"])
            sl.sort(key=lambda x: x["pace"])
            N = {}
            for k in rows:
                a_h = sh["aht_cur"].get(k, 0.0)
                N[k] = (Pinv[k] * 60.0 / a_h) if (a_h > 0 and k[0] in clients_ac1 and k[1] in P.move_order) else 0.0
            tau, hpc = {}, {}
            moved_p = 0.0
            n_moved = 0.0
            for role in P.move_order:
                keys = [k for k in rows if k[1] == role and N[k] > 0]
                NR = sum(N[k] for k in keys)
                if NR <= 0:
                    tau[role], hpc[role] = 0.0, 0.0
                    continue
                s_r = sum(N[k] * sh["goal_pace"].get(k, P.goal_aht) for k in keys) / NR
                rem, hrs, cnt = NR, 0.0, 0.0
                for x in sl:
                    if rem <= 1e-9:
                        break
                    pe = max(min(x["pace"], s_r), 0.5)
                    n = min(x["free"] * 60.0 / pe, rem)
                    if n <= 0:
                        continue
                    x["free"] -= n * pe / 60.0
                    rem -= n
                    hrs += n * pe / 60.0
                    cnt += n
                tau[role] = cnt / NR
                hpc[role] = (hrs / cnt) if cnt > 0 else 0.0
                moved_p += hrs
                n_moved += cnt
            used = own + moved_p
            poth_ac1 = sum(Poth[k] for k in rows if k[1] == AC1)
            keep = min(poth_ac1, max(0.0, cap_tot - used))
            phi = (1.0 - keep / poth_ac1) if poth_ac1 > 0 else 0.0

            newH = dict(H)
            disp_total = 0.0
            for (c, r) in rows:
                k = (c, r)
                if r == AC1:
                    p_inv = Pnp[k] + sum(tau[ro] * N[(c, ro)] * hpc[ro] for ro in P.move_order if (c, ro) in rows)
                    dest_ok = [d for d in P.dest_roles if (c, d) in rows]
                    ph = phi if dest_ok else 0.0
                    newH[k] = (p_inv + (1.0 - ph) * Poth[k]) * k_ac1
                    if ph > 0:
                        wts = sh["dest_w"].get(c, sh["dest_w"]["__global__"])
                        ws_ = {d: wts.get(d, 0.0) for d in dest_ok}
                        s = sum(ws_.values())
                        ws_ = {d: (v / s if s > 0 else 1.0 / len(dest_ok)) for d, v in ws_.items()}
                        for d, wv in ws_.items():
                            newH[(c, d)] += ph * Poth[k] * wv * up[d]
                        disp_total += ph * Poth[k]
                elif r in tau and c in clients_ac1:
                    newH[k] = newH[k] - tau[r] * Hinv[k]
                    pass
            for k, i in rows.items():
                new.at[i, fcol] = round(max(newH[k], 0.0), 2)
            moves.append(dict(POD=pod, Month=mlab, **{"AC1 HC (actual)": round(n_ac1, 2),
                              "Working days": wd[mi],
                              "AC1 invoice capacity (prod hrs)": round(cap_inv, 1),
                              "AC1 own invoices (prod hrs @goal)": round(own, 1),
                              "Invoices moved to AC1 (prod hrs)": round(moved_p, 1),
                              "Invoices moved to AC1 (count)": round(n_moved),
                              "Avg pace of receiving AC1 (min)": round(moved_p * 60.0 / n_moved, 2) if n_moved > 0 else 0.0,
                              "AC1 invoice time used %": round(100.0 * used / cap_inv, 1) if cap_inv > 0 else 0.0,
                              "AC1 other tasks (prod hrs, today)": round(poth_ac1, 1),
                              "AC1 other tasks displaced (prod hrs)": round(disp_total, 1),
                              "Displaced % of AC1 other tasks": round(100.0 * phi, 1)}))
    return new, pd.DataFrame(moves)


def rebuild_crd(new, old, months, hpf, ga2k=1.0):
    """A partir de Final Hours nuevo reconstruye Base/Post-Auto/FTEs y los CLIENT TOTAL."""
    out = new.copy()
    isrole = out["Required Role"] != TOTAL_ROW
    for mi, (mn, mlab, _) in enumerate(months):
        f, b, pa = f"{mlab} - Final Hours", f"{mlab} - Base Hours", f"{mlab} - Post-Auto Hours"
        ap, am = f"{mlab} - Adjustments (+) Hrs", f"{mlab} - Adjustments (-) Hrs"
        fte = f"{mlab} - Final FTEs"
        of = pd.to_numeric(old[f], errors="coerce").fillna(0.0)
        nf = pd.to_numeric(out[f], errors="coerce").fillna(0.0)
        ratio = pd.Series(np.where(of > 0, nf / of.where(of > 0, 1.0), 1.0), index=out.index)
        for col in (b,):
            out.loc[isrole, col] = (pd.to_numeric(old[col], errors="coerce").fillna(0.0) * ratio)[isrole].round(2)
        adj = (pd.to_numeric(out[ap], errors="coerce").fillna(0.0) - pd.to_numeric(out[am], errors="coerce").fillna(0.0))
        out.loc[isrole, pa] = (nf - adj)[isrole].round(2)
        kk = pd.Series(np.where(out["Required Role"] == GA2, ga2k, 1.0), index=out.index)
        out.loc[isrole, fte] = (nf / (hpf[mi] * kk))[isrole].round(4)
    # totales por cliente
    key = ["POD", "Sr. Accountant", "Client"]
    cols = [c for c in out.columns if any(str(c).startswith(m[1]) for m in months)]
    sums = out[isrole].groupby(key, sort=False)[cols].sum()
    for i in out.index[~isrole]:
        k = (out.at[i, "POD"], out.at[i, "Sr. Accountant"], out.at[i, "Client"])
        if k in sums.index:
            for c in cols:
                out.at[i, c] = round(float(sums.at[k, c]), 4 if c.endswith("FTEs") else 2)
    return out


def merge_mgmt(crd, months):
    """Roles por encima de Sr (Accounting Manager, Principal, ...) se cargan como Sr. Accountant.
    Las horas se suman a la fila Sr del cliente (o la fila toma el rol Sr si no existe) y la fila origen queda en 0."""
    out = crd.copy()
    out["__label"] = out["Required Role"]
    out["__rolen"] = out["Required Role"]
    isrole = out["Required Role"] != TOTAL_ROW
    cols = [c for c in out.columns if any(str(c).startswith(m[1]) for m in months)]
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for k, g in out[isrole].groupby(["POD", "Sr. Accountant", "Client"], sort=False):
        mg = [i for i in g.index if g.at[i, "Required Role"] not in STD_ROLES]
        if not mg:
            continue
        sr = [i for i in g.index if g.at[i, "Required Role"] == SR]
        if sr:
            tgt = sr[0]
        else:
            tgt = mg[0]
            out.at[tgt, "__label"] = SR
            out.at[tgt, "__rolen"] = SR
            mg = mg[1:]
        for i in mg:
            for c in cols:
                out.at[tgt, c] = float(out.at[tgt, c] or 0.0) + float(out.at[i, c] or 0.0)
                out.at[i, c] = 0.0
            out.at[i, "__label"] = f"{out.at[i, 'Required Role']} → Sr"
            out.at[i, "__rolen"] = SR
    return out


# ----------------------------------------------------------------------------- aggregations
def summary_by_pod(crd, months):
    r = crd[crd["Required Role"] != TOTAL_ROW]
    if "__rolen" in r.columns:
        r = r.assign(**{"Required Role": r["__rolen"]})
    cols = [c for c in crd.columns if any(str(c).startswith(m[1]) for m in months)]
    g = r.groupby(["POD", "Required Role"], sort=False)[cols].sum().round(4).reset_index()
    t = r.groupby("POD", sort=False)[cols].sum().round(4).reset_index()
    t["Required Role"] = POD_TOTAL
    return pd.concat([g, t], ignore_index=True)


def pod_x_sr(crd, months):
    r = crd[crd["Required Role"] != TOTAL_ROW]
    if "__rolen" in r.columns:
        r = r.assign(**{"Required Role": r["__rolen"]})
    cols = [c for c in crd.columns if any(str(c).startswith(m[1]) for m in months)]
    return r.groupby(["POD", "Sr. Accountant", "Required Role"], sort=False)[cols].sum().round(4).reset_index()


def client_fte(crd, months):
    r = crd[crd["Required Role"] != TOTAL_ROW]
    out = r.groupby(["POD", "Sr. Accountant", "Client"], sort=False).agg(
        **{f"{m[1]} FTEs": (f"{m[1]} - Final FTEs", "sum") for m in months},
        **{f"{m[1]} Hrs": (f"{m[1]} - Final Hours", "sum") for m in months}).round(4).reset_index()
    return out


def unit_aggs(crd, months, hpf=None):
    """Filas de rol con columnas auxiliares F (horas finales), B (base), E (FTEs) por mes, para deltas del waterfall."""
    r = crd[crd["Required Role"] != TOTAL_ROW].copy()
    for mi, (mn, mlab, _) in enumerate(months):
        r[f"F{mi}"] = pd.to_numeric(r[f"{mlab} - Final Hours"], errors="coerce").fillna(0.0)
        r[f"B{mi}"] = pd.to_numeric(r[f"{mlab} - Base Hours"], errors="coerce").fillna(0.0)
        r[f"E{mi}"] = pd.to_numeric(r[f"{mlab} - Final FTEs"], errors="coerce").fillna(0.0)
    return r


def agg_for(r, months, mask, rolecol="Required Role"):
    sub = r[mask]
    out = []
    for mi in range(len(months)):
        d = {"H": sub[f"F{mi}"].sum(), "B": sub[f"B{mi}"].sum()}
        for role in (AC1, AC2, GA, GA2, SR):
            d[role] = sub.loc[sub[rolecol] == role, f"E{mi}"].sum()
        d["ALL"] = sub[f"E{mi}"].sum()
        out.append(d)
    return out


# ----------------------------------------------------------------------------- writing tables
def update_tables(wb, frames, months, log):
    """Recorre todas las hojas; cualquier tabla con la misma cabecera que Client_Role_Detail / Summary_by_POD /
    POD_x_SrAccountant / Client_FTEs_by_Month se actualiza por llave (POD, Sr, Client, Rol)."""
    n_cells = 0
    for ws in wb.worksheets:
        r = 1
        maxr = ws.max_row
        while r <= maxr:
            if ws.cell(r, 1).value == "POD":
                hdr = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
                hdr_s = [str(h) for h in hdr]
                kind = None
                if "Required Role" in hdr_s and any(h.endswith(" - Final Hours") for h in hdr_s):
                    kind = "crd" if "Client" in hdr_s else ("podsr" if "Sr. Accountant" in hdr_s else "summary")
                elif hdr_s[:3] == ["POD", "Sr. Accountant", "Client"] and any(h.endswith(" FTEs") for h in hdr_s) and "MRR ($)" in hdr_s:
                    kind = "cfte"
                if kind:
                    keycols = {"crd": ["POD", "Sr. Accountant", "Client", "Required Role"],
                               "podsr": ["POD", "Sr. Accountant", "Required Role"],
                               "summary": ["POD", "Required Role"],
                               "cfte": ["POD", "Sr. Accountant", "Client"]}[kind]
                    kpos = [hdr_s.index(k) + 1 for k in keycols]
                    df = frames[kind].set_index(keycols)
                    vcols = [(c + 1, h) for c, h in enumerate(hdr_s) if h in df.columns]
                    rr = r + 1
                    while rr <= maxr and ws.cell(rr, 1).value is not None:
                        key = tuple(ws.cell(rr, c).value for c in kpos)
                        key = key[0] if len(key) == 1 else key
                        role_c = (hdr_s.index("Required Role") + 1) if "Required Role" in hdr_s else None
                        if key not in df.index and kind in ("summary", "podsr") and role_c:
                            rv = ws.cell(rr, role_c).value
                            if isinstance(rv, str) and rv not in STD_ROLES and not rv.startswith(">>>"):
                                for c, h in vcols:                      # rol por encima de Sr: sus horas ya viven en la fila Sr
                                    if num(ws.cell(rr, c).value) and ws.cell(rr, c).value != 0:
                                        ws.cell(rr, c).value = 0.0
                                        n_cells += 1
                                ws.cell(rr, role_c).value = f"{rv} → Sr"
                        if key in df.index:
                            row = df.loc[key]
                            if isinstance(row, pd.DataFrame):
                                row = row.iloc[0]
                            if kind == "crd" and "__label" in row.index and role_c and row["__label"] != ws.cell(rr, role_c).value:
                                ws.cell(rr, role_c).value = row["__label"]
                            for c, h in vcols:
                                if h.startswith("__"):
                                    continue
                                v = row[h]
                                if pd.notna(v) and num(ws.cell(rr, c).value):
                                    nv = float(v)
                                    if nv != ws.cell(rr, c).value:
                                        ws.cell(rr, c).value = nv
                                        n_cells += 1
                        rr += 1
                    r = rr
                    continue
            r += 1
    log(f"Tables updated: {n_cells:,} cells")


# ----------------------------------------------------------------------------- waterfalls
def fit_role_costs(wb, months):
    X, Y = [], []
    for name in wb.sheetnames:
        if not name.startswith("WF_POD "):
            continue
        ws = wb[name]
        lab = read_wf_block(ws, 1, 80)
        need = [lab.get(k) for k in ("· Accountant I", "· Accountant II", "· General Accountant", "· Sr. Accountant", "Capacity Cost ($)")]
        if None in need:
            continue
        for i in range(len(months)):
            v = [ws.cell(r, 2 + i).value for r in need]
            if all(num(x) for x in v):
                X.append(v[:4])
                Y.append(v[4])
    if len(Y) < 8:
        return {AC1: 1140.0, AC2: 1369.0, GA: 1900.0, SR: 2536.0}
    sol = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
    return {AC1: float(round(sol[0], 2)), AC2: float(round(sol[1], 2)), GA: float(round(sol[2], 2)), SR: float(round(sol[3], 2))}


def setv(ws, r, c, v):
    if r is None:
        return
    cur = ws.cell(r, c).value
    if num(cur) or cur in (None,):
        ws.cell(r, c).value = v


def update_waterfall(ws, lab, old, new, costs, months, style_hint=None, round_hc=None):
    """Actualiza un bloque de waterfall (hoja WF, Overview o bloque de Sr) con los deltas old->new de la unidad."""
    g = lambda k: lab.get(k)
    results = []
    for mi in range(len(months)):
        col = 2 + mi
        o, n = old[mi], new[mi]
        dH = n["H"] - o["H"]
        ratio_h = (n["H"] / o["H"]) if o["H"] else 1.0
        rowv = lambda k: (ws.cell(g(k), col).value if g(k) else None)
        # --- horas
        req_old = rowv("Required Hours")
        if num(req_old):
            req_new = rnd_like(req_old + dH, req_old)
            ws.cell(g("Required Hours"), col).value = req_new
            cur, shr = rowv("Current Customer Hours"), rowv("Shrinkage (Hrs)")
            if num(cur) and num(shr):
                if abs(cur + shr - req_old) < 1.0:          # estilo WF: Current + Shrinkage = Required
                    cur_n = cur * (req_new / req_old) if req_old else cur
                    shr_n = req_new - cur_n
                else:                                        # estilo Overview: Current + Shrinkage = Base pre-auto
                    f = (n["B"] / o["B"]) if o["B"] else 1.0
                    cur_n, shr_n = cur * f, shr * f
                ws.cell(g("Current Customer Hours"), col).value = rnd_like(cur_n, cur) if dec_places(cur) <= 2 else cur_n
                ws.cell(g("Shrinkage (Hrs)"), col).value = rnd_like(shr_n, shr) if dec_places(shr) <= 2 else shr_n
            for k in ("(+) New Customer Hours", "(-) Confirmed Churn (Hrs)"):
                v = rowv(k)
                if num(v):
                    ws.cell(g(k), col).value = rnd_like(v * ratio_h, v)
        # --- HC requerido (el total es la suma de las filas de rol, incluida GA II)
        d_all = n["ALL"] - o["ALL"]
        role_new = {}
        for role, nm in HC_ROWS.items():
            v = rowv("· " + nm)
            if num(v):
                role_new[role] = rnd_like(v + (n[role] - o[role]), v)
                ws.cell(g("· " + nm), col).value = role_new[role]
        ga_cell = rowv("· General Accountant")
        if g("· General Accountant II") and num(ga_cell):
            role_new[GA2] = rnd_like(n[GA2], ga_cell)
            ws.cell(g("· General Accountant II"), col).value = role_new[GA2]
        v = rowv("Required HC (FTEs)")
        req_hc_new = None
        if num(v):
            if all(r in role_new for r in STD_ROLES):
                req_hc_new = rnd_like(sum(role_new[r] for r in STD_ROLES), v)
            else:
                req_hc_new = rnd_like(v + d_all, v)
            ws.cell(g("Required HC (FTEs)"), col).value = req_hc_new
        tk = rowv("Tasks HC Required")
        tk_new = None
        if num(tk):
            if all(r in role_new for r in TASK_ROLES):
                tk_new = rnd_like(sum(role_new[r] for r in TASK_ROLES), tk)
            else:
                tk_new = rnd_like(tk + sum(n[r] - o[r] for r in TASK_ROLES), tk)
            ws.cell(g("Tasks HC Required"), col).value = tk_new
        # --- deltas contra HC actual (el HC actual de General Accountant incluye a los GA II)
        act = rowv("Actual HC (Report)")
        if num(act) and req_hc_new is not None:
            ws.cell(g("HC Δ (Actual − Required)"), col).value = round(act - req_hc_new, 2)
        for role, nm in HC_ROWS.items():
            a_ = rowv("· " + {AC1: "Accountant I", AC2: "Accountant II", GA: "General Acc.", SR: "Sr. Accountant"}[role] + " (actual)")
            if num(a_) and role in role_new:
                req_r = role_new[role] + (role_new.get(GA2, 0.0) if role == GA else 0.0)
                ws.cell(g("· Δ " + nm), col).value = round(a_ - req_r, 2)
        hired = rowv("Tasks HC Hired")
        if num(hired) and tk_new is not None:
            ws.cell(g("Δ Tasks HC (Over/Under)"), col).value = hired - tk_new
        # --- costo / margen
        cc = rowv("Capacity Cost ($)")
        if num(cc):
            dcost = sum(costs[r] * (n[r] - o[r]) for r in costs)
            cc_new = cc + dcost
            ws.cell(g("Capacity Cost ($)"), col).value = cc_new
            mrr = rowv("MRR ($)")
            if num(mrr):
                ws.cell(g("Capacity Margin ($)"), col).value = mrr - cc_new
                if mrr:
                    ws.cell(g("Capacity Margin (%)"), col).value = (mrr - cc_new) / mrr * 100.0
        results.append(dict(H_new=n["H"], H_old=o["H"]))
    return results


def update_overview_forecast(ws, lab, old_all, new_all, months):
    """Filas de forecast del Overview (HC nuevo por rol escala con el HC requerido por rol) + hoja MRR_Forecast."""
    names = {AC1: "Fcast HC — Accountant I", AC2: "Fcast HC — Accountant II", GA: "Fcast HC — General Accountant",
             SR: "Fcast HC — Sr. Accountant"}
    out = {}
    for mi in range(len(months)):
        col = 2 + mi
        newhc = 0.0
        vals = {}
        for role, key in names.items():
            r = lab.get(key)
            v = ws.cell(r, col).value if r else None
            if not num(v) or not old_all[mi][role]:
                continue
            nv = v * (new_all[mi][role] / old_all[mi][role])
            ws.cell(r, col).value = nv
            vals[role] = nv
            newhc += nv
        g = lambda k: lab.get(k)
        rv = lambda k: ws.cell(g(k), col).value if g(k) else None
        tk = rv("Tasks HC Required")
        if not vals:                       # meses sin forecast: la fila Fcast espeja el HC de tareas actual
            fr = rv("Fcast Tasks HC Required")
            if num(fr) and num(tk):
                ws.cell(g("Fcast Tasks HC Required"), col).value = tk
                hired = rv("Fcast Tasks HC Hired")
                if num(hired):
                    ws.cell(g("Fcast Δ Tasks HC (Over/Under)"), col).value = hired - tk
            continue
        ft = sum(vals.get(r, 0.0) for r in TASK_ROLES)
        if g("Fcast Tasks HC Required") and num(tk):
            ws.cell(g("Fcast Tasks HC Required"), col).value = tk + ft
            hired = rv("Fcast Tasks HC Hired")
            if num(hired):
                ws.cell(g("Fcast Δ Tasks HC (Over/Under)"), col).value = hired - (tk + ft)
        if g("New HC Required"):
            ws.cell(g("New HC Required"), col).value = newhc
        act = rv("Actual HC (Report)")
        if num(act) and g("Forecasted HC (Actual + New)"):
            ws.cell(g("Forecasted HC (Actual + New)"), col).value = act + newhc
            d = rv("HC Δ (Actual − Required)")
            if num(d) and g("Forecast Over/Under"):
                ws.cell(g("Forecast Over/Under"), col).value = d - newhc
        out[mi] = dict(vals=vals, ft=ft, newhc=newhc, tk=(tk + ft) if num(tk) else None)
    return out


def update_mrr_forecast_sheet(wb, ov_vals, months):
    if "MRR_Forecast" not in wb.sheetnames or "Capacity_Overview_Waterfall" not in wb.sheetnames:
        return
    ws = wb["MRR_Forecast"]
    hdr = {str(ws.cell(1, c).value): c for c in range(1, ws.max_column + 1)}
    cmap = {AC1: "HC — Accountant I", AC2: "HC — Accountant II", GA: "HC — General Accountant", SR: "HC — Sr. Accountant"}
    for r in range(2, ws.max_row + 1):
        m = re.match(r"M(\d+)", str(ws.cell(r, 1).value or ""))
        if not m or int(m.group(1)) - 1 not in ov_vals:
            continue
        d = ov_vals[int(m.group(1)) - 1]
        for role, h in cmap.items():
            if h in hdr and role in d["vals"]:
                ws.cell(r, hdr[h]).value = d["vals"][role]
        if "Tasks HC Required" in hdr and d["tk"] is not None:
            ws.cell(r, hdr["Tasks HC Required"]).value = d["tk"]
            hired = ws.cell(r, hdr["Tasks HC Hired"]).value if "Tasks HC Hired" in hdr else None
            if num(hired):
                ws.cell(r, hdr["Δ Tasks HC (Over/Under)"]).value = hired - d["tk"]


def director_pods(ws_wf, pods_by_hours, months):
    """Para hojas WF de directores: busca el subconjunto de PODs cuyas horas finales suman el Required Hours de la hoja."""
    lab = read_wf_block(ws_wf, 1, 80)
    r = lab["Required Hours"]
    target = [ws_wf.cell(r, 2 + i).value for i in range(len(months))]
    pods = list(pods_by_hours)
    best = None
    for k in range(1, len(pods) + 1):
        for combo in itertools.combinations(pods, k):
            err = max(abs(sum(pods_by_hours[p][i] for p in combo) - target[i]) for i in range(len(months)) if num(target[i]))
            if err < 1.0:
                best = combo
                break
        if best:
            break
    return set(best) if best else None


def insert_ga2_rows(wb, log):
    """Agrega la fila '· General Accountant II' (Required HC) debajo de '· General Accountant' en cada bloque de waterfall."""
    n = 0
    for name in wb.sheetnames:
        if not (name.startswith("WF_") or name in ("Capacity_Overview_Waterfall", "Sr_Accountant_Waterfalls")):
            continue
        ws = wb[name]
        if name == "Sr_Accountant_Waterfalls":
            starts = [r for r in range(1, ws.max_row + 1) if isinstance(ws.cell(r, 1).value, str) and ws.cell(r, 1).value.startswith("▶ ")]
            ranges = [(r0, (starts[i + 1] - 1) if i + 1 < len(starts) else ws.max_row) for i, r0 in enumerate(starts)]
        else:
            ranges = [(1, 80)]
        pos = []
        for r0, r1 in ranges:
            lab = read_wf_block(ws, r0, r1)
            if "Required Hours" in lab and "· General Accountant" in lab and "· General Accountant II" not in lab:
                pos.append(lab["· General Accountant"])
        if not pos:
            continue
        heights = {r: d.height for r, d in ws.row_dimensions.items() if d.height is not None}
        for r in sorted(pos, reverse=True):
            ws.insert_rows(r + 1)
            for c in range(1, ws.max_column + 1):
                ws.cell(r + 1, c)._style = ws.cell(r, c)._style
            ws.cell(r + 1, 1).value = str(ws.cell(r, 1).value).replace("General Accountant", "General Accountant II")
            for c in range(2, 9):
                ws.cell(r + 1, c).value = 0
            n += 1
        if len(ws.row_dimensions) > 1:
            for r in list(ws.row_dimensions.keys()):
                del ws.row_dimensions[r]
            for r, h in heights.items():
                ws.row_dimensions[r + sum(1 for p in pos if p < r)].height = h
    log(f"GA II rows inserted in {n} waterfall blocks")


def process_waterfalls(wb, crd_old, crd_new, months, hpf, log):
    costs = fit_role_costs(wb, months)
    log(f"Role costs fitted from WF sheets: {costs}")
    insert_ga2_rows(wb, log)
    ro, rn = unit_aggs(crd_old, months), unit_aggs(crd_new, months)
    pods_hours = {p: [ro.loc[ro["POD"] == p, f"F{i}"].sum() for i in range(len(months))] for p in ro["POD"].unique()}
    changes = []        # para el resumen: (unit, month_idx, metric, before, after)

    def snapshot(ws, lab, unit):
        keys = ["Required Hours", "Required HC (FTEs)", "· Accountant I", "· Accountant II", "· General Accountant",
                "· Sr. Accountant", "Actual HC (Report)", "HC Δ (Actual − Required)", "Tasks HC Required",
                "Tasks HC Hired", "Δ Tasks HC (Over/Under)", "Capacity Cost ($)", "Capacity Margin ($)", "Capacity Margin (%)",
                "· Δ Accountant I", "· Δ Accountant II", "· Δ General Accountant", "· Δ Sr. Accountant"]
        return {k: [ws.cell(lab[k], 2 + i).value if k in lab else None for i in range(len(months))] for k in keys}

    snaps = {}
    for name in wb.sheetnames:
        if not name.startswith("WF_") and name != "Capacity_Overview_Waterfall":
            continue
        ws = wb[name]
        lab = read_wf_block(ws, 1, 80)
        if "Required Hours" not in lab:
            continue
        if name == "Capacity_Overview_Waterfall":
            mask_old = pd.Series(True, index=ro.index)
            unit = "Total Proper (Overview)"
        elif name == "WF_No POD":
            mask_old, unit = ro["POD"] == "No POD", "No POD"
        elif name == "WF_Pending":
            mask_old, unit = ro["POD"] == "Pending", "Pending"
        elif name.startswith("WF_POD "):
            p = "POD " + name[len("WF_POD "):]
            mask_old, unit = ro["POD"] == p, p
        else:
            combo = director_pods(ws, pods_hours, months)
            if not combo:
                log(f"  ! {name}: could not match PODs, skipped")
                continue
            mask_old, unit = ro["POD"].isin(combo), name[3:] + " (" + ", ".join(sorted(combo)) + ")"
        before = snapshot(ws, lab, unit)
        o, n = agg_for(ro, months, mask_old), agg_for(rn, months, mask_old, "__rolen")
        update_waterfall(ws, lab, o, n, costs, months)
        after = snapshot(ws, lab, unit)
        snaps[name] = dict(unit=unit, before=before, after=after, o=o, n=n)
        if name == "Capacity_Overview_Waterfall":
            ov_vals = update_overview_forecast(ws, lab, o, n, months)
            update_mrr_forecast_sheet(wb, ov_vals, months)

    # Sr_Accountant_Waterfalls: bloques '▶ Sr'
    if "Sr_Accountant_Waterfalls" in wb.sheetnames:
        ws = wb["Sr_Accountant_Waterfalls"]
        starts = [r for r in range(1, ws.max_row + 1) if isinstance(ws.cell(r, 1).value, str) and ws.cell(r, 1).value.startswith("▶ ")]
        for si, r0 in enumerate(starts):
            r1 = (starts[si + 1] - 1) if si + 1 < len(starts) else ws.max_row
            sr = ws.cell(r0, 1).value[2:].strip()
            lab = read_wf_block(ws, r0, r1)
            if "Required Hours" not in lab:
                continue
            mask = ro["Sr. Accountant"] == sr
            if not mask.any():
                continue
            o, n = agg_for(ro, months, mask), agg_for(rn, months, mask, "__rolen")
            update_waterfall(ws, lab, o, n, {}, months)
            # filas por cliente debajo de 'Working Days'
            rr = lab["Working Days"] + 1
            while rr <= r1 and isinstance(ws.cell(rr, 1).value, str) and ws.cell(rr, 1).value.strip().startswith("· "):
                cl = ws.cell(rr, 1).value.strip()[2:].strip()
                for mi in range(len(months)):
                    sub_o = ro[(ro["Sr. Accountant"] == sr) & (ro["Client"] == cl)]
                    sub_n = rn[(rn["Sr. Accountant"] == sr) & (rn["Client"] == cl)]
                    cur = ws.cell(rr, 2 + mi).value
                    if num(cur) and len(sub_o):
                        d = sub_n[f"E{mi}"].sum() - sub_o[f"E{mi}"].sum()
                        ws.cell(rr, 2 + mi).value = round(max(cur + d, 0.0), 2)
                rr += 1
    return snaps, costs


# ----------------------------------------------------------------------------- reports
def add_params_sheet(wb, P, moves, costs):
    name = "AC1_Goal_Params"
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name)
    ws.append(["Parameter", "Value"])
    for k, v in [("Invoice goal (invoices / day / AC1)", P.goal_per_day), ("Hours per day on invoices (AC1)", P.invoice_hrs),
                 ("AC1 productive hours per day", P.ac1_prod_hrs), ("Goal AHT (min)", round(P.goal_aht, 2)),
                 ("AC1 hours->HC conversion", "file uplift kept" if P.keep_uplift else "7.5 / AC1 productive hours"), ("GA II hours per day (HC = hours / (this x working days))", P.ga2_hours), ("Roles above Sr", "loaded as Sr. Accountant"), ("Move order", " > ".join(P.move_order)), ("Displaced tasks destination", " / ".join(P.dest_roles)),
                 ("Note", "Values in this workbook are hardcoded (no formulas). Employee_Level and Client_Management_Hrs are NOT recalculated.")]:
        ws.append([k, v])
    ws.append([])
    ws.append(list(moves.columns))
    for r in moves.itertuples(index=False):
        ws.append(list(r))
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 60


# ----------------------------------------------------------------------------- hierarchy + HTML
ROLE_GROUP = {AC1: "AC1", AC2: "AC2", GA: "GA", GA2: "GA II", SR: "Sr"}      # cualquier otro rol -> Sr


def pod_hierarchy(wb, crd, months):
    """POD -> Super POD (hojas WF de directores: subconjunto de PODs cuyas horas suman el Required Hours de la hoja)."""
    r = crd[crd["Required Role"] != TOTAL_ROW]
    pods_hours = {p: [pd.to_numeric(r.loc[r["POD"] == p, f"{m[1]} - Final Hours"], errors="coerce").sum() for m in months]
                  for p in r["POD"].unique()}
    hier = {}
    for name in wb.sheetnames:
        if name.startswith("WF_") and not name.startswith("WF_POD ") and name not in ("WF_No POD", "WF_Pending"):
            combo = director_pods(wb[name], pods_hours, months)
            if combo:
                for p in combo:
                    hier[p] = name[3:]
    for p in pods_hours:
        hier.setdefault(p, "Unassigned")
    return hier


def actual_hc_by_pod(wb, months):
    out = {}
    keys = {"AC1": "· Accountant I (actual)", "AC2": "· Accountant II (actual)", "GA": "· General Acc. (actual)",
            "Sr": "· Sr. Accountant (actual)"}
    for name in wb.sheetnames:
        if not name.startswith("WF_POD "):
            continue
        ws = wb[name]
        lab = read_wf_block(ws, 1, 80)
        d = {}
        for k, lb in keys.items():
            rr = lab.get(lb)
            d[k] = [round(float(ws.cell(rr, 2 + i).value), 2) if rr and num(ws.cell(rr, 2 + i).value) else 0.0
                    for i in range(len(months))]
        out["POD " + name[len("WF_POD "):]] = d
    return out


def build_html(path, crd_old, crd_new, months, hpf, hier, actual, moves, P, stamp):
    ro = crd_old[crd_old["Required Role"] != TOTAL_ROW]
    rn = crd_new.loc[ro.index]
    rows = []
    for i in ro.index:
        r = ro.loc[i]
        old = [round(float(pd.to_numeric(ro.at[i, f"{m[1]} - Final Hours"], errors="coerce") or 0.0), 1) for m in months]
        new = [round(float(pd.to_numeric(rn.at[i, f"{m[1]} - Final Hours"], errors="coerce") or 0.0), 1) for m in months]
        if not any(old) and not any(new):
            continue
        rows.append([r["POD"], r["Sr. Accountant"], r["Client"], ROLE_GROUP.get(r["Required Role"], "Sr"), old, new])
    mv = moves.copy()
    data = dict(months=[m[2] for m in months], hpf=[round(h, 2) for h in hpf], hpf2=[round(h * P.ga2_hours / 7.5, 2) for h in hpf], rows=rows, hier=hier, actual=actual,
                moves=mv.to_dict("records"),
                params=dict(goal=P.goal_per_day, hrs=P.invoice_hrs, prod=P.ac1_prod_hrs, aht=round(P.goal_aht, 2),
                            keep_uplift=P.keep_uplift, ga2=P.ga2_hours, order=P.move_order, dest=P.dest_roles), stamp=stamp)
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    open(path, "w", encoding="utf-8").write(HTML_TEMPLATE.replace("__DATA__", js))
    prerender_html(path)


def prerender_html(path):
    """Guarda la pagina ya dibujada (DOM) para que se vea aunque el visor no ejecute JavaScript (vista previa de apps)."""
    import subprocess
    cands = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]
    for exe in cands:
        if not os.path.exists(exe):
            continue
        try:
            out = subprocess.run([exe, "--headless", "--disable-gpu", "--virtual-time-budget=5000", "--dump-dom",
                                  "file:///" + os.path.abspath(path).replace("\\", "/")],
                                 capture_output=True, timeout=90).stdout.decode("utf-8", "replace")
            if 'class="card"' in out and "<script>" in out:
                if "<meta charset" not in out.lower():
                    out = out.replace("<head>", '<head><meta charset="utf-8">', 1)
                if not out.lstrip().lower().startswith("<!doctype"):
                    out = "<!doctype html>\n" + out
                open(path, "w", encoding="utf-8").write(out)
                return True
        except Exception:
            pass
    return False


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Required HC - Current vs Invoice Distribution</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2230;--mut:#667085;--line:#e3e6ec;--acc:#2f5bea;--good:#117a4d;--bad:#b42318;
--c0:#2f5bea;--c1:#12a594;--c2:#e5a00d;--c3:#8e5bd6;--c4:#d6455d;--c5:#98a2b3}
@media (prefers-color-scheme:dark){:root{--bg:#10131a;--card:#181c26;--ink:#e8ebf2;--mut:#98a2b3;--line:#2a3040;--acc:#7c9bff;--good:#4cc38a;--bad:#ff7a70;
--c0:#7c9bff;--c1:#3ccfbd;--c2:#f2b93b;--c3:#b48cf0;--c4:#ff7d92;--c5:#667085}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{padding:16px 20px 8px}h1{font-size:19px;margin:0 0 2px}.sub{color:var(--mut);font-size:12px}
.wrap{padding:0 20px 40px;max-width:1500px;margin:auto}
.bar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0;position:sticky;top:0;z-index:5}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;background:transparent;color:var(--ink);padding:6px 12px;cursor:pointer;font:inherit}
.seg button.on{background:var(--acc);color:#fff}
select,input{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font:inherit}
label.l{color:var(--mut);font-size:12px;margin-right:4px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:10px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{color:var(--mut);font-size:12px}.card .v{font-size:22px;font-weight:650;margin-top:2px}.card .d{font-size:12px;margin-top:2px}
.good{color:var(--good)}.bad{color:var(--bad)}.mut{color:var(--mut)}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0;overflow:auto}
h2{font-size:15px;margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mut);font-weight:600;font-size:12px;position:sticky;top:0;background:var(--card)}
th:first-child,td:first-child{text-align:left}td.lbl{color:var(--mut);padding-left:22px}
tr.tot td{font-weight:650;border-top:2px solid var(--line)}
tr.hd td{background:color-mix(in srgb,var(--acc) 7%,var(--card));font-weight:650}
.tabs{display:flex;gap:6px;margin:12px 0 0}.tabs button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 14px;border-radius:8px 8px 0 0;cursor:pointer;font:inherit}
.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin:6px 0}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
.sb{display:flex;height:9px;border-radius:3px;overflow:hidden;background:var(--line);min-width:120px}.sb b{display:block;height:100%}
.ent{display:grid;grid-template-columns:150px 1fr 90px;gap:8px;align-items:center;padding:3px 0;cursor:pointer}.ent:hover{background:color-mix(in srgb,var(--acc) 6%,transparent)}
.track{position:relative;height:14px;background:var(--line);border-radius:3px}.track .a{position:absolute;left:0;top:0;height:100%;background:var(--c5);border-radius:3px;opacity:.55}
.track .b{position:absolute;left:0;top:3px;height:8px;background:var(--acc);border-radius:3px}
small.note{color:var(--mut)}
th.s{cursor:pointer}
</style></head><body>
<header><h1>Required HC - current vs. invoice distribution (AC1 goals)</h1>
<div class="sub" id="sub"></div></header>
<div class="wrap">
<div class="bar">
 <span><label class="l">Level</label><span class="seg" id="lvl"></span></span>
 <span><label class="l">View</label><select id="ent"></select></span>
 <span><label class="l">Unit</label><span class="seg" id="unit"></span></span>
 <span><label class="l">Month</label><select id="mon"></select></span>
</div>
<div class="tabs" id="tabs"></div>
<div id="p_over">
 <div class="cards" id="cards"></div>
 <section><h2>Required by role &mdash; <span id="t1"></span></h2><div class="legend" id="leg"></div><div id="tbl"></div></section>
 <section><h2>Month by month: current vs. with invoice distribution</h2><div id="chart"></div></section>
 <section id="cmpsec"><h2 id="cmph"></h2><div id="cmp"></div></section>
</div>
<div id="p_cli" style="display:none">
 <section><h2>Clients and required roles &mdash; <span id="t2"></span></h2>
 <div style="margin:4px 0 8px"><input id="q" placeholder="Search client..." size="28"> <small class="note">Click a column to sort. Bars: role mix, top = current, bottom = with invoices.</small></div>
 <div id="cli"></div></section>
</div>
<div id="p_mov" style="display:none"><section><h2>How AC1s fill up &mdash; <span id="t3"></span></h2><div id="mov"></div>
<small class="note">AC1 invoice capacity = AC1 HC (actual) x shift hours on invoices x working days. Own invoices stay with their AC1 (at goal pace or faster); invoices from other roles fill the fastest AC1s first.</small></section></div>
<section><h2>Assumptions</h2><div id="assume" class="mut"></div></section>
</div>
<script>
const D=__DATA__;
const G=['AC1','AC2','GA','GA II','Sr'],COL=['--c0','--c1','--c2','--c3','--c4'],AK=['AC1','AC2','GA','Sr'];
const S={lvl:'proper',ent:'Proper',unit:'hc',mon:1,tab:'over',sort:['d',-1],q:''};
const $=id=>document.getElementById(id),cv=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const LV=[['proper','Proper'],['super','Super POD'],['pod','POD'],['mgr','Manager (Sr. Accountant)']];
const fmt=(x,u)=>(u==='hc'?x.toLocaleString(undefined,{minimumFractionDigits:1,maximumFractionDigits:1}):Math.round(x).toLocaleString());
const sg=(x,u)=>(Math.abs(x)<(u==='hc'?0.05:0.5)?'':x>0?'+':'\u2212')+fmt(Math.abs(x),u);
const cls=x=>Math.abs(x)<0.05?'mut':(x<0?'good':'bad');
const arr=x=>Math.abs(x)<0.05?'=':(x<0?'\u25BC':'\u25B2');
const conv=(h,m,u,g)=>u==='hc'?h/(g==='GA II'?D.hpf2[m]:D.hpf[m]):h;
const ordEnt=(a,b)=>{const z=x=>['No POD','Pending','Unassigned'].includes(x)?1:0;return z(a)-z(b)||a.localeCompare(b,undefined,{numeric:true})};
const KEY={super:r=>D.hier[r[0]],pod:r=>r[0],mgr:r=>r[1]};
function ents(l){if(l==='proper')return['Proper'];return[...new Set(D.rows.map(KEY[l]))].sort(ordEnt);}
function filt(l,e){if(l==='proper')return D.rows;return D.rows.filter(r=>KEY[l](r)===e);}
function agg(rows){const o={};G.forEach(g=>o[g]={c:D.months.map(_=>0),n:D.months.map(_=>0)});
 rows.forEach(r=>{const a=o[r[3]];if(!a)return;r[4].forEach((v,i)=>a.c[i]+=v);r[5].forEach((v,i)=>a.n[i]+=v)});return o;}
function tot(o,k,u){return D.months.map((_,i)=>G.reduce((s,g)=>s+conv(o[g][k][i],i,u,g),0));}
function actualFor(l,e){if(l==='mgr')return null;const pods=l==='proper'?Object.keys(D.actual):l==='pod'?[e]:Object.keys(D.actual).filter(p=>D.hier[p]===e);
 const o={};AK.forEach(k=>o[k]=D.months.map((_,i)=>pods.reduce((s,p)=>s+(((D.actual[p]||{})[k]||[])[i]||0),0)));return o;}
function init(){
 $('sub').textContent='Generated '+D.stamp+' \u2022 Goal '+D.params.goal+' invoices/day in '+D.params.hrs+' h/shift (AHT '+D.params.aht+' min) \u2022 Months as in the waterfall';
 $('lvl').innerHTML=LV.map(([k,t])=>`<button data-k="${k}">${t}</button>`).join('');
 $('unit').innerHTML='<button data-k="hc">HC (FTE)</button><button data-k="hrs">Hours</button>';
 $('mon').innerHTML=D.months.map((m,i)=>`<option value="${i}">${m}</option>`).join('');$('mon').value=S.mon;
 $('tabs').innerHTML=[['over','Overview'],['cli','Clients & roles'],['mov','AC1 fill by POD']].map(([k,t])=>`<button data-k="${k}">${t}</button>`).join('');
 $('lvl').onclick=e=>{if(e.target.dataset.k){S.lvl=e.target.dataset.k;S.ent=ents(S.lvl)[0];draw()}};
 $('unit').onclick=e=>{if(e.target.dataset.k){S.unit=e.target.dataset.k;draw()}};
 $('tabs').onclick=e=>{if(e.target.dataset.k){S.tab=e.target.dataset.k;draw()}};
 $('ent').onchange=e=>{S.ent=e.target.value;draw()};$('mon').onchange=e=>{S.mon=+e.target.value;draw()};
 $('q').oninput=e=>{S.q=e.target.value.toLowerCase();drawCli()};
 const P=D.params;$('assume').innerHTML=`Invoice sub-processes: Billback, Credit Card Expense, Invoice, Invoice from WO, Non-Standard Invoice, Reimbursement, RUBS, Utility Bill (processing only; review unchanged).<br>
 Every employee with AHT above ${P.aht} min is brought down to ${P.aht} min; faster ones keep their own pace by client.<br>
 AC1 capacity = AC1 actual HC per POD/month x ${P.hrs} h on invoices x working days (shift total ${P.prod} h). Fastest AC1s are filled first; invoices are taken from ${P.order.join(' > ')}.<br>
 Time left in the shift goes to the AC1's current tasks; what does not fit moves to the role that does that task most across Proper (${P.dest.join(' / ')}).<br>
 HC = hours / (7.5 h x working days). General Accountant II work ${P.ga2} h/day (HC = hours / (${P.ga2} h x working days)). Roles above Sr. Accountant (Accounting Manager, Principal...) are loaded as Sr. Accountant.<br>
 ${P.keep_uplift?'AC1 hours keep the workbook uplift.':'AC1 hours are converted at 7.5 / '+P.prod+' (a productive AC1 delivers '+P.prod+' h/day).'} Both columns (today / with invoices) use the same conventions.<br>
 PODs without actual AC1 HC (No POD, Pending) are unchanged. "Manager" = Sr. Accountant who owns the client. Actual HC counts GA II inside General Accountant.`;
 S.ent='Proper';draw();}
function draw(){
 [...$('lvl').children].forEach(b=>b.classList.toggle('on',b.dataset.k===S.lvl));
 [...$('unit').children].forEach(b=>b.classList.toggle('on',b.dataset.k===S.unit));
 [...$('tabs').children].forEach(b=>b.classList.toggle('on',b.dataset.k===S.tab));
 const L=ents(S.lvl);if(!L.includes(S.ent))S.ent=L[0];
 $('ent').innerHTML=L.map(x=>`<option>${x}</option>`).join('');$('ent').value=S.ent;$('ent').disabled=S.lvl==='proper';
 ['over','cli','mov'].forEach(k=>$('p_'+k).style.display=S.tab===k?'':'none');
 if(S.tab==='over')drawOver();else if(S.tab==='cli')drawCli();else drawMov();}
function drawOver(){
 const u=S.unit,m=S.mon,rows=filt(S.lvl,S.ent),o=agg(rows),tc=tot(o,'c',u),tn=tot(o,'n',u),act=actualFor(S.lvl,S.ent);
 const ml=D.months[m];$('t1').textContent=S.ent+' ('+(u==='hc'?'HC':'hours')+')';
 const d=tn[m]-tc[m],pc=tc[m]?d/tc[m]*100:0;
 let cards=`<div class="card"><div class="k">Required ${u==='hc'?'HC':'hours'} today &middot; ${ml}</div><div class="v">${fmt(tc[m],u)}</div></div>
 <div class="card"><div class="k">With invoice distribution</div><div class="v">${fmt(tn[m],u)}</div><div class="d ${cls(d)}">${arr(d)} ${sg(d,u)} (${pc.toFixed(1)}%)</div></div>`;
 G.forEach(g=>{const a=conv(o[g].c[m],m,u,g),b=conv(o[g].n[m],m,u,g),x=b-a;cards+=`<div class="card"><div class="k">${g} &middot; ${fmt(a,u)} &rarr; ${fmt(b,u)}</div><div class="v ${cls(x)}">${arr(x)} ${sg(x,u)}</div></div>`});
 const hcSum=(k)=>D.months.map((_,i)=>G.reduce((s,g)=>s+o[g][k][i]/(g==='GA II'?D.hpf2[i]:D.hpf[i]),0));
 if(act){const A=D.months.map((_,i)=>AK.reduce((s,k)=>s+act[k][i],0)),rc=hcSum('c'),rn=hcSum('n');
  cards+=`<div class="card"><div class="k">Actual HC (report) AC1\u2013Sr</div><div class="v">${A[m].toFixed(1)}</div><div class="d">surplus/(gap): <span class="${A[m]-rc[m]<0?'bad':'good'}">${(A[m]-rc[m]).toFixed(1)}</span> &rarr; <span class="${A[m]-rn[m]<0?'bad':'good'}">${(A[m]-rn[m]).toFixed(1)}</span></div></div>`;}
 $('cards').innerHTML=cards;
 $('leg').innerHTML=G.map((g,i)=>`<span><i style="background:var(${COL[i]})"></i>${g}</span>`).join('');
 let h='<table><thead><tr><th></th>'+D.months.map(x=>`<th>${x}</th>`).join('')+'</tr></thead><tbody>';
 const rowSet=(name,c,n,tt)=>{h+=`<tr class="${tt?'tot':'hd'}"><td>${name}</td>${D.months.map(_=>'<td></td>').join('')}</tr>`;
  h+=`<tr><td class="lbl">Current</td>${c.map(v=>`<td>${fmt(v,u)}</td>`).join('')}</tr>`;
  h+=`<tr><td class="lbl">With invoices</td>${n.map(v=>`<td>${fmt(v,u)}</td>`).join('')}</tr>`;
  h+=`<tr><td class="lbl">&Delta;</td>${n.map((v,i)=>{const x=v-c[i];return`<td class="${cls(x)}">${arr(x)} ${sg(x,u)}</td>`}).join('')}</tr>`;};
 G.forEach(g=>{if(o[g].c.some(x=>x)||o[g].n.some(x=>x))rowSet(g,o[g].c.map((v,i)=>conv(v,i,u,g)),o[g].n.map((v,i)=>conv(v,i,u,g)),false)});rowSet('Total',tc,tn,true);
 if(act){const A=D.months.map((_,i)=>AK.reduce((s,k)=>s+act[k][i],0)),rc=hcSum('c'),rn=hcSum('n');
  h+=`<tr class="hd"><td>Actual HC (report, AC1\u2013Sr; GA II counted in GA)</td>${A.map(x=>`<td>${x.toFixed(1)}</td>`).join('')}</tr>
  <tr><td class="lbl">Surplus/(gap) today</td>${rc.map((v,i)=>{const x=A[i]-v;return`<td class="${x<0?'bad':'good'}">${x.toFixed(1)}</td>`}).join('')}</tr>
  <tr><td class="lbl">Surplus/(gap) with invoices</td>${rn.map((v,i)=>{const x=A[i]-v;return`<td class="${x<0?'bad':'good'}">${x.toFixed(1)}</td>`}).join('')}</tr>`;}
 $('tbl').innerHTML=h+'</tbody></table>';
 const W=Math.max(760,D.months.length*150),Hh=300,pl=48,pb=34,mx=Math.max(...tc,...tn)*1.08||1;
 const bw=(W-pl)/D.months.length;let sv=`<svg viewBox="0 0 ${W} ${Hh}" width="100%" style="max-width:${W}px" role="img" aria-label="Required by month">`;
 for(let t=0;t<=4;t++){const y=Hh-pb-(Hh-pb-10)*t/4;sv+=`<line x1="${pl}" x2="${W}" y1="${y}" y2="${y}" stroke="${cv('--line')}"/><text x="${pl-6}" y="${y+4}" text-anchor="end" font-size="11" fill="${cv('--mut')}">${fmt(mx*t/4,u)}</text>`}
 D.months.forEach((mn,i)=>{[['c',0],['n',1]].forEach(([k,j])=>{let y0=Hh-pb;const x=pl+i*bw+bw*0.12+j*bw*0.38,w=bw*0.34;
  G.forEach((g,gi)=>{const v=conv(o[g][k][i],i,u,g),hh=v/mx*(Hh-pb-10);y0-=hh;sv+=`<rect x="${x}" y="${y0}" width="${w}" height="${hh}" fill="${cv(COL[gi])}" opacity="${j?1:.55}"><title>${mn} ${k==='c'?'current':'with invoices'} ${g}: ${fmt(v,u)}</title></rect>`});
  sv+=`<text x="${x+w/2}" y="${y0-4}" text-anchor="middle" font-size="10" fill="${cv('--ink')}">${fmt(k==='c'?tc[i]:tn[i],u)}</text><text x="${x+w/2}" y="${Hh-pb+12}" text-anchor="middle" font-size="9" fill="${cv('--mut')}">${j?'new':'now'}</text>`});
  sv+=`<text x="${pl+i*bw+bw/2}" y="${Hh-6}" text-anchor="middle" font-size="11" fill="${cv('--mut')}">${mn}</text>`});
 $('chart').innerHTML=sv+'</svg>';
 if(S.lvl==='proper'){$('cmpsec').style.display='none'}else{$('cmpsec').style.display='';
  $('cmph').textContent=LV.find(x=>x[0]===S.lvl)[1]+' comparison \u2014 '+ml+' ('+(u==='hc'?'HC':'hours')+', click to open)';
  const E=ents(S.lvl).map(e=>{const a=agg(filt(S.lvl,e));return{e,c:tot(a,'c',u)[m],n:tot(a,'n',u)[m]}}).sort((a,b)=>(a.n-a.c)-(b.n-b.c));
  const M=Math.max(...E.map(x=>Math.max(x.c,x.n)))||1;
  $('cmp').innerHTML=E.map(x=>`<div class="ent" onclick="S.ent='${x.e.replace(/'/g,"\\'")}';draw()"><span>${x.e}</span><span class="track"><span class="a" style="width:${x.c/M*100}%"></span><span class="b" style="width:${x.n/M*100}%"></span></span><span class="${cls(x.n-x.c)}">${fmt(x.c,u)} &rarr; ${fmt(x.n,u)}</span></div>`).join('');}
}
function drawCli(){
 const u=S.unit,m=S.mon,rows=filt(S.lvl,S.ent);$('t2').textContent=S.ent+' \u2022 '+D.months[m]+' \u2022 '+(u==='hc'?'HC':'hours');
 const by={};rows.forEach(r=>{const k=r[0]+'|'+r[1]+'|'+r[2];const o=by[k]||(by[k]={pod:r[0],mgr:r[1],cl:r[2],c:{},n:{}});o.c[r[3]]=(o.c[r[3]]||0)+r[4][m];o.n[r[3]]=(o.n[r[3]]||0)+r[5][m]});
 let L=Object.values(by).map(o=>({...o,tc:G.reduce((s,g)=>s+conv(o.c[g]||0,m,u,g),0),tn:G.reduce((s,g)=>s+conv(o.n[g]||0,m,u,g),0)}));
 L.forEach(o=>o.d=o.tn-o.tc);if(S.q)L=L.filter(o=>o.cl.toLowerCase().includes(S.q));
 const [sk,sd]=S.sort;L.sort((a,b)=>sk==='cl'?sd*a.cl.localeCompare(b.cl)*-1:sk==='tc'?sd*(a.tc-b.tc):sk==='tn'?sd*(a.tn-b.tn):sd*(a.d-b.d)*-1);
 const sb=(o,k)=>{const t=G.reduce((s,g)=>s+(o[k][g]||0),0)||1;return`<div class="sb">${G.map((g,i)=>`<b style="width:${(o[k][g]||0)/t*100}%;background:var(${COL[i]})" title="${g}"></b>`).join('')}</div>`};
 let h=`<div class="legend">${G.map((g,i)=>`<span><i style="background:var(${COL[i]})"></i>${g}</span>`).join('')}</div><table><thead><tr><th class="s" data-s="cl">Client</th><th>POD</th><th>Manager</th><th class="s" data-s="tc">Today</th><th class="s" data-s="tn">With invoices</th><th class="s" data-s="d">&Delta;</th>${G.map(g=>`<th>${g}</th>`).join('')}<th style="min-width:130px">Role mix (now / new)</th></tr></thead><tbody>`;
 L.forEach(o=>{h+=`<tr><td>${o.cl}</td><td>${o.pod}</td><td>${o.mgr}</td><td>${fmt(o.tc,u)}</td><td>${fmt(o.tn,u)}</td><td class="${cls(o.d)}">${arr(o.d)} ${sg(o.d,u)}</td>`+
  G.map(g=>{const a=conv(o.c[g]||0,m,u,g),b=conv(o.n[g]||0,m,u,g);return`<td class="${cls(b-a)}" title="${g}">${(o.c[g]||o.n[g])?fmt(a,u)+' \u2192 '+fmt(b,u):'\u2013'}</td>`}).join('')+`<td>${sb(o,'c')}<div style="height:2px"></div>${sb(o,'n')}</td></tr>`});
 const T=L.reduce((s,o)=>[s[0]+o.tc,s[1]+o.tn],[0,0]);
 h+=`<tr class="tot"><td>Total (${L.length} clients)</td><td></td><td></td><td>${fmt(T[0],u)}</td><td>${fmt(T[1],u)}</td><td class="${cls(T[1]-T[0])}">${sg(T[1]-T[0],u)}</td><td colspan="${G.length+1}"></td></tr></tbody></table>`;
 $('cli').innerHTML=h;$('cli').querySelectorAll('th.s').forEach(t=>t.onclick=()=>{const k=t.dataset.s;S.sort=[k,S.sort[0]===k?-S.sort[1]:-1];drawCli()});}
function drawMov(){
 const m=S.mon,ml=D.months[m];$('t3').textContent=ml;
 const R=D.moves.filter(r=>r.Month.includes(ml));
 const cols=[['POD','POD'],['AC1 HC (actual)','AC1 HC'],['AC1 invoice capacity (prod hrs)','Invoice capacity (h)'],['AC1 own invoices (prod hrs @goal)','Own invoices (h)'],
 ['Invoices moved to AC1 (count)','Invoices moved (#)'],['Invoices moved to AC1 (prod hrs)','Moved (h)'],['Avg pace of receiving AC1 (min)','Avg pace (min)'],['AC1 invoice time used %','Invoice time used %'],
 ['AC1 other tasks (prod hrs, today)','Other tasks today (h)'],['AC1 other tasks displaced (prod hrs)','Displaced (h)'],['Displaced % of AC1 other tasks','Displaced %']];
 $('mov').innerHTML='<table><thead><tr>'+cols.map(c=>`<th>${c[1]}</th>`).join('')+'</tr></thead><tbody>'+R.map(r=>'<tr>'+cols.map(c=>`<td>${typeof r[c[0]]==='number'?r[c[0]].toLocaleString(undefined,{maximumFractionDigits:1}):r[c[0]]}</td>`).join('')+'</tr>').join('')+'</tbody></table>';}
init();
</script></body></html>
"""


# ----------------------------------------------------------------------------- main
def run(cascade, out_dir, P=None, log=print):
    P = P or Params()
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now()
    stem = f"Capacity_Projection_Cascade_ROI_{now:%Y%m%d_%H%M%S}_Invoices"
    out_x = os.path.join(out_dir, stem + ".xlsx")
    out_h = os.path.join(out_dir, stem + "_Comparison.html")
    wb, crd, base, months = load(cascade, log)
    roles = sorted(set(crd["Required Role"]) - {TOTAL_ROW})
    hpf = []
    for mn, mlab, _ in months:
        f, t = pd.to_numeric(crd[f"{mlab} - Final Hours"], errors="coerce"), pd.to_numeric(crd[f"{mlab} - Final FTEs"], errors="coerce")
        ok = (t > 0) & (f > 0)
        hpf.append(float((f[ok] / t[ok]).median()))
    wd = working_days(wb, months)
    nac1 = ac1_actual_by_pod(wb, months)
    log(f"Months: {[m[2] for m in months]} | goal {P.goal_per_day:g}/day in {P.invoice_hrs:g} h -> AHT {P.goal_aht:.2f} min")
    sh = baseline_shares(base, roles, P, log)
    log("Reassigning invoices to the fastest Accountant I first...")
    crd_new, moves = transform(crd, months, sh, nac1, wd, P, log)
    crd_new = merge_mgmt(rebuild_crd(crd_new, crd, months, hpf, P.ga2_hours / 7.5), months)
    hier = pod_hierarchy(wb, crd, months)
    actual = actual_hc_by_pod(wb, months)
    frames = dict(crd=crd_new, summary=summary_by_pod(crd_new, months), podsr=pod_x_sr(crd_new, months),
                  cfte=client_fte(crd_new, months))
    update_tables(wb, frames, months, log)
    log("Updating waterfalls (Overview, WF sheets, Sr waterfalls)...")
    snaps, costs = process_waterfalls(wb, crd, crd_new, months, hpf, log)
    add_params_sheet(wb, P, moves, costs)
    log("Building HTML comparison...")
    build_html(out_h, crd, crd_new, months, hpf, hier, actual, moves, P, now.strftime("%Y-%m-%d %H:%M"))
    log("Saving modified cascade (~1 min)...")
    wb.save(out_x)
    log(f"DONE\n  {out_x}\n  {out_h}")
    return out_x, out_h


def gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext
    root = tk.Tk()
    root.title("Cascade ROI - AC1 invoice goals")
    root.geometry("780x520")
    f_var, o_var = tk.StringVar(), tk.StringVar()
    g_var, h_var, p_var = tk.StringVar(value="60"), tk.StringVar(value="5"), tk.StringVar(value="6.8")
    frm = tk.Frame(root, padx=12, pady=12)
    frm.pack(fill="both", expand=True)
    tk.Label(frm, text="Cascade ROI file (.xlsx)").grid(row=0, column=0, sticky="w")
    tk.Entry(frm, textvariable=f_var, width=74).grid(row=1, column=0, sticky="we")
    tk.Button(frm, text="Browse...", command=lambda: f_var.set(
        filedialog.askopenfilename(filetypes=[("Excel", "*.xlsx")]) or f_var.get())).grid(row=1, column=1, padx=6)
    tk.Label(frm, text="Output folder").grid(row=2, column=0, sticky="w", pady=(10, 0))
    tk.Entry(frm, textvariable=o_var, width=74).grid(row=3, column=0, sticky="we")
    tk.Button(frm, text="Browse...", command=lambda: o_var.set(filedialog.askdirectory() or o_var.get())).grid(row=3, column=1, padx=6)
    inp = tk.Frame(frm)
    inp.grid(row=4, column=0, sticky="w", pady=12)
    for i, (lbl, var) in enumerate([("Invoices per day (goal)", g_var), ("Invoice hours per shift", h_var), ("Productive hours per shift", p_var)]):
        tk.Label(inp, text=lbl).grid(row=0, column=i, padx=(0 if i == 0 else 16, 4))
        tk.Entry(inp, textvariable=var, width=7).grid(row=1, column=i, padx=(0 if i == 0 else 16, 4))
    box = scrolledtext.ScrolledText(frm, height=14, state="disabled")
    box.grid(row=6, column=0, columnspan=2, sticky="nsew", pady=10)
    frm.rowconfigure(6, weight=1)
    frm.columnconfigure(0, weight=1)

    def log(msg):
        def _w():
            box.configure(state="normal")
            box.insert("end", str(msg) + "\n")
            box.see("end")
            box.configure(state="disabled")
        root.after(0, _w)

    btn = tk.Button(frm, text="Generate Excel + HTML", width=22)
    btn.grid(row=5, column=0, pady=4, sticky="w")

    def work(P):
        try:
            run(f_var.get(), o_var.get(), P, log)
            root.after(0, lambda: messagebox.showinfo("Done", "Excel and HTML generated in the output folder."))
        except Exception:
            log(traceback.format_exc())
            root.after(0, lambda: messagebox.showerror("Error", "See the log for details."))
        finally:
            root.after(0, lambda: btn.configure(state="normal"))

    def start():
        if not os.path.isfile(f_var.get()) or not o_var.get():
            messagebox.showwarning("Missing input", "Pick the cascade file and the output folder.")
            return
        try:
            P = Params(float(g_var.get()), float(h_var.get()), float(p_var.get()))
            assert P.goal_per_day > 0 and 0 < P.invoice_hrs <= P.ac1_prod_hrs
        except Exception:
            messagebox.showwarning("Invalid input", "Goal > 0 and invoice hours must be between 0 and productive hours.")
            return
        btn.configure(state="disabled")
        threading.Thread(target=work, args=(P,), daemon=True).start()

    btn.configure(command=start)
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade")
    ap.add_argument("--out")
    ap.add_argument("--goal", type=float, default=60.0)
    ap.add_argument("--inv-hrs", type=float, default=5.0)
    ap.add_argument("--prod-hrs", type=float, default=6.8)
    ap.add_argument("--keep-file-uplift", action="store_true")
    ap.add_argument("--ga2-hours", type=float, default=6.0)
    a = ap.parse_args()
    if a.cascade and a.out:
        run(a.cascade, a.out, Params(a.goal, a.inv_hrs, a.prod_hrs, keep_uplift=a.keep_file_uplift, ga2_hours=a.ga2_hours))
    else:
        gui()
