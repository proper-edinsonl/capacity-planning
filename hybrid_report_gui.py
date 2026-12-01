"""Hybrid Transition Report — desktop generator (Tkinter)

Pick the three input files, set the model parameters and generate the
self-contained HTML report for managers (the full Excel is embedded in it).

  GUI :  python hybrid_report_gui.py
  CLI :  python hybrid_report_gui.py --cli --export <xlsx> --vol <xlsx> --hc <xlsx>
                                     [--month 2] [--touch "Medium Touch"] [--mode "Mixed AP"]
                                     [--out <folder>] [--xlsx]

Packaging (optional):
  pyinstaller --onefile --noconsole hybrid_report_gui.py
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

# streamlit is imported by the model module; keep its logs quiet outside the app
logging.getLogger("streamlit").setLevel(logging.ERROR)
os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")

SETTINGS_FILE = Path(__file__).with_name(".hybrid_report_gui.json")
TOUCHES = ["Medium Touch", "Low Touch"]
MODES = ["Mixed AP", "Full AP"]

DEFAULTS = {
    "export": "", "vol": "", "hc": "", "out": "",
    "working_days": 21, "shrinkage": 13.0,
    "full_ap_hours": 6.0, "mixed_ap_hours": 4.0, "mixed_other_hours": 2.0,
    "max_pms_per_ac1": 4,
    "sr_span_min": 7, "sr_span_max": 9, "sr_span_stretch": 15,
    "touch": "Medium Touch", "mode": "Mixed AP", "month_idx": 1, "save_xlsx": False,
    "hand_down": True,
}


# --------------------------------------------------------------------------- #
# Model pipeline                                                              #
# --------------------------------------------------------------------------- #
def read_month_labels(export_path: str):
    """[(idx, label)] of the projected months, read from the capacity export."""
    import pandas as pd
    from hybrid_transition import parse_months
    crd = pd.read_excel(export_path, sheet_name="Client_Role_Detail", nrows=1)
    return parse_months(crd)


def generate_report(cfg: dict, log=print) -> dict:
    """Run the whole pipeline and write the HTML (and optionally the Excel).

    Returns {"html": path, "xlsx": path|None}.
    """
    import numpy as np
    import pandas as pd
    import hybrid_transition as ht
    from hybrid_report_html import build_manager_report

    export, vol, hc = cfg["export"], cfg["vol"], cfg["hc"]
    for label, path in (("Capacity export", export), ("Volume/AHT", vol), ("Actual HC", hc)):
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"{label} file not found: {path or '(empty)'}")

    p = ht.Params(
        working_days=int(cfg["working_days"]),
        shrinkage=float(cfg["shrinkage"]) / 100.0,
        full_ap_hours=float(cfg["full_ap_hours"]),
        mixed_ap_hours=float(cfg["mixed_ap_hours"]),
        mixed_other_hours=float(cfg["mixed_other_hours"]),
        max_pms_per_ac1=int(cfg["max_pms_per_ac1"]),
        sr_span_min=int(cfg["sr_span_min"]),
        sr_span_max=max(int(cfg["sr_span_max"]), int(cfg["sr_span_min"])),
        sr_span_stretch=max(int(cfg["sr_span_stretch"]), int(cfg["sr_span_max"])),
    )
    touch, mode = cfg["touch"], cfg["mode"]
    m_idx = int(cfg["month_idx"])

    log("Loading workbooks and deriving the model core...")
    core = ht.build_core(export, vol, hc)
    months = dict(core["months"])
    if m_idx not in months:
        m_idx = core["months"][0][0]
    log(f"  {len(core['client_master'])} clients · {len(core['employees'])} people · "
        f"{len(core['sr_roster'])} Srs · focus month {months[m_idx]}")

    hand_down = bool(cfg.get("hand_down", True))
    log("Scenario math (clients and roles)...")
    cs = ht.client_scenarios(core, p)
    roles_df = ht.role_scenarios(core, cs, p, hand_down=hand_down)
    summary = ht.scenario_summary(cs)

    log(f"Task detail + redistribution ({touch} / {mode}, hand-down "
        f"{'ON' if hand_down else 'OFF'}) — this is the slow step...")
    task_cur, task_hyb, moves, nj_roster, cur_moves, cur_njs, freed = ht.employee_task_detail(
        core, cs, p, touch, mode, m_idx, hand_down=hand_down)
    log(f"  {len(task_hyb):,} task rows · {len(moves):,} tasks rebalanced · "
        f"{int(nj_roster['nj_count'].sum()) if len(nj_roster) else 0} New Joiners · "
        f"{len(freed)} people freed by consolidation")

    log("Employee transition and Sr. Accountant organization...")
    emp_out, assign, _, _, _ = ht.employee_transition(core, cs, p, touch, mode, m_idx,
                                                       hand_down=hand_down)
    sr_det = ht.sr_detail(core, p, m_idx, keep_all=not hand_down)
    sr_sug, sr_after, sr_extra, sr_cli = ht.sr_reorg(core, p, m_idx, keep_all=not hand_down)
    log(f"  {len(sr_det)} Srs · {len(sr_extra)} extra Srs suggested · "
        f"{len(sr_cli)} client transfers")

    # HC by pod x role and required HC by client (same as the app)
    wd_scale = p.working_days / core["wd_export"]
    hrs_cols = [c for c in task_hyb.columns if str(c).startswith("Hrs ")]
    role_cap = {r: float(v) * wd_scale for r, v in core["role_cap_m1"].items()}
    role_cap["Sr. Accountant"] = ht.FTE_HOURS_PER_DAY * p.working_days
    med_cap = float(np.median(list(role_cap.values()))) if role_cap else 130.0
    opb = ht.ops_by_pod(core, p)
    pod_role = task_hyb.groupby(["pod", "role"])[hrs_cols].sum().reset_index()
    for c in hrs_cols:
        pod_role[c] = pod_role[c] / pod_role["role"].map(lambda r: role_cap.get(r, med_cap))
    srm = pod_role["role"] == "Sr. Accountant"
    for c in hrs_cols:
        pod_role.loc[srm, c] += (pod_role.loc[srm, "pod"].map(opb).fillna(0.0)
                                 / (ht.FTE_HOURS_PER_DAY * p.working_days))
    cli_role = task_hyb.groupby(["client", "role"])[hrs_cols].sum().reset_index()
    for c in hrs_cols:
        cli_role[c] = cli_role[c] / cli_role["role"].map(lambda r: role_cap.get(r, med_cap))
    client_req = cli_role.groupby("client")[hrs_cols].sum()
    client_req.columns = [c.replace("Hrs ", "Req HC ") for c in client_req.columns]
    client_req = client_req.sort_values(client_req.columns[0], ascending=False)

    log("Building the Excel workbook (embedded in the report)...")
    xls = ht.build_excel(
        summary, roles_df, cs, emp_out, assign, None, task_cur, task_hyb, p,
        client_roles=ht.client_role_ftes(core, cs, p),
        moves=moves, nj_roster=nj_roster,
        pod_role_hc=pod_role, client_req_hc=client_req,
        cur_moves=cur_moves, cur_njs=cur_njs,
        pending=sr_sug, sr_avail=sr_det, sr_after=sr_after, sr_client_moves=sr_cli,
        freed_people=freed, unclassified=core.get("unclassified_tasks"))

    log("Rendering the HTML report...")
    html = build_manager_report(core, p, touch, mode, m_idx, summary, roles_df, cs,
                                task_cur, task_hyb, moves, nj_roster, cur_moves, cur_njs,
                                pod_role, xls, freed=freed, hand_down=hand_down)

    out_dir = Path(cfg["out"]) if cfg.get("out") else Path(export).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    hd_tag = "HandDownON" if hand_down else "HandDownOFF"
    tag = f"{touch.split()[0]}_{mode.split()[0]}_{hd_tag}"
    html_path = out_dir / f"Hybrid_Transition_Report_{tag}_{stamp}.html"
    html_path.write_text(html, encoding="utf-8")
    log(f"✔ HTML report: {html_path}  ({html_path.stat().st_size / 1e6:.1f} MB)")

    xlsx_path = None
    if cfg.get("save_xlsx"):
        xlsx_path = out_dir / f"Hybrid_Transition_{tag}_{stamp}.xlsx"
        xlsx_path.write_bytes(xls)
        log(f"✔ Excel workbook: {xlsx_path}")

    return {"html": str(html_path), "xlsx": str(xlsx_path) if xlsx_path else None}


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
    root.title("Hybrid Transition — Report Generator")
    root.geometry("880x760")
    try:
        ttk.Style().theme_use("vista")
    except Exception:
        pass

    V = {}
    for k, v in cfg.items():
        if isinstance(v, bool):
            V[k] = tk.BooleanVar(value=v)
        elif isinstance(v, int):
            V[k] = tk.IntVar(value=v)
        elif isinstance(v, float):
            V[k] = tk.DoubleVar(value=v)
        else:
            V[k] = tk.StringVar(value=v)
    month_labels = {}          # label -> idx
    month_var = tk.StringVar(value="")

    main = ttk.Frame(root, padding=12)
    main.pack(fill="both", expand=True)
    ttk.Label(main, text="Hybrid Transition Report", font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(main, text="Pick the three inputs, set the parameters and generate the manager "
                         "report (the full Excel is embedded in the HTML).",
              foreground="#555").pack(anchor="w", pady=(0, 8))

    # ---- files ---- #
    ff = ttk.LabelFrame(main, text="Input files", padding=10)
    ff.pack(fill="x")
    ff.columnconfigure(1, weight=1)

    def pick(var, title):
        def _do():
            init = str(Path(var.get()).parent) if var.get() else cfg.get("out") or ""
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
        ttk.Button(ff, text="Browse…", command=pick(V[key], label)).grid(row=i, column=2)

    # ---- parameters ---- #
    pf = ttk.LabelFrame(main, text="Model parameters", padding=10)
    pf.pack(fill="x", pady=(10, 0))
    specs = [("Working days / month", "working_days", 15, 26, 1),
             ("Shrinkage %", "shrinkage", 0, 40, 0.5),
             ("Full AP — invoice hrs/day", "full_ap_hours", 1, 8, 0.5),
             ("Mixed AP — invoice hrs/day", "mixed_ap_hours", 1, 8, 0.5),
             ("Mixed AP — other-task hrs/day", "mixed_other_hours", 0, 6, 0.5),
             ("Max PMS per AC1", "max_pms_per_ac1", 1, 6, 1)]
    for i, (label, key, lo, hi, step) in enumerate(specs):
        r, c = divmod(i, 3)
        cell = ttk.Frame(pf)
        cell.grid(row=r, column=c, sticky="w", padx=(0, 18), pady=4)
        ttk.Label(cell, text=label).pack(anchor="w")
        ttk.Spinbox(cell, from_=lo, to=hi, increment=step, textvariable=V[key],
                    width=10).pack(anchor="w")

    # ---- span of control ---- #
    sf = ttk.LabelFrame(main, text="Sr span of control (direct reports)", padding=10)
    sf.pack(fill="x", pady=(10, 0))
    span_specs = [("Target band — min", "sr_span_min", 1, 20),
                  ("Target band — max", "sr_span_max", 1, 25),
                  ("Stretch limit (if hours allow)", "sr_span_stretch", 1, 40)]
    for i, (label, key, lo, hi) in enumerate(span_specs):
        cell = ttk.Frame(sf)
        cell.grid(row=0, column=i, sticky="w", padx=(0, 18))
        ttk.Label(cell, text=label).pack(anchor="w")
        ttk.Spinbox(cell, from_=lo, to=hi, increment=1, textvariable=V[key],
                    width=10).pack(anchor="w")
    ttk.Label(sf, text="Band = ✅. Above the band up to the stretch limit = 🟡 allowed only while "
                       "the Sr's free hours cover the extra ops rhythm; beyond it a new Sr is proposed.",
              foreground="#555", wraplength=820).grid(row=1, column=0, columnspan=3,
                                                      sticky="w", pady=(6, 0))

    # ---- scenario + output ---- #
    of = ttk.LabelFrame(main, text="Scenario & output", padding=10)
    of.pack(fill="x", pady=(10, 0))
    of.columnconfigure(5, weight=1)
    ttk.Label(of, text="Touch").grid(row=0, column=0, sticky="w")
    ttk.Combobox(of, values=TOUCHES, textvariable=V["touch"], state="readonly",
                 width=15).grid(row=0, column=1, padx=(4, 16))
    ttk.Label(of, text="AP mode").grid(row=0, column=2, sticky="w")
    ttk.Combobox(of, values=MODES, textvariable=V["mode"], state="readonly",
                 width=12).grid(row=0, column=3, padx=(4, 16))
    ttk.Label(of, text="Assignment month").grid(row=0, column=4, sticky="w")
    month_cb = ttk.Combobox(of, textvariable=month_var, state="readonly", width=22)
    month_cb.grid(row=0, column=5, sticky="w", padx=4)
    ttk.Label(of, text="Output folder").grid(row=1, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(of, textvariable=V["out"]).grid(row=1, column=1, columnspan=4, sticky="ew",
                                              padx=4, pady=(8, 0))

    def pick_out():
        path = filedialog.askdirectory(title="Output folder",
                                       initialdir=V["out"].get() or None)
        if path:
            V["out"].set(path)
    ttk.Button(of, text="Browse…", command=pick_out).grid(row=1, column=5, sticky="w", pady=(8, 0))
    ttk.Checkbutton(of, text="Also save the Excel workbook separately",
                    variable=V["save_xlsx"]).grid(row=2, column=0, columnspan=4,
                                                  sticky="w", pady=(8, 0))

    # ---- actions + log ---- #
    af = ttk.Frame(main)
    af.pack(fill="x", pady=(12, 6))
    gen_btn = ttk.Button(af, text="▶  Generate report")
    gen_btn.pack(side="left")
    open_btn = ttk.Button(af, text="Open report", state="disabled")
    open_btn.pack(side="left", padx=6)
    folder_btn = ttk.Button(af, text="Open folder", state="disabled")
    folder_btn.pack(side="left")
    status = ttk.Label(af, text="Ready", foreground="#0a7")
    status.pack(side="right")

    log_box = tk.Text(main, height=15, wrap="word", bg="#11141a", fg="#dfe3ea",
                      insertbackground="#dfe3ea", relief="flat")
    log_box.pack(fill="both", expand=True)
    log_box.configure(state="disabled")

    def log(msg):
        log_box.configure(state="normal")
        log_box.insert("end", str(msg) + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")
        root.update_idletasks()

    def load_months():
        path = V["export"].get()
        if not path or not Path(path).is_file():
            return
        status.configure(text="Reading months…", foreground="#c80")
        root.update_idletasks()

        def work():
            try:
                months = read_month_labels(path)
                month_labels.clear()
                month_labels.update({lbl: i for i, lbl in months})
                labels = list(month_labels)
                root.after(0, lambda: (month_cb.configure(values=labels),
                                       month_var.set(labels[0] if labels else ""),
                                       status.configure(text=f"{len(labels)} months found",
                                                        foreground="#0a7")))
            except Exception as e:
                root.after(0, lambda: (status.configure(text="Could not read months",
                                                       foreground="#c33"),
                                       log(f"⚠ {e}")))
        threading.Thread(target=work, daemon=True).start()

    def collect():
        c = {k: (v.get() if not isinstance(v, tk.BooleanVar) else bool(v.get()))
             for k, v in V.items()}
        c["month_idx"] = month_labels.get(month_var.get(), 1)
        return c

    def save_settings(c):
        try:
            SETTINGS_FILE.write_text(json.dumps(c, indent=2), encoding="utf-8")
        except Exception:
            pass

    result = {}

    def on_generate():
        c = collect()
        missing = [k for k in ("export", "vol", "hc") if not c.get(k)]
        if missing:
            messagebox.showwarning("Missing files",
                                   "Please select the three input files first.")
            return
        save_settings(c)
        gen_btn.configure(state="disabled")
        open_btn.configure(state="disabled")
        folder_btn.configure(state="disabled")
        status.configure(text="Working… (1–3 min)", foreground="#c80")
        log_box.configure(state="normal"); log_box.delete("1.0", "end"); log_box.configure(state="disabled")
        log(f"Scenario {c['touch']} / {c['mode']} · month {month_var.get() or 'M1'} · "
            f"{c['working_days']} working days · span {c['sr_span_min']}–{c['sr_span_max']} "
            f"(stretch {c['sr_span_stretch']})")

        def work():
            try:
                out = generate_report(c, log=lambda m: root.after(0, log, m))
                result.update(out)
                root.after(0, lambda: (status.configure(text="Done", foreground="#0a7"),
                                       open_btn.configure(state="normal"),
                                       folder_btn.configure(state="normal")))
            except Exception as e:
                root.after(0, lambda: (status.configure(text="Failed", foreground="#c33"),
                                       log("✖ " + str(e)),
                                       log(traceback.format_exc())))
            finally:
                root.after(0, lambda: gen_btn.configure(state="normal"))
        threading.Thread(target=work, daemon=True).start()

    gen_btn.configure(command=on_generate)
    open_btn.configure(command=lambda: open_path(result.get("html", "")))
    folder_btn.configure(command=lambda: open_path(str(Path(result.get("html", ".")).parent)))

    if V["export"].get():
        load_months()
    log("Select the three input files (the last ones are remembered) and press Generate.")
    root.mainloop()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Generate the Hybrid Transition HTML report")
    ap.add_argument("--cli", action="store_true", help="run without the GUI")
    ap.add_argument("--export"); ap.add_argument("--vol"); ap.add_argument("--hc")
    ap.add_argument("--out"); ap.add_argument("--month", type=int)
    ap.add_argument("--touch", choices=TOUCHES); ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--working-days", type=int); ap.add_argument("--shrinkage", type=float)
    ap.add_argument("--span-min", type=int); ap.add_argument("--span-max", type=int)
    ap.add_argument("--span-stretch", type=int)
    ap.add_argument("--xlsx", action="store_true", help="also save the Excel workbook")
    ap.add_argument("--hand-down", choices=["on", "off"],
                    help="on (default) = Sr+ shed everything but Other/Sr-ideal work down "
                         "to its ideal role; off = Sr and above keep today's tasks as-is")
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
                     (a.month, "month_idx"), (a.touch, "touch"), (a.mode, "mode"),
                     (a.working_days, "working_days"), (a.shrinkage, "shrinkage"),
                     (a.span_min, "sr_span_min"), (a.span_max, "sr_span_max"),
                     (a.span_stretch, "sr_span_stretch")]:
        if src is not None:
            cfg[key] = src
    cfg["save_xlsx"] = bool(a.xlsx or cfg.get("save_xlsx"))
    if a.hand_down is not None:
        cfg["hand_down"] = (a.hand_down == "on")
    generate_report(cfg, log=print)


if __name__ == "__main__":
    main()
