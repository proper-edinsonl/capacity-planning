# Capacity Planning v3 — Architecture & how it works

`app.py` (~16k lines, Streamlit + pandas + numpy + openpyxl). Line numbers below are
approximate (`~`): they drift with every edit — search the function name instead.

> Bug history and prevention rules: `ERROR_LOG.md`. Downstream tools that consume the export: `INDEX.md`.

---

## 1. Inputs → where each one enters

| Input | Parsed by | Ends up in |
|---|---|---|
| **Volume/AHT workbook** (`vol_merged`, `srs`, `dc`, `Ideal`…) | `_load_volume_aht` (~1490), `_run_pipeline` (~1895) | `df_clean`, `calc_data` |
| **HC Weekly Report** | `_process_hc_report` (~2651, `@st.cache_data`) | `hc_data`: `by_role`, `by_pod_role`, `by_sr`, `by_ga_email`, `by_lead_email`, `employees`, `sam_pod_groups`, `mgr_by_pod`… |
| **HubSpot export** | `_parse_hubspot_file` (~2219), `_apply_hubspot` | `hs_client_overrides`, MRR / Go Live / FSD |
| **Initial Expected** (new-client estimate, one row per client × process × task) | `_parse_initial_expected` (~268) | `_ie_df`; chosen per client in "Which hours to use?" |
| **Add/Remove hours, Door count, Automations, MRR growth** | Step 2 editors | `historical_df`, `reductions_df`, `doorcount_df`, `automations_df`, `s2_mrr_growth_df` |

Everything is keyed by **HubSpot Record ID first, client name as fallback**
(`_build_client_master_map` ~1957 → `_rid_map`, `_pod_map`, `_sr_map`).

## 2. Pipeline

1. **Step 1 – Baseline.** hours = tickets × AHT × active% × learning curve × day scale / 60;
   required = hours × (2 − utilization + absenteeism + attrition). Outputs `df_resumen_base` (ideal roles) and a real-roles variant.
2. **Step 2 – Adjustments.** HubSpot sync, AI prediction (new clients), automations, add/reduce hours, MRR growth.
   AI prediction and Initial Expected both feed the **"Which hours to use? — Historical vs Initial Expected vs Projection"**
   table (`_render_ie_comparison` ~507). **Every client in the Initial Expected file is listed there**, even if the forecast has
   no row for it; ticking *Use Initial Expected* makes `_apply_initial_expected_to_df` (~440) replace that client's rows when the cascade runs.
3. **Step 3 – Cascade** → `st.session_state.final_dashboards`: `'cliente'` (client × role × month), `'general'`, `'pod'`,
   `'baseline'`, plus the `pod_churn`, `pod_new_hrs`, `pod_new_mrr`, `pod_churn_mrr` stores.
4. **Dashboards** (tabs created ~9395): `t_overview` ("📋 Capacity Overview" → expander **"Capacity Overview — Waterfall"**),
   `t_gral`, `t_pod`, `t_pod_sr`, `t_cli`, `t_cli_mrr`, `t_baseline`, `t_employee`, `t_sr_ratios`.
5. **Step 4 – Scenario planner** (`_s4v2_scenario_adjuster`): add/remove HC, MRR, automations.
6. **Export all** (~11811): one workbook, see §6.

## 3. Roles (single source of truth)

| Rule | Where |
|---|---|
| Ladder: AC1 → AC2 → General Accountant → **General Accountant II** → Sr. Accountant | `ROLE_HIERARCHY` (~51), `GA2_ROLE` |
| GA II works **6 h/day** (75% of 8): FTE = hours / (6 × working days); others use 7.5 | `GA2_DAILY_HOURS`; `_hrs_fte_role` in Step 3 |
| Any role **above Sr.** (Accounting Manager, Principal, …) loads as **Sr. Accountant** | `_classify_role`, `_ABOVE_SR_RE` (~72–110) |
| Any other unlisted role → its **ideal role** for that task; no ideal role → **Sr. Accountant** | `_reassign_manager_role`, `_finalize_required_role` (~163–185); applied in Step 1 and Step 3 (real mode) |
| In the HC report, GA II counts **inside General Accountant** (actual); required lists it separately → deltas compare actual GA vs required GA + GA II | `d_gen`, `d_p_gen`, `d_sr_gen`, `_dx_gen` |
| Monthly cost per role: AC1 1,140 · AC2 1,369 · GA 1,900 · **GA II 2,350** · Sr 2,536 | `cost_*`, widget key `gp_cost_ga2` (saved/loaded with params configs) |
| **Tasks HC** = AC1 + AC2 + GA + GA II (executors; excludes Sr. and managers) | rows "Tasks HC Required / Hired / Δ Tasks HC (Over/Under)" |

Invariant: **Required HC total = sum of the role rows** (GA II included) in every waterfall.

## 4. Waterfall view (tab "Capacity Overview")

Top to bottom:

1. **Executive Summary** (`_build_exec_summary` ~3404 / `_render_exec_summary`) — English, copy-paste:
   current → last month, new clients + MRR, clients leaving + MRR, required heads first → last month,
   hired and approved for the last month (from the HC report `Country` column: Backfill / Incremental placeholders).
2. **Overall** waterfall (`_ov_table_fragment`) — Required Hours, Required HC by role, Actual HC, HC Δ, Tasks HC, MRR, Cost & Margin, forecast rows.
3. **By Sr. Accounting Manager** — one row per SAM, covering **every POD in their full downline** (`hc['sam_pod_groups']`, built from the Manager-email chain):
   - *FTE Summary*: Actual HC + required FTE M1…M7
   - *Over/Under with SA* = actual (AC1+AC2+GA/GA II+Sr) − required (same roles)
   - *Over/Under without SA (Task HC)* = actual (AC1+AC2+GA) − required (AC1+AC2+GA+GA II)
   - Row **No Sr. Accounting Manager** = PODs not under any SAM (`No POD`, `Pending`, unassigned PODs) → what still needs an owner.
   - Last row **TOTAL** = sum of all rows above.
4. **By POD** — FTE Summary by POD, the same two Over/Under tables (one POD per row), then one tab per POD
   plus a "Super Pod" tab per SAM with 2+ PODs (full waterfall).
5. **By Sr. Accountant** waterfalls.

Over/Under tables use **month-by-month dynamic HC** (`_compute_dynamic_hc` ~3459: 14-day ramp-up grace, last-working-day ramp-down)
over the employees of the POD/SAM, **without managers** — the same numbers as each POD's own waterfall rows. The "Actual HC" column
of the FTE Summary is the static HC-report total (includes managers), so it will not equal required + Over/Under.

### Direct reports under a Sr. (Sr waterfall)
`_process_hc_report` builds `by_sr_email` (title *Sr. Accountant*), `by_ga_email` and **`by_lead_email`** (any General Accountant / GA II
with direct reports, e.g. a GA II lead). The Sr waterfall, export and Step 4 look in `by_sr_email` first, then `by_lead_email`.
`hc_data` is cached — **re-upload the HC report** after changing this parser.

## 5. Session state you will meet

`df_clean`, `df_clients_unique`, `calc_data`, `final_dashboards`, `hc_data`, `client_master_map`, `_rid_map`, `automations_df`,
`historical_df`, `reductions_df`, `doorcount_df`, `s2_mrr_growth_df`, `hs_client_overrides`, `_ie_df`, `_ie_choice`, `_ie_hist_raw`,
`_wf_overall_export`, `_pod_summary_export` and `_sam_summary_export` (By POD / By SAM tables, saved when drawn so the export can reuse them).

Fragments (`@st.fragment`) do not rerun the page — end handlers with `st.rerun()` when page-level code must refresh.

## 6. Export all (one workbook)

Built in one `with pd.ExcelWriter(...)` block (~11811). Main sheets: `Capacity_Overview_Waterfall`, `MRR_Forecast`, `MRR_Growth_Settings`,
`WF_POD_*`, `Sr_Accountant_Waterfalls`, `General_Summary`, `Summary_by_POD`,
**`SAM_FTE_Summary`, `SAM_OverUnder_with_SA`, `SAM_OverUnder_TaskHC`, `POD_FTE_Summary`, `POD_OverUnder_with_SA`, `POD_OverUnder_TaskHC`**,
`POD_x_SrAccountant`, `Client_Role_Detail`, `Baseline_Audit`, `Employee_Level`, `Client_Management_Hrs`, `Client_FTEs_by_Month`,
`Client_MRR`, `Client_Mapping`, `Weekly Report`, …

The `SAM_*` / `POD_*` summary sheets come from `_sam_summary_export` / `_pod_summary_export`, so they exist only after the By SAM / By POD
section was drawn (cascade applied, Overall or POD view, no client filter). Rule: every new view must also be added to this export.

## 7. Downstream (reads the export, never writes it back)

| Tool | Reads | Produces |
|---|---|---|
| `hybrid_transition.py` | export + Volume/AHT + Actual HC | Hybrid hire/release proposal, HTML report |
| `hours_distribution.py` | export + Actual HC | Hours-only redistribution |
| `cascade_ac1_goals.py` | export only | New cascade with AC1 invoice goals + comparison HTML — see `CASCADE_AC1_GOALS.md` |

Shared FTE convention: **capacity hours ÷ 7.5 × working days** (uplift included), except GA II (6 h/day) in this app and in
`cascade_ac1_goals.py`; task escalation stops at GA II (Srs supervise).

## 8. Conventions

- UI strings in **English** only.
- `app.py` is CRLF. Edit with tools that preserve it, or normalise to `\n` and write back with `\r\n`.
- Take a backup in `backups/` before structural edits (`app_backup_<date>_pre-<change>.py`).
- Verify `git remote -v` before pushing (two repos exist).
