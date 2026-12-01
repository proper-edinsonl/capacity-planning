# Hybrid Transition Model — hours vs. invoice goals

Standalone tool that **consumes** the Capacity Planning export and answers: what
happens if invoice processing moves to Accountant I under **daily goals per PMS**
instead of hours, how the rest of the work redistributes, and what that means in
people (hire / release) per role and per POD.

It never writes to Firebase and never touches `app.py` — it only reads files.

> **Sibling tool:** `hours_distribution.py` answers the same staffing questions
> **without** the hybrid (pure hours, no invoice goals) and needs only the export
> + HC. See **`HOURS_DISTRIBUTION.md`**. Shared engine, different proposal.

---

## Files

| File | What it is |
|---|---|
| `hybrid_transition.py` | Model + Streamlit app (port 8508, launch.json entry "Hybrid Transition"). Also home of the shared engine (`rebalance_hour_tasks`, `consolidate_surplus`, `sr_detail`, `sr_reorg`, `required_hc`, `Params`) |
| `hybrid_report_html.py` | Builds the self-contained HTML report for managers (5 tabs + embedded Excel) |
| `hybrid_report_gui.py` | Tkinter desktop generator (GUI) + `--cli` mode for automation |
| `backups/hybrid_*_<date>_pre-*.py` | Snapshots taken before each structural change |

Anything reused by the hours-only tool lives in `hybrid_transition.py` — when
changing those functions, check `hours_distribution.py` still runs.

## Inputs (3 files, every run)

1. **Capacity export** `Capacity_Projection_Cascade_ROI_*.xlsx` — sheets used:
   `Baseline_Audit` (volume, AHT, roles, MRR, go-live/churn, working days),
   `Client_Role_Detail` (month labels + final hours), `Client_FTEs_by_Month`,
   `Employee_Level` (per-person busy/left hours), `Client_Management_Hrs`
   (source of the Sr span band 7–9 and the ops-rhythm formula).
2. **Volume/AHT input** `01 Volume_AHT_*.xlsx` — `vol` (who does what today,
   `Prc`/`Rv` = ideal role per task), `Goals AC1` (invoices/day per PMS × touch),
   `Ideal`, `srs`.
3. **Actual HC** `02 Actual HC_*.xlsx` → `Weekly Report` — active roster, job
   title, pod, **manager email** (direct reports → ops rhythm), start date.

Everything below is derived **per run** from these files. Nothing is hardcoded.

## How to run

```bash
python hybrid_report_gui.py          # desktop GUI: pick 3 files, set params, generate
streamlit run hybrid_transition.py   # full interactive app (port 8508)
```

CLI (automation / testing):

```bash
python hybrid_report_gui.py --cli --export <xlsx> --vol <xlsx> --hc <xlsx> --month 1 --xlsx --out <folder>
```

---

## The model in one page

### 1. Invoice block → Accountant I under goals
- Invoice universe = `Process = AP` and `Sub-process ∈ {Invoice, Invoice from WO, Utility Bill}`, **processing only**. Review stays hours-based with its current owner.
- Goals come from `Goals AC1` (per PMS × Medium/Low touch) and are **linear per invoice hour**, so the AP hours/day are a free parameter.
- 4 scenarios: Medium/Low touch × Full AP (6h/day) / Mixed AP (4h + 2h other).
- **In hours the four scenarios cost the same per touch level** — what changes is the number of *dedicated people* (hours ÷ (AP hrs/day × working days)) and the spare capacity they give back in Mixed.
- **High performers keep their pace**: a person's goal = `max(PMS goal, their own current invoices/day)`. Only people below the goal are raised.
- Assignment is POD-contained, max PMS per AC1 (default 4), and capped by each person's remaining monthly capacity. Volume that no AC1 can absorb creates an **NJ AC1** with its own task rows.

### 2. Sr+ transfer
- Sr. Accountants keep **only** their `Other`-type tasks and tasks whose ideal role is Sr. Everything else goes down to its ideal role.
- Roles above Sr (Assistant Manager, Principal Accountant, Accounting Manager) keep **no ticket work**; combos with no ideal-role match fall to the Sr.
- Sr requirement = **Ops Rhythm + kept tasks**, where `Ops Rhythm = (35 + 1.5 × direct reports) × working_days/20` (Client Management model). Direct reports come from the HC file.

### 3. Task redistribution
- Everyone keeps their **base-month** activities unless they exceed their monthly capacity.
- An over-capacity person releases in this order: **own-role tasks → higher-role tasks they were covering → lower-role tasks** (last resort).
- A task can only go to its **ideal role or one level up**: AC1 → AC2 → GA → GA II. **Never to a Sr** (supervisor). Tasks whose ideal role IS Sr go to Srs.
- Tasks with **no ideal role** in the sheet resolve to the role that does most of that work across Proper (by hours, cascade `type+subtype+activity → type+subtype → type → global`), **capped at Sr**. Exported as `Unclassified_Tasks`.
- New-client volume (clients only present in the export) enters as `UNASSIGNED <pod>` and is 100% distributed; it is sized at steady state so clients going live later still get an owner.
- **Consolidation**: in PODs with surplus, the lightest people are emptied so they show up as *freed* (available for relocation / new clients). Capped by the POD × role surplus so the plan stays realistic.

### 4. Sr organization
- Span band **7–9** direct reports (✅), stretch to **15** if the Sr's free hours cover the extra ops rhythm (🟡), beyond that a new Sr is proposed. All three limits are sidebar/GUI inputs and change the result live.
- `sr_detail(...)` / `sr_reorg(...)` take **`keep_all`**: `False` (hybrid — the Sr keeps only Other + Sr-ideal) or `True` (hours-only model — the Sr keeps everything they do today).
- Every AC1/AC2/GA/GA II must report to a Sr; those reporting to a non-Sr are reassigned inside their POD, preferring the Sr who already owns the clients they work on.
- **Client book follows the team**: if another Sr's reports do most of the work on a client, the client (and its Sr-level hours) moves to that Sr — unless the receiver has no hours left.

---

## The one convention (important)

**Every HC/FTE figure = capacity-model hours ÷ (7.5h × working days)**, where task
hours are grossed up by each role's utilization × absenteeism uplift (AC1 ≈1.33,
Sr ≈2.26, per role/activity from `Baseline_Audit`), and Sr rows add Ops Rhythm.

Consequences to remember:
- The per-person capacities (AC1 134 hrs, GA 126, Sr = 7.5h×wd − ops) are used
  **only to cap individual assignments**, never to compute required HC.
- `role_scenarios` (top tables) and the task detail reconcile within ~0.3%.
- The invoice block is reported as **hours** (demand) and **dedicated people**
  (nómina) separately — mixing them was the original source of confusion.

### Scope of each headline number
| Number | Universe |
|---|---|
| People on payroll — shown as `384 (372 up to Sr + 12 Sr+)` | all active in delivery pods; the split is printed on the card and in the verdict so nobody has to derive it |
| Net balance vs payroll | **AC1 → Sr only** — supervision roles excluded on both sides |
| POD balance (e.g. 372 vs 353.5) | only pod × role pairs holding ticket work (above-Sr have none in the hybrid); the scope note is printed under the section |

---

## Outputs

**HTML report** (self-contained, ~9 MB, Excel embedded): Overview one-pager,
POD Insights, Sr. Accountants, Task Detail viewer (filters: view / POD / manager /
employee / client), How to use & Dictionary.

**Excel** (~20 sheets): `Scenario_Summary`, `Role_FTE_Comparison`,
`Client_Transition`, `Client_Role_FTEs`, `Employee_Transition`,
`AC1_Invoice_Assignments`, `Task_Detail_Current`, `Task_Detail_Hybrid`,
`Reassignment_Log(_Current)`, `NJ_Roster(_Current)`, `HC_by_POD_Role`,
`Req_HC_by_Client`, `Sr_Accountants`, `Sr_Reorg_Employees`, `Sr_Reorg_Result`,
`Sr_Client_Transfers`, `People_Freed`, `Unclassified_Tasks`, `Params`.

**Staffing plan** (one-pager **and** per POD): hire vs release **by role**, with the
POD where each one happens and the net. Sources: hires = NJs created by the
rebalancer (hour work) + NJ AC1s created by the invoice assignment + extra Srs
from `sr_reorg`; releases = people emptied by `consolidate_surplus`.
"Release" = workload fits in colleagues with room → available for relocation,
**not** a termination decision (stated in the report). A role can appear on both
sides because the gap and the surplus live in different PODs.

---

## Parameters (sidebar / GUI)

| Parameter | Default | Notes |
|---|---|---|
| Working days / month | 21 | drives FTE hours (7.5 × wd) and ops rhythm scaling |
| Shrinkage % | 13 | applied to the goals |
| Full AP invoice hrs/day | 6 | |
| Mixed AP invoice hrs/day + other | 4 + 2 | |
| Max PMS per AC1 | 4 | current operating reality |
| Sr span min / max / stretch | 7 / 9 / 15 | band from the capacity model; stretch needs free hours |

---

## Gotchas learned building this

1. **Never use the hours ratio between months to scale ticket volume** — it embeds the learning curve (HOA West looked like +1600%). Volume scales by go-live / final-service date fraction.
2. **Pod strings differ** between sources: `POD 1` (export) vs `Pod 1` (Employee_Level) vs `Pod 10` (HC). Always `canon_pod()`.
3. **`Sr. Accountant = "Pending"`** on new clients — treat as no owner, send the work to the pod's UNASSIGNED bucket, never to a person called "Pending".
4. **Streamlit `@st.cache_data` ignores args whose name starts with `_`** — the cache-busting stamp must be a normal kwarg (`cache_stamp`), otherwise overwriting a file with the same path serves stale data.
5. **Zero-hour rows still need an owner** (tiny AHT tasks) — the UNASSIGNED buckets are emptied completely, not only above a threshold.
6. **Consolidation without a cap frees ~95 people** (it empties anyone nearly idle). Cap it by the POD × role surplus.
