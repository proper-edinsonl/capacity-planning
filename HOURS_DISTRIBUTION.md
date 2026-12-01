# Hours Distribution Model — proposal with today's model (no hybrid)

`hours_distribution.py` answers the staffing questions **without changing the
operating model**: no invoice goals, no AC1 daily targets, no Full/Mixed AP
scenarios. Pure hours. It proposes how to redistribute the work that exists
today and ends with the verdict: **do we need people (company-wide and per POD),
and who could be released.**

Sibling of the hybrid tool (`HYBRID_TRANSITION.md`) — same engine, different
proposal. Also read-only: never writes to Firebase, never touches `app.py`.

---

## Inputs — only two files + the span of control

1. **Capacity projection export** `Capacity_Projection_Cascade_ROI_*.xlsx`
   `Baseline_Audit` is enough to rebuild the whole operation (~16k task rows with
   person, role, client, volume, AHT, hours, MRR, go-live/churn). Also uses
   `Client_Role_Detail` (months), `Employee_Level` (per-person capacity).
2. **Actual HC** `02 Actual HC_*.xlsx` → `Weekly Report` (active roster, job
   title, pod, manager email → direct reports).
3. **Span of control** asked in the UI: band min / max + stretch limit.

**No volume file needed.** The export identifies people by full name, so the
tool maps *name → email* against the HC (accent/case-insensitive) and accepts
emails directly when the export already has them; people it cannot match are
reported in the Overview and their work is re-placed.

## How to run

```bash
python hours_distribution.py        # GUI: pick 2 files, set span, Generate
```

```bash
python hours_distribution.py --cli --export <xlsx> --hc <xlsx> --month 1 --span-min 7 --span-max 9 --span-stretch 15 --xlsx --out <folder>
```

Output: `Hours_Distribution_Report_<stamp>.html` (self-contained, ~6 MB, Excel
embedded) and optionally the `.xlsx` on its own.

---

## Rules of the proposal

| Step | Rule |
|---|---|
| Starting point | Everyone keeps their **base-month** work |
| Over capacity | Release **own-role tasks first**, then work of **higher roles** they were covering, lower-role work last |
| Where a task can go | Its **ideal role or one level up** (AC1 → AC2 → GA → GA II), inside the same POD, **never to a Sr** |
| Ideal role | Not in the export → derived empirically: the role that does most of that `type + subtype + activity` across Proper by hours, capped at Sr (auditable in the `Ideal_Role_Derivation` sheet) |
| Unowned work | New clients / people missing from the HC → distributed 100% by ideal role |
| Sr+ hand-down | **Toggle** (off by default): off = Srs and above keep what they do today; on = they hand down everything that is not `Other` or Sr-ideal, like the hybrid |
| Sr sizing | Ops Rhythm `(35 + 1.5 × direct reports) × wd/20` + kept tasks; span band + stretch from the inputs |
| Consolidation | In PODs with surplus, the lightest people are emptied so they surface as **freed**, capped by that POD × role surplus |

Same FTE convention as the hybrid tool: **capacity hours ÷ (7.5h × working
days)**, task hours grossed up by each role's utilization × absenteeism, Sr adds
Ops Rhythm. Per-person capacities only cap individual assignments.

---

## What the report says (5 tabs)

1. **Verdict & Overview** — the sentence that answers the question, e.g.
   *"we are short 1.1 HC across AC1–Sr — payroll 384 (372 up to Sr + 12 Sr+), so
   372 operating people vs 373.1 required"*, plus cards (payroll with role
   breakdown, required today vs with the proposal, net balance AC1→Sr, to hire,
   freed, tasks reassigned), the **staffing plan by role** and HC vs required by
   role with the AC1–GA II subtotal.
2. **POD Insights** — per POD: cards (HC, required, surplus/short, hire, freed,
   Sr free hours), staffing plan, HC by role per month, **people freed with who
   takes their work**, Sr availability, and required HC for **every** client.
3. **Sr. Accountants** — bench status and the suggested reporting changes.
4. **Task Detail** — today vs proposed, filters POD → manager → employee →
   client, with hours-by-client when one person is selected.
5. **How to read it** — rules and definitions used in that run.

**Excel (14 sheets):** `Params`, `Staffing_Plan`, `HC_by_POD_Role`,
`Req_HC_by_Client`, `Task_Detail_Today`, `Task_Detail_Proposed`,
`Reassignment_Log`, `NJ_Roster`, `People_Freed`, `Sr_Accountants`,
`Sr_Reorg_Employees`, `Sr_Reorg_Result`, `Sr_Client_Transfers`,
`Ideal_Role_Derivation`.

---

## Reference run (7-27 files, June, span 7/9/15, hand-down off)

- 186 clients · 16,005 task rows · 384 people on payroll.
- Required with the proposal: **373.1** (AC1–GA II 327.9 · Sr 45.2) vs **372**
  operating people → short 1.1 HC.
- Plan: **hire 15** (GA 8 · AC2 4 · AC1 2 · Sr 1) · **free 20** (AC2 12 · AC1 5 ·
  Sr 2 · GA 1) → net −5.
- 2,115 tasks reassigned (6,422 hrs/month).

Read it as: the company is balanced in total but **misallocated** — surplus in
AC2 and gaps in GA, in different PODs.

---

## Gotchas specific to this tool

1. The export gives **names**, the HC gives emails — always go through the
   normalized name map, and treat unmatched people as unowned work.
2. `Baseline_Audit` hours = `tickets × AHT / 60` (steady state). Do not use
   `Prod Hrs (M1)`: it already has the M1 active% and learning curve applied.
3. There is no `Ideal` sheet here — the ideal role is derived per run. If the
   input mix changes, the derivation changes with it (by design).
4. It imports the shared engine from `hybrid_transition.py`; that module imports
   `streamlit`, which prints "No runtime found" warnings in CLI/GUI runs. They
   are harmless (logging is silenced in the GUI).
