# cascade_ac1_goals.py — AC1 invoice-goal cascade

Standalone tool (Tk GUI + CLI). **Reads only** a `Capacity_Projection_Cascade_ROI_*.xlsx` export and
writes two files. It never touches `app.py` or Firebase.

```
python cascade_ac1_goals.py                       # GUI: pick the file + output folder, 3 inputs
python cascade_ac1_goals.py --cascade X.xlsx --out <folder> [--goal 60 --inv-hrs 5 --prod-hrs 6.8 --keep-file-uplift --ga2-hours 6]
```

## Outputs (timestamped)

1. `Capacity_Projection_Cascade_ROI_<YYYYMMDD>_<HHMMSS>_Invoices.xlsx` — same workbook with required HC recomputed.
   The export is hard-coded values, so downstream sheets are updated by deltas: new = old cell + (new aggregate − old aggregate).
2. `..._Invoices_Comparison.html` — views **Proper / Super POD / POD / Manager**, hours and HC by role and total,
   clients × roles, *current vs invoice-distributed*, months as in the waterfall. Pre-rendered through headless Edge
   (`--dump-dom`) so viewers without JavaScript still show it.

## Model

| Rule | Detail |
|---|---|
| Invoice sub-processes | Billback, Credit Card Expense, Invoice, Invoice from WO, Non-Standard Invoice, Reimbursement, RUBS, Utility Bill — **processing only** (review unchanged) |
| Goal | `goal_per_day` invoices/day in `invoice_hrs` h/shift (UI inputs, defaults **60** and **5**) → goal AHT = hrs × 60 / goal (5 min) |
| AHT | Above goal → lowered to goal AHT. Faster employees keep their pace by client: new AHT = min(current, goal) |
| AC1 shift | `ac1_prod_hrs` = 6.8 productive hours; AC1 conversion H = P × 7.5 / 6.8 (`--keep-file-uplift` keeps the file's uplift) |
| Fill order | Fastest AC1s first (pace at base month; `MIN_TIX` = 100 invoices to be trusted). 1) AC1's own invoices at goal pace 2) invoices from other roles (`move_order` = Sr, GA II, GA, AC2) until `invoice_hrs` per AC1/day 3) remaining AC1 time with tasks the AC1 already has 4) what does not fit goes to the role that does that task most across Proper (`dest_roles` = AC2, GA, GA II) |
| Capacity | AC1 capacity = actual AC1 HC of the POD (row "Accountant I (actual)") × shift × working days. PODs with no AC1 HC (No POD, Pending) do not change |
| GA II | Works **6 h/day**: HC = hours / (6 × working days) |
| Role normalization | Roles above Sr → Sr. Accountant; other unlisted role → its ideal role; no ideal role → Sr. Accountant (`merge_mgmt` relabels `"<role> → Sr"`, zero hours, merged into the Sr row) |
| Totals | Required HC total = sum of role rows; GA II listed in every waterfall; Tasks HC = AC1+AC2+GA+GA II; actual HC counts GA II inside General Accountant |
| Costs | Role cost fitted by least squares from the file (≈ AC1 1,140 / AC2 1,369 / GA 1,900 / Sr 2,536) |
| Rounding | `rnd_like`: 4 decimals when the original had more than 2, else 2 — so rows still add up |

## Code map

`load` / `read_wf_block` (read) → `baseline_shares` (invoice share, pace, slots) → `transform` (fastest-first fill) →
`rebuild_crd` (hours by role → FTE) → `merge_mgmt` → `summary_by_pod` / `pod_x_sr` / `client_fte` / `unit_aggs` →
`update_tables` / `update_waterfall` / `update_overview_forecast` / `insert_ga2_rows` / `process_waterfalls` (write back) →
`build_html` / `prerender_html` → `run` (pipeline) / `gui`.

## Reference result (10-20 file)

October required HC 386.9 today → 361.7 with invoice goals; 448 waterfall checks, 0 mismatches.
Non-AC1 roles drop because the invoice hours move to AC1.

## Pitfalls

- A non-AC1 role's **required** HC drops only because its hours moved to AC1; nothing else changes for it.
- `insert_ga2_rows` adds the GA II rows when the input file does not have them.
- The code comments and file header are in Spanish (historical); UI text of the app itself stays in English.
