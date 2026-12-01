# Capacity Online V3 — Claude Instructions

## CRITICAL: NEVER DELETE USER DATA IN FIREBASE

**This rule overrides all other instructions. No exceptions.**

### Protected data — never delete, overwrite, or null out:
- `employees_data.json` / RTDB node `uploads/employees_data_json` — KPI scores, history, color arrays
- Firestore `commitments` collection — manager commitments per employee/month
- Firestore `followups` collection — follow-up responses submitted by employees
- Firestore `managerComments` collection — above & beyond notes and concern flags
- Firestore `signoffs` collection — sign-off records
- Any other Firestore collection containing user-entered data

### Mandatory protocol before ANY Firebase write that modifies existing data:

1. **Local backup first** — download the full current dataset to a timestamped local file before making changes.
2. **Merge, never replace** — always pull current data, patch only the fields that need updating, then push back. Never overwrite with a potentially incomplete dataset.
3. **Integrity check** — after writing, read back the affected records and verify that:
   - Previously existing fields still exist with their original values
   - No collection document count decreased unexpectedly
   - Spot-check at least 2–3 records that were NOT supposed to change
4. **RTDB writes** — always `ref.get()` → parse → patch target employee only → `ref.set()`. Never construct a fresh object from scratch and set it directly.
5. **Firestore writes** — always use `set(data, merge=True)` or `update()`, never bare `set()` without merge on existing documents.

### If you must delete something:
- Get explicit written confirmation from the user ("yes, delete X")
- Create a timestamped backup of the affected records locally first
- Run the integrity check above after the deletion
- Document what was deleted and why in a comment or log

---

Docs index: **`INDEX.md`** · How the app works: **`ARCHITECTURE.md`**

## Downstream tools — NOT part of the capacity app

These read the capacity export and produce their own reports. They never modify
`app.py`, never write to Firebase, and have their own documentation:

| Tool | Doc | What it is |
|---|---|---|
| `hybrid_transition.py`, `hybrid_report_html.py`, `hybrid_report_gui.py` | **`HYBRID_TRANSITION.md`** | Hybrid model: invoices to AC1 under daily goals vs today's hours model. Streamlit on port 8508 (the capacity app is 8507) |
| `hours_distribution.py` | **`HOURS_DISTRIBUTION.md`** | Same staffing questions with today's model (hours only, no goals); needs just the export + HC |
| `cascade_ac1_goals.py` | **`CASCADE_AC1_GOALS.md`** | AC1 invoice-goal cascade: rewrites the cascade workbook (required HC) + comparison HTML; reads only the export |

Read the matching MD before touching them. Two rules apply to both: one FTE
convention (**capacity hours ÷ 7.5h × working days**, uplift included) and task
escalation that stops at **GA II** — Srs are supervisors.

## General rules

### Language
- All UI strings (labels, buttons, modals, toasts, banners, headers) must be in **English**. No Spanish in the frontend.

### Export completeness
- Every new view or data-entry function must also be wired into the Settings "export all" (`exportFullSnapshotXLSX`).

### Firebase writes — local-first
- Always validate and fix locally before pushing to Firebase (RTDB or Hosting).
- Never push a file to Hosting that hasn't been verified locally first.

### employees_data / RTDB
- Pod field must ONLY contain "Pod N" (a number). Department names (e.g. "Delivery") must never overwrite the pod field.
- Terminated employees must have `active: false` set — do not remove them from the JSON.
- Merge only: when syncing HC or KPI data, only set fields that have new non-null values. Never null out a field that already has a value.

### Git / deploy
- Verify `git remote -v` before every push — two repos exist and they are easy to confuse.
