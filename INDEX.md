# Capacity Online V3 — Index

Start here. One line per thing: what it is, where it lives, which doc explains it.

## The app

| What | File | Doc |
|---|---|---|
| Capacity Planning (Streamlit, port 8507) — projects required FTEs 7 months forward | `app.py` | **`ARCHITECTURE.md`** (how it works, data flow, section map, exports) |
| Context loader for Claude sessions on `app.py` | `.claude/skills/capacity-context/SKILL.md` | — |
| Project rules (Firebase protection, language, git) | `CLAUDE.md` | — |
| Bug history + prevention rules (read before debugging) | `ERROR_LOG.md` | — |

## Downstream tools (read the capacity export, never modify `app.py`)

| Tool | File(s) | Doc |
|---|---|---|
| Hybrid model — invoices to AC1 under daily goals per PMS | `hybrid_transition.py`, `hybrid_report_html.py`, `hybrid_report_gui.py` | `HYBRID_TRANSITION.md` |
| Hours-only redistribution (today's model, no goals) | `hours_distribution.py` | `HOURS_DISTRIBUTION.md` |
| AC1 invoice-goal cascade — rewrites the cascade workbook + comparison HTML | `cascade_ac1_goals.py` | **`CASCADE_AC1_GOALS.md`** |
| Capacity overview by POD (Excel report) | `capacity_overview_by_pod.py` | — |

## Folders

| Folder | What it holds |
|---|---|
| `backups/` | Dated snapshots of `app.py` and the tools, taken before each structural change (`app_backup_<date>_pre-<change>.py`). Not the source of truth — `git log` is. Not committed. |
| `dashboards/`, `firebase/` | Other Capacity Online surfaces (HTML dashboards, Firebase config). Not part of the Streamlit app. |
| `_debug_checkpoints/` | Local debug dumps. Not committed. |

## Where things come from (data lineage)

```
Volume_AHT xlsx ──┐                                       ┌─ Waterfalls: Overall / By Sr. Accounting Manager / By POD / By Sr.
HC Weekly Report ─┼─► Step 1 baseline ─► Step 2 ─► Step 3 cascade ─┼─ Export all (one .xlsx, ~25 sheets)
HubSpot export ───┤   (hours/FTE per      adjust-    (final_dashboards)└─ Step 4 scenario planner
Initial Expected ─┘    client x role x month) ments

Export all (Capacity_Projection_Cascade_ROI_*.xlsx) ─► hybrid_transition / hours_distribution / cascade_ac1_goals
```

Details per stage are in `ARCHITECTURE.md`.
