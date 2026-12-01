import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import pickle
import glob
import json
from io import BytesIO
from datetime import datetime
from dateutil.relativedelta import relativedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

# --- APP VERSION ---
APP_VERSION = "v8.1.2026.12.01.08.51AM"

def _canon_pod(v):
    """Canonicalize a POD label's leading 'pod' token to uppercase ('Pod 6',
    'pod 6' -> 'POD 6'), leaving everything else untouched. Different sources
    disagree on case (HC report title-cases 'Department unit' -> 'Pod 6';
    the volume file/HubSpot use 'POD 6' as-is) — without this, the SAME POD
    is silently treated as two different PODs everywhere they're joined or
    grouped (splits totals, and duplicates Excel sheet names case-insensitively,
    e.g. 'WF_Pod 6' vs 'WF_POD 6' -> xlsxwriter DuplicateWorksheetName)."""
    import re as _re_pod
    s = str(v or '').strip()
    return _re_pod.sub(r'(?i)^(pod)\b', 'POD', s) if s else s

def _lc_short_m0(gl_series):
    """Bool array: True if Go Live month has < 15 working days remaining (< 3 weeks)."""
    gl_pd  = pd.to_datetime(pd.Series(gl_series), errors='coerce')
    hgl    = gl_pd.notna()
    gl_eom = (gl_pd.dt.to_period('M').dt.to_timestamp('M') + pd.Timedelta(days=1))
    wd     = np.busday_count(
        gl_pd.fillna(pd.Timestamp('2000-01-01')).values.astype('datetime64[D]'),
        gl_eom.fillna(pd.Timestamp('2001-01-01')).values.astype('datetime64[D]')
    )
    return hgl.values & (wd < 15)

# --- SCENARIOS DIRECTORY ---
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
SCENARIOS_DIR = os.path.join(_APP_DIR, "scenarios")
os.makedirs(SCENARIOS_DIR, exist_ok=True)

# --- PARAMS CONFIG DIRECTORY ---
PARAMS_CONFIG_DIR = os.path.join(_APP_DIR, "params_configs")
os.makedirs(PARAMS_CONFIG_DIR, exist_ok=True)

# --- AI PREDICTION CONSTANTS ---
ROLE_HIERARCHY = {
    'Accountant I':       'Accountant II',
    'Accountant II':      'General Accountant',
    'General Accountant': 'Sr. Accountant',
    'General Accountant II': 'Sr. Accountant',
    'Sr. Accountant':     'Sr. Accountant',
}

# General Accountant II work 6 h/day (75% of an 8 h day): HC = hours / (GA2_DAILY_HOURS x workable days)
GA2_DAILY_HOURS = 6.0
GA2_ROLE        = 'General Accountant II'
# Roles that exist in the required-role model (AC1 ... Sr.). Anything else is re-mapped:
#   above Sr. (Manager / Principal / Director ...)  -> Sr. Accountant
#   any other unlisted role                         -> its ideal role, or Sr. Accountant when it has none
_REQ_ROLES = ('Accountant I', 'Accountant II', 'General Accountant', GA2_ROLE, 'Sr. Accountant')

# Dynamic role classification: any title that isn't one of the 4 base
# executor roles counts as 'Manager' (Acct. Manager, Sr. Manager, Director,
# Partner, etc. all collapse into this single bucket without needing to be
# enumerated). Used to keep Manager+ roles from silently being counted as
# Sr. Accountant in the Ideal Proc/Rev pipeline.
_BASE_ROLE_ALIASES = {
    'accountant i':         'Accountant I',
    'accountant ii':        'Accountant II',
    'general accountant':   'General Accountant',
    'sr. accountant':       'Sr. Accountant',
    'sr accountant':        'Sr. Accountant',
    'principal accountant': 'Sr. Accountant',
    'general accountant ii': GA2_ROLE,
    'ga ii':                GA2_ROLE,
}
_ABOVE_SR_RE = re.compile(r'manager|principal|director|head|partner|chief|president|vp', re.I)

def _classify_role(raw) -> str:
    """Normalize a role/title string to one of the required roles (AC1..Sr., incl. GA II),
    'Sr. Accountant' for roles above Sr., 'Manager' for any other unlisted role (sentinel:
    resolve via the ideal role), or '' for blank/NaN (left for callers' own defaults)."""
    s = str(raw).strip().lower()
    if s in ('nan', 'none', ''):
        return ''
    if s in _BASE_ROLE_ALIASES:
        return _BASE_ROLE_ALIASES[s]
    if _ABOVE_SR_RE.search(s):
        return 'Sr. Accountant'      # anything above Sr. is loaded as Sr. Accountant
    return 'Manager'                 # unlisted role -> resolved to its ideal role (or Sr.) by _reassign_manager_role

BASELINE_NETWORK_DAYS = 21.0

COLS_T0_NUM = ['mrr']
COLS_T1_NUM = ['mrr']
COLS_T1_CAT = ['pms']
COLS_T2_NUM = ['mrr', 'res_doors', 'res_prop']
COLS_T2_CAT = ['pms']
COLS_T3_NUM = ['mrr', 'res_doors', 'res_prop', 'commercial_properties', 'commercial_doors']
COLS_T3_CAT = ['pms']
COLS_T4_NUM = ['mrr', 'res_doors', 'res_prop', 'commercial_properties', 'commercial_doors', 'sqft_commercial']
COLS_T4_CAT = ['pms', 'corp_books']
ALL_NUM_COLS = COLS_T4_NUM
ALL_CAT_COLS = COLS_T4_CAT

def _clean_cols(df):
    """Lowercase, strip, spaces→underscore, remove special chars."""
    df = df.copy()
    df.columns = (
        df.columns.str.lower().str.strip()
        .str.replace(r'[\s\-]+', '_', regex=True)
        .str.replace(r'[^a-z0-9_]', '', regex=True)
    )
    return df

def _get_pms_opts(include_all=False, include_unknown=True):
    """Return PMS options from session state (populated from volume file). Fragment-safe."""
    import streamlit as _st
    opts = list(_st.session_state.get('_lista_pms', []))
    if not opts:
        # fallback if file not yet loaded
        opts = ['AppFolio', 'Buildium', 'Propertyware', 'Yardi', 'RealPage', 'ResMan', 'MRI', 'Other']
    if include_unknown and 'Unknown' not in opts:
        opts = opts + ['Unknown']
    if include_all:
        return ['', 'All'] + opts
    return opts

def _build_historical_role_mode_maps(df):
    """
    For each (type, subtype) task, find which base executor role (Accountant
    I/II, General Accountant, Sr. Accountant) most frequently processed /
    reviewed it, based on the real 'Proc Role'/'Rev Role' columns of the
    currently loaded volume snapshot. Used to reassign hours away from
    'Manager' when a task has no defined owner in Ideal_Pairs.
    Manager+ entries are excluded from the mode candidates (we need an
    executor role, not another Manager) so a task processed only by Managers
    yields no entry here and falls back to the caller's default.
    """
    _base_roles = {'Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant'}
    if df is None or df.empty or 'type' not in df.columns or 'subtype' not in df.columns:
        return {}, {}

    df = df.copy()
    df['_type_s']    = df['type'].astype(str).str.strip()
    df['_subtype_s'] = df['subtype'].astype(str).str.strip()
    _gb = df.groupby(['_type_s', '_subtype_s'])

    def _mode_base(s):
        v = s[s.isin(_base_roles)]
        return v.mode().iloc[0] if len(v) > 0 else None

    proc_map = _gb['Proc Role'].agg(_mode_base).dropna().to_dict() if 'Proc Role' in df.columns else {}
    rev_map  = _gb['Rev Role' ].agg(_mode_base).dropna().to_dict() if 'Rev Role'  in df.columns else {}
    return proc_map, rev_map


def _finalize_required_role(role, hist_map, task_key, default='Sr. Accountant'):
    """If `role` classified as 'Manager', reassign it to the historically
    most-frequent executor role for that task, or `default` if no history."""
    if role != 'Manager':
        return role
    return hist_map.get(task_key, default)


def _reassign_manager_role(role, hist_map, task_key, ideal=None):
    """Normalize `role` into the required-role model (AC1 ... Sr., incl. GA II):
      * a listed role (AC1/AC2/GA/GA II/Sr) is kept;
      * a role above Sr. (Manager, Principal, ...) becomes Sr. Accountant;
      * any other unlisted role is loaded as its ideal role (`ideal`), and as
        Sr. Accountant when it has no valid ideal role.
    `hist_map` / `task_key` are kept for call-site compatibility (history is no longer used)."""
    c = _classify_role(role)
    if c == '':
        return role
    if c == 'Manager':
        ic = _classify_role(ideal) if ideal is not None else ''
        return ic if ic in _REQ_ROLES else 'Sr. Accountant'
    return c


def _build_vol_aht_task_df(pms_filter=None):
    """
    Build a task editor DataFrame from df_clean.
    Columns: Type, Subtype, Proc Role, Rev Role, Proc AHT (min), Rev AHT (min), Volume, QC %
    AHTs: median for the selected PMS; fallback to overall median if no data for that PMS.
    """
    import streamlit as _st
    if 'df_clean' not in _st.session_state:
        return pd.DataFrame()

    df = _st.session_state.df_clean.copy()
    # Find AHT columns
    _p_aht_col = next((c for c in df.columns if '>>> FINAL' in c and 'proc' in c.lower() and 'aht' in c.lower()), None)
    _r_aht_col = next((c for c in df.columns if '>>> FINAL' in c and 'rev' in c.lower()  and 'aht' in c.lower()), None)
    if _p_aht_col is None or _r_aht_col is None:
        return pd.DataFrame()

    # Ensure numeric AHTs
    df[_p_aht_col] = pd.to_numeric(df[_p_aht_col], errors='coerce')
    df[_r_aht_col] = pd.to_numeric(df[_r_aht_col], errors='coerce')

    # Keep only valid task rows
    df = df.dropna(subset=['type', 'subtype', _p_aht_col])
    df['_type_s']    = df['type'].astype(str).str.strip()
    df['_subtype_s'] = df['subtype'].astype(str).str.strip()
    df['_pms_s']     = df['PMS'].astype(str).str.strip().str.lower() if 'PMS' in df.columns else ''

    # Role per task (mode of Ideal Proc / Ideal Rev)
    _role_gb = df.groupby(['_type_s', '_subtype_s'])
    def _mode(s):
        v = s.dropna()
        return v.mode().iloc[0] if len(v) > 0 else ''

    _proc_role_map = _role_gb['Ideal Proc'].agg(_mode).to_dict() if 'Ideal Proc' in df.columns else {}
    _rev_role_map  = _role_gb['Ideal Rev' ].agg(_mode).to_dict() if 'Ideal Rev'  in df.columns else {}

    # Overall median AHT per task
    _overall_p = _role_gb[_p_aht_col].median().to_dict()
    _overall_r = _role_gb[_r_aht_col].median().to_dict()

    # PMS-specific median AHT per task (if filter given)
    _pms_p = {}
    _pms_r = {}
    if pms_filter:
        _pms_low = str(pms_filter).strip().lower()
        _df_pms  = df[df['_pms_s'] == _pms_low]
        if not _df_pms.empty:
            _pms_gb  = _df_pms.groupby(['_type_s', '_subtype_s'])
            _pms_p   = _pms_gb[_p_aht_col].median().to_dict()
            _pms_r   = _pms_gb[_r_aht_col].median().to_dict()

    # Build one row per unique (type, subtype)
    tasks = (
        df[['_type_s', '_subtype_s']].drop_duplicates()
        .sort_values(['_type_s', '_subtype_s'])
        .reset_index(drop=True)
    )
    rows = []
    for _, r in tasks.iterrows():
        key = (r['_type_s'], r['_subtype_s'])
        p_aht = round(float(_pms_p.get(key, _overall_p.get(key, 15.0)) or 15.0), 2)
        r_aht = round(float(_pms_r.get(key, _overall_r.get(key,  5.0)) or  5.0), 2)
        rows.append({
            'Type':         r['_type_s'],
            'Subtype':      r['_subtype_s'],
            'Proc Role':    _proc_role_map.get(key, 'Accountant I'),
            'Rev Role':     _rev_role_map.get(key,  'Sr. Accountant'),
            'Proc AHT (min)': p_aht,
            'Rev AHT (min)':  r_aht,
            'Volume':       0,
            'QC %':         100.0,
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# INITIAL EXPECTED — parse / compare / baseline override
# ══════════════════════════════════════════════════════════════════════════════
_IE_SRC_HIST, _IE_SRC_INIT, _IE_SRC_PROJ = "Historical", "Initial Expected", "Projection"


def _parse_initial_expected(file_bytes):
    """Parse the 'Initial Expected' workbook (volume-file-shaped, one row per
    client × Process × Task) into a normalized task-level DataFrame.
    Repeated header rows inside the sheet are dropped."""
    raw = pd.read_excel(BytesIO(file_bytes))
    raw.columns = raw.columns.astype(str).str.strip()
    if 'client_name' not in raw.columns:
        raise ValueError("Initial Expected file needs a 'client_name' column.")
    raw = raw[raw['client_name'].notna() & (raw['client_name'].astype(str).str.strip() != 'client_name')].copy()

    def _num(col):
        return pd.to_numeric(raw[col], errors='coerce').fillna(0.0) if col in raw.columns else pd.Series(0.0, index=raw.index)

    def _txt(col, default=''):
        if col not in raw.columns:
            return pd.Series(default, index=raw.index)
        s = raw[col].astype(str).str.strip()
        return s.where(~s.str.lower().isin({'nan', 'none', ''}), default)

    out = pd.DataFrame({
        'client_name': raw['client_name'].astype(str).str.strip(),
        'type':        _txt('Process'),
        'subtype':     _txt('Task'),
        'vol_proc':    _num('Expected Volume To Process').where(_num('Expected Volume To Process') > 0, _num('Volume')),
        'vol_rev':     _num('Expected Volume To Review'),
        'proc_aht':    _num('Proc AHT (Mins)'),
        'rev_aht':     _num('Rev AHT (Mins)'),
        'proc_hours':  _num('Expected Processing Hours'),
        'rev_hours':   _num('Expected Reviewing Hours'),
        'proc_role':   _txt('Processor', 'Accountant I'),
        'rev_role':    _txt('Reviewer', ''),
        'MRR':         _num('MRR'),
        'PMS':         _txt('PMS'),
        'record_id':   _clean_record_id(raw[next((c for c in raw.columns if c.lower().replace(' ', '') in ('recordid', 'hubspotid')), None)])
                       if any(c.lower().replace(' ', '') in ('recordid', 'hubspotid') for c in raw.columns)
                       else pd.Series('', index=raw.index),
        'pod':         _txt('Pod') if 'Pod' in raw.columns else _txt('POD'),
    })
    out['pod'] = out['pod'].apply(_canon_pod)
    # a client's Record ID / Pod may be filled only on some rows -> propagate within the client
    for _c in ('record_id', 'pod'):
        out[_c] = out.groupby('client_name')[_c].transform(lambda x: next((v for v in x if str(v).strip()), ''))
    return out.reset_index(drop=True)


def _ie_align_names(ie_df, df_hist):
    """If an Initial Expected client has the same Record ID as a historical client but a
    different name, rename it to the historical name so both land on one comparison row."""
    if ie_df is None or ie_df.empty or df_hist is None or df_hist.empty:
        return ie_df
    rid_col = next((c for c in df_hist.columns if str(c).lower().replace(' ', '') in ('recordid', 'hubspotid')), None)
    if rid_col is None or 'client_name' not in df_hist.columns:
        return ie_df
    h = pd.DataFrame({'rid': _clean_record_id(df_hist[rid_col]), 'name': df_hist['client_name'].astype(str)})
    h = h[h['rid'] != ''].drop_duplicates('rid')
    rid2name = dict(zip(h['rid'], h['name']))
    out = ie_df.copy()
    mapped = out['record_id'].map(rid2name)
    out['client_name'] = mapped.where(mapped.notna(), out['client_name'])
    return out


def _ie_client_totals(ie_df):
    """Per-client totals of the Initial Expected data."""
    if ie_df is None or ie_df.empty:
        return pd.DataFrame(columns=['client', 'ie_vol', 'ie_hours', 'ie_aht', 'ie_mrr'])
    g = ie_df.groupby('client_name').agg(
        ie_vol=('vol_proc', 'sum'), ie_proc_h=('proc_hours', 'sum'),
        ie_rev_h=('rev_hours', 'sum'), ie_mrr=('MRR', 'max')).reset_index()
    g['ie_hours'] = g['ie_proc_h'] + g['ie_rev_h']
    g['ie_aht'] = np.where(g['ie_vol'] > 0, g['ie_proc_h'] * 60.0 / g['ie_vol'], 0.0)
    return g.rename(columns={'client_name': 'client'})[['client', 'ie_vol', 'ie_hours', 'ie_aht', 'ie_mrr']]


def _hist_client_totals(df_hist):
    """Per-client totals of the historical Volume/AHT base (vol_merged)."""
    cols = ['client_name', 'Capacity Processing Hours', 'Capacity reviewing hours', 'Closed tickets with Proc time']
    if df_hist is None or df_hist.empty or any(c not in df_hist.columns for c in cols):
        return pd.DataFrame(columns=['client', 'h_vol', 'h_hours', 'h_aht', 'h_mrr'])
    d = df_hist.copy()
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors='coerce').fillna(0.0)
    d['_mrr'] = pd.to_numeric(d['MRR'].astype(str).str.replace(r'[$, ]', '', regex=True), errors='coerce').fillna(0.0) if 'MRR' in d.columns else 0.0
    g = d.groupby('client_name').agg(
        h_vol=('Closed tickets with Proc time', 'sum'), h_proc=('Capacity Processing Hours', 'sum'),
        h_rev=('Capacity reviewing hours', 'sum'), h_mrr=('_mrr', 'max')).reset_index()
    g['h_hours'] = g['h_proc'] + g['h_rev']
    g['h_aht'] = np.where(g['h_vol'] > 0, g['h_proc'] * 60.0 / g['h_vol'], 0.0)
    return g.rename(columns={'client_name': 'client'})[['client', 'h_vol', 'h_hours', 'h_aht', 'h_mrr']]


def _df_clean_hours_by_client():
    """Monthly hours per client computed from df_clean rows (tickets x AHT / 60).
    Covers clients injected by the forecast (AI Prediction / HubSpot) that are not in the Step 1 base."""
    d = st.session_state.get('df_clean')
    need = ['client_name', 'Closed tickets with Proc time', '>>> FINAL Capacity Proc AHT']
    if d is None or d.empty or any(c not in d.columns for c in need):
        return pd.DataFrame(columns=['client', 'p_hours'])
    t = pd.to_numeric(d['Closed tickets with Proc time'], errors='coerce').fillna(0.0)
    a_ = pd.to_numeric(d['>>> FINAL Capacity Proc AHT'], errors='coerce').fillna(0.0)
    hrs = t * a_ / 60.0
    if 'Closed tickets with rev time' in d.columns and '>>> FINAL Capacity Rev AHT' in d.columns:
        hrs = hrs + (pd.to_numeric(d['Closed tickets with rev time'], errors='coerce').fillna(0.0)
                     * pd.to_numeric(d['>>> FINAL Capacity Rev AHT'], errors='coerce').fillna(0.0) / 60.0)
    g = hrs.groupby(d['client_name'].astype(str)).sum().reset_index()
    g.columns = ['client', 'p_hours']
    return g


def _proj_client_totals():
    """Per-client projected monthly hours: Step 1 base hours (first projected month) when the
    client is in the base, else hours of its df_clean rows (forecast-added clients).
    Returns (DataFrame[client, p_hours], month_label)."""
    fb = _df_clean_hours_by_client()
    cd = st.session_state.get('calc_data')
    base = cd.get('df_resumen_base_ideal') if cd else None
    hcols = [c for c in base.columns if c.endswith(' - Base Hours')] if base is not None and not base.empty else []
    if not hcols:
        return fb, ''
    col = hcols[1] if len(hcols) > 1 else hcols[0]
    g = base.groupby('Client')[col].sum().reset_index().rename(columns={'Client': 'client', col: 'p_hours'})
    extra = fb[~fb['client'].isin(g['client'])]
    return pd.concat([g, extra], ignore_index=True), col.replace(' - Base Hours', '')


def _build_ie_comparison(df_hist, ie_df):
    """One row per client. A client enters the summary if it has Historical AND
    Projection data, or if it has Initial Expected data."""
    h = _hist_client_totals(df_hist)
    i = _ie_client_totals(ie_df)
    p, p_label = _proj_client_totals()
    m = h.merge(p, on='client', how='outer').merge(i, on='client', how='outer')
    if m.empty:
        return m, p_label
    # empty frames (e.g. no Step 1 yet) come through the merge as object dtype
    for _c in m.columns:
        if _c != 'client':
            m[_c] = pd.to_numeric(m[_c], errors='coerce')
    has_h, has_p, has_i = m['h_hours'].notna(), m['p_hours'].notna(), m['ie_hours'].notna()
    m = m[(has_h & has_p) | has_i].copy()
    m['Δ Init vs Hist (h)'] = m['ie_hours'] - m['h_hours']
    m['Δ Proj vs Hist (h)'] = m['p_hours'] - m['h_hours']
    return m.sort_values('client').reset_index(drop=True), p_label


def _build_ie_comparison_ai(df_hist, ie_df, df_pred):
    """Comparison for the clients of the AI forecast: Historical vs Initial Expected vs the
    AI-predicted hours (productive proc + rev) that 'Add to Baseline' is about to inject."""
    p = df_pred.copy()
    p['_h'] = pd.to_numeric(p.get('_prod_p_hrs'), errors='coerce').fillna(0.0) + \
              pd.to_numeric(p.get('_prod_r_hrs'), errors='coerce').fillna(0.0)
    p = p.groupby('_client')['_h'].sum().reset_index().rename(columns={'_client': 'client', '_h': 'p_hours'})
    h = _hist_client_totals(df_hist)
    i = _ie_client_totals(ie_df)
    # every client in the Initial Expected file shows up, even if the forecast has no row for it
    m = p.merge(i, on='client', how='outer').merge(h, on='client', how='left')
    for _c in m.columns:
        if _c != 'client':
            m[_c] = pd.to_numeric(m[_c], errors='coerce')
    m['Δ Init vs Hist (h)'] = m['ie_hours'] - m['h_hours']
    m['Δ Proj vs Hist (h)'] = m['p_hours'] - m['h_hours']
    return m.sort_values('client').reset_index(drop=True), 'AI forecast'


def _ie_default_choice(row):
    if pd.notna(row.get('h_hours')):
        return _IE_SRC_HIST
    if pd.notna(row.get('ie_hours')):
        return _IE_SRC_INIT
    return _IE_SRC_PROJ


def _apply_initial_expected_to_df(df, filt_clients=None):
    """Step 1 hook: clients whose chosen data base is 'Initial Expected' have their
    historical rows replaced by synthetic task rows built from the Initial Expected
    file. POD / Sr. / Go Live / PMS are carried over from the historical rows when the
    client already exists. Returns (df, list_of_applied_clients)."""
    ie_df = st.session_state.get('_ie_df')
    choices = st.session_state.get('_ie_choice', {})
    if ie_df is None or ie_df.empty or not choices:
        return df, []
    sel = [c for c, v in choices.items() if v == _IE_SRC_INIT]
    if not sel:
        return df, []
    # Ideal Rev per task (mode of the Ideal Rev column in the data) — used when the
    # Initial Expected row has no Reviewer (e.g. Pre-Work tasks have no review step)
    _ir_mode = {}
    if 'Ideal Rev' in df.columns and 'type' in df.columns and 'subtype' in df.columns:
        _tmp = df[['type', 'subtype', 'Ideal Rev']].dropna()
        _tmp = _tmp[~_tmp['Ideal Rev'].astype(str).str.strip().str.lower().isin({'', 'nan', 'none'})]
        _ir_mode = {k: g['Ideal Rev'].astype(str).str.strip().mode().iloc[0]
                    for k, g in _tmp.groupby([_tmp['type'].astype(str).str.strip(), _tmp['subtype'].astype(str).str.strip()])}
    applied, rows = [], []
    for cn in sel:
        ie_c = ie_df[ie_df['client_name'] == cn]
        if ie_c.empty:
            continue
        if filt_clients and cn not in filt_clients and not (df['client_name'] == cn).any():
            continue   # client excluded by the active client filter
        old = df[df['client_name'] == cn]
        keep = {}
        for k in ['POD', 'Sr. Accountant', 'Go Live', 'Final Service Date', 'PMS', 'Record ID', 'record_id',
                  'Res doors', 'Res Prop', 'Commercial Properties', 'Commercial Doors', 'SQFT Commercial', 'Corp Books']:
            if k in old.columns and old[k].notna().any():
                keep[k] = old[k].dropna().iloc[0]
        ie_pod = next((v for v in ie_c['pod'] if str(v).strip()), '')
        ie_rid = next((v for v in ie_c['record_id'] if str(v).strip()), '')
        if ie_pod:
            keep['POD'] = ie_pod
        if ie_rid:
            keep['Record ID'] = ie_rid
            keep['record_id'] = ie_rid
        for _, r in ie_c.iterrows():
            _rev_role = r['rev_role'] or _ir_mode.get((str(r['type']).strip(), str(r['subtype']).strip())) or r['proc_role']
            row = {
                'client_name': cn, 'type': r['type'], 'subtype': r['subtype'],
                'Closed tickets with Proc time': float(r['vol_proc']),
                'Closed tickets with rev time':  float(r['vol_rev']),
                '>>> FINAL Capacity Proc AHT':   float(r['proc_aht']),
                '>>> FINAL Capacity Rev AHT':    float(r['rev_aht']),
                'Capacity Processing Hours':     float(r['proc_hours']),
                'Capacity reviewing hours':      float(r['rev_hours']),
                'Proc Role': r['proc_role'], 'Rev Role': _rev_role,
                'Ideal Proc': r['proc_role'], 'Ideal Rev': _rev_role,
                'MRR': float(r['MRR']), 'Status': 'Client', 'status': 'client',
                'POD': keep.get('POD', ''),
                'Go Live': pd.NaT, 'Final Service Date': pd.NaT,
            }
            row['PMS'] = keep.get('PMS', r['PMS'])
            for k, v in keep.items():
                row[k] = v
            rows.append(row)
        applied.append(cn)
    if not applied:
        return df, []
    df = df[~df['client_name'].isin(applied)]
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True), applied


def _render_ie_comparison(ai_pred=None, key_sfx=''):
    """Hours-only comparison (Historical vs Initial Expected vs Projection) with a per-client
    checkbox to use the Initial Expected hours. Rendered right before 'Apply Cascade', i.e. after
    the forecast (AI Prediction / HubSpot) has run, or before the waterfalls when no forecast is used.
    The choice is applied to the cascade input (a copy of df_clean); Step 1 is not re-run."""
    ie_loaded = st.session_state.get('_ie_df')
    if ie_loaded is None or ie_loaded.empty:
        return
    hist_raw = st.session_state.get('_ie_hist_raw')
    if hist_raw is None and 'pipeline_vol_merged' in st.session_state:
        hist_raw = st.session_state.pipeline_vol_merged
    if ai_pred is not None and not ai_pred.empty:
        # align Initial Expected names to the forecast's client names (case / spacing)
        _ai_names = {str(n).lower().strip(): str(n) for n in ai_pred['_client'].dropna().unique()}
        _re = ie_loaded.copy()
        _re['client_name'] = _re['client_name'].map(lambda n: _ai_names.get(str(n).lower().strip(), n))
        if not _re.equals(ie_loaded):
            st.session_state['_ie_df'] = _re
            ie_loaded = _re
    _aligned = _ie_align_names(ie_loaded, hist_raw)
    if _aligned is not None and not _aligned.equals(ie_loaded):
        # the choice dict is keyed by client name: carry old keys over to the new names
        st.session_state['_ie_df'] = _aligned
        ie_loaded = _aligned
    with st.container(border=True):
        st.markdown("**📊 Which hours to use? — Historical vs Initial Expected vs Projection**")
        if ai_pred is not None and not ai_pred.empty:
            cmp, p_lbl = _build_ie_comparison_ai(hist_raw, ie_loaded, ai_pred)
        else:
            cmp, p_lbl = _build_ie_comparison(hist_raw, ie_loaded)
        if cmp.empty:
            st.info("No clients with Historical + Projection, or with Initial Expected.")
            return
        st.caption(
            "Monthly hours (Processing + Reviewing)"
            + (" · Projection = AI-predicted hours (productive)" if p_lbl == "AI forecast" else (f" · Projection = Step 1 base hours for {p_lbl}, or forecast rows for added clients" if p_lbl else ""))
            + ". Check **Use Initial Expected** to replace that client's hours when the cascade runs."
        )
        prev = st.session_state.get('_ie_choice', {})
        has_ie = cmp['ie_hours'].notna().values
        use_default = [
            (prev[r['client']] == _IE_SRC_INIT) if r['client'] in prev
            else bool(pd.isna(r['h_hours']) and pd.isna(r['p_hours']) and pd.notna(r['ie_hours']))
            for _, r in cmp.iterrows()
        ]
        view = pd.DataFrame({
            'Client':     cmp['client'],
            'Historical': cmp['h_hours'].round(1),
            'Initial Expected': cmp['ie_hours'].round(1),
            'Projection': cmp['p_hours'].round(1),
            'Use Initial Expected': use_default,
        })
        edited = st.data_editor(
            view, hide_index=True, use_container_width=True, key=f"ie_cmp_editor{key_sfx}",
            height=min(38 + 35 * len(view), 380),
            disabled=[c for c in view.columns if c != 'Use Initial Expected'],
            column_config={'Use Initial Expected': st.column_config.CheckboxColumn('Use Initial Expected')},
        )
        new_choice = {}
        for i, (cl, chk) in enumerate(zip(edited['Client'], edited['Use Initial Expected'])):
            new_choice[cl] = _IE_SRC_INIT if (bool(chk) and has_ie[i]) else _IE_SRC_HIST
        if any(bool(c) and not has_ie[i] for i, c in enumerate(edited['Use Initial Expected'])):
            st.warning("Some checked clients have no Initial Expected data; they are ignored.")
        changed = any(prev.get(k, _IE_SRC_HIST) != v for k, v in new_choice.items())
        st.session_state['_ie_choice'] = {**prev, **new_choice}
        n_init = sum(1 for v in new_choice.values() if v == _IE_SRC_INIT)
        st.caption(f"{n_init} client(s) will use Initial Expected hours instead of the prediction/historical when the cascade runs.")
        if changed and 'final_dashboards' in st.session_state:
            st.info("Selection changed. Click **Apply Cascade & Generate Dashboards** to refresh the waterfalls.")


def _make_ai_prediction_fragment(pfx, add_to_scenario, add_to_baseline=False):
    @st.fragment
    def _ai_frag():
        _n_clients = st.session_state.df_clean['client_name'].nunique() if 'client_name' in st.session_state.df_clean.columns else '?'
        st.info(f"📊 Training on **{_n_clients}** existing clients from Step 1.")

        if add_to_scenario:
            # Mode selector only shown in Step 4
            _ai_mode = st.radio(
                "Purpose",
                ["➕ Add to Step 4 Scenario", "🔍 Just calculate prediction"],
                horizontal=True,
                key=f"{pfx}_ai_mode"
            )
            if _ai_mode == "➕ Add to Step 4 Scenario":
                st.caption(
                    "Predicted hours will be added to the scenario's Required Hours per role "
                    "when you click **Apply to Scenario** after running the prediction."
                )
            else:
                st.caption("Prediction only — results will not affect the scenario.")
        else:
            _ai_mode = "🔍 Just calculate prediction"
            st.caption("Prediction only — results will not affect the scenario.")

        # Input method
        _queued_nc = st.session_state.get('pipeline_new_clients', pd.DataFrame())
        _has_queued = len(_queued_nc) > 0
        if _has_queued:
            st.success(f"🤖 **{len(_queued_nc)} new clients queued** from HubSpot update.")

        _ai_input = st.radio(
            "Input method",
            ["📂 File Upload", "✏️ Manual Entry"],
            horizontal=True,
            key=f"{pfx}_ai_input_mode"
        )

        # Example file download
        _ex_buf = BytesIO()
        _ex_df = pd.DataFrame([{
            "Company Name": "Acme Properties", "POD": "POD A", "Go Live Date": "2026-04-01",
            "MRR ($)": 3500, "PMS": "AppFolio", "Res Doors": 250, "Res Properties": 80,
            "Comm Doors": 0, "Comm Properties": 0, "SQFT Commercial": 0, "Corp Books": "No"
        }, {
            "Company Name": "Blue Sky Mgmt", "POD": "POD B", "Go Live Date": "2026-05-01",
            "MRR ($)": 5200, "PMS": "Buildium", "Res Doors": 420, "Res Properties": 140,
            "Comm Doors": 20, "Comm Properties": 5, "SQFT Commercial": 0, "Corp Books": "No"
        }])
        with pd.ExcelWriter(_ex_buf, engine='openpyxl') as _ex_xw:
            _ex_df.to_excel(_ex_xw, sheet_name='New Clients', index=False)
        st.download_button(
            "📄 Download Example File",
            _ex_buf.getvalue(),
            file_name="NewClients_Example.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{pfx}_ai_ex_dl"
        )

        _ai_col1, _ai_col2 = st.columns(2)
        with _ai_col1:
            _ai_month = st.selectbox(
                "Projection month:",
                options=list(range(7)),
                format_func=lambda i: meses_proyeccion[i],
                key=f"{pfx}_ai_month_idx"
            )
        with _ai_col2:
            if _ai_input == "📂 File Upload":
                _ai_nc_lbl = "Override queued clients" if _has_queued else "Upload New Clients file (needs 'New Clients' sheet)"
                _ai_nc_file = st.file_uploader(_ai_nc_lbl, type=["xlsx","xls"], key=f"{pfx}_ai_nc_upload")
            else:
                _ai_nc_file = None

        if _ai_input == "✏️ Manual Entry":
            _pms_opts_ai = _get_pms_opts(include_unknown=True)
            _cb_opts_ai  = ['Yes','No','Unknown']
            _hs_snap_ai  = st.session_state.get('hs_parsed')
            # Merge baseline PODs with any POD values that appear in the HubSpot file
            _hs_pods_extra = []
            if _hs_snap_ai is not None and not _hs_snap_ai.empty and '_pod' in _hs_snap_ai.columns:
                _hs_pods_extra = [
                    p for p in _hs_snap_ai['_pod'].dropna().astype(str).str.strip().unique()
                    if p and p.lower() not in ('nan', 'none', '')
                ]
            _pod_opts_ai = [""] + sorted(set(lista_pods) | set(_hs_pods_extra))

            _hdr_col, _sync_col = st.columns([3, 1])
            with _hdr_col:
                st.write("**New Clients — Manual Entry**")
            with _sync_col:
                _hs_no_file = _hs_snap_ai is None or (_hs_snap_ai is not None and _hs_snap_ai.empty)
                _hs_btn_lbl = ("🔄 Sync from HubSpot" if not _hs_no_file
                               else "📂 Upload HubSpot file")
                _hs_btn_help = (
                    f"HubSpot file loaded ({len(_hs_snap_ai)} rows). "
                    "Click to fill empty POD / Go Live / MRR / PMS / Res Doors / SQFT from HubSpot."
                    if not _hs_no_file
                    else "No HubSpot file loaded yet. Click to upload one and auto-fill fields."
                )
                if st.button(
                    _hs_btn_lbl,
                    key=f"{pfx}_ai_hs_sync_btn",
                    use_container_width=True,
                    help=_hs_btn_help,
                    type="secondary" if _hs_no_file else "primary",
                ):
                    if _hs_no_file:
                        st.session_state[f"{pfx}_ai_hs_show_upload"] = True
                        st.rerun(scope="fragment")
                    else:
                        _tbl_before = st.session_state.get(f"{pfx}_ai_manual_clients", pd.DataFrame())
                        if not _tbl_before.empty:
                            _tbl_after = _enrich_ai_from_hs(_tbl_before, _hs_snap_ai)
                            st.session_state[f"{pfx}_ai_manual_clients"] = _tbl_after
                            # Clear the data_editor's own key so it re-initialises from new data
                            st.session_state.pop(f"{pfx}_ai_manual_editor", None)
                            _fields = ['POD', 'Go Live Date', 'MRR ($)', 'PMS', 'Res Doors', 'SQFT Commercial']
                            _filled = sum(
                                1 for f in _fields
                                if f in _tbl_before.columns and f in _tbl_after.columns
                                and (_tbl_after[f] != _tbl_before[f]).any()
                            )
                            if _filled:
                                st.success(f"✅ Synced — {_filled} field(s) updated.")
                            else:
                                st.info("ℹ️ No new data — all fields already filled or no name matches.")
                            st.rerun(scope="fragment")
                        else:
                            st.warning("Table is empty — add clients first.")

            # If no HubSpot file loaded, show an inline uploader
            if st.session_state.get(f"{pfx}_ai_hs_show_upload"):
                _hs_inline = st.file_uploader(
                    "📂 Upload HubSpot file to sync POD / Go Live / MRR / PMS:",
                    type=["xlsx", "xls"],
                    key=f"{pfx}_ai_hs_inline_upload",
                )
                if _hs_inline is not None:
                    try:
                        _parsed_inline = _parse_hubspot_file(_hs_inline)
                        st.session_state['hs_parsed'] = _parsed_inline
                        _hs_snap_ai = _parsed_inline
                        _tbl_before = st.session_state.get(f"{pfx}_ai_manual_clients", pd.DataFrame())
                        _tbl_after  = _enrich_ai_from_hs(_tbl_before, _hs_snap_ai)
                        st.session_state[f"{pfx}_ai_manual_clients"] = _tbl_after
                        # Clear the data_editor's own key so it re-initialises from new data
                        st.session_state.pop(f"{pfx}_ai_manual_editor", None)
                        _fields = ['POD', 'Go Live Date', 'MRR ($)', 'PMS', 'Res Doors', 'SQFT Commercial']
                        _filled = sum(
                            1 for f in _fields
                            if f in _tbl_before.columns and f in _tbl_after.columns
                            and (_tbl_after[f] != _tbl_before[f]).any()
                        )
                        st.session_state.pop(f"{pfx}_ai_hs_show_upload", None)
                        if _filled:
                            st.success(f"✅ Synced — {_filled} field(s) updated from HubSpot.")
                        else:
                            st.info("ℹ️ No new data — all fields already filled or no name matches.")
                        st.rerun(scope="fragment")
                    except Exception as _hs_err:
                        st.error(f"Could not parse HubSpot file: {_hs_err}")

            if f"{pfx}_ai_manual_clients" not in st.session_state:
                st.session_state[f"{pfx}_ai_manual_clients"] = pd.DataFrame(columns=[
                    "Company Name", "POD", "Go Live Date", "MRR ($)", "PMS",
                    "Res Doors", "Res Properties", "Comm Doors", "Comm Properties",
                    "SQFT Commercial", "Corp Books"
                ])
            st.session_state[f"{pfx}_ai_manual_clients"] = st.data_editor(
                st.session_state[f"{pfx}_ai_manual_clients"],
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "Company Name":    st.column_config.TextColumn("Company Name", required=True),
                    "POD":             st.column_config.TextColumn("POD", help="POD / team assignment (auto-filled from HubSpot)"),
                    "Go Live Date":    st.column_config.TextColumn("Go Live Date (YYYY-MM-DD)"),
                    "MRR ($)":         st.column_config.NumberColumn("MRR ($)", min_value=0, format="$%d"),
                    "PMS":             st.column_config.SelectboxColumn("PMS", options=_pms_opts_ai),
                    "Res Doors":       st.column_config.NumberColumn("Res Doors", min_value=0),
                    "Res Properties":  st.column_config.NumberColumn("Res Properties", min_value=0),
                    "Comm Doors":      st.column_config.NumberColumn("Comm Doors", min_value=0),
                    "Comm Properties": st.column_config.NumberColumn("Comm Properties", min_value=0),
                    "SQFT Commercial": st.column_config.NumberColumn("SQFT Commercial", min_value=0),
                    "Corp Books":      st.column_config.SelectboxColumn("Corp Books", options=_cb_opts_ai),
                },
                key=f"{pfx}_ai_manual_editor"
            )

        st.caption(
            "💡 Cost auto-adjusted to stay within **45–55% of MRR**: "
            "if cost falls outside the band, AHT is scaled to the nearest edge "
            "(up to 45% when too low, down to 55% when too high)."
        )
        if st.button("🤖 Run AI Prediction", type="primary", use_container_width=True, key=f"{pfx}_ai_run"):
            _use_manual = (_ai_input == "✏️ Manual Entry")
            _use_queued = not _use_manual and _has_queued and _ai_nc_file is None
            if _use_manual and len(st.session_state.get(f"{pfx}_ai_manual_clients", pd.DataFrame())) == 0:
                st.error("⚠️ Add at least one client to the manual entry table.")
            elif not _use_manual and not _use_queued and _ai_nc_file is None:
                st.error("⚠️ Please upload a New Clients file.")
            else:
                with st.spinner("Training models and generating predictions..."):
                    try:
                        # ── 1. PREPARE TRAINING DATA ──────────────────────────────
                        df_vol = _clean_cols(st.session_state.df_clean.copy())
                        if 'status' in df_vol.columns:
                            df_vol = df_vol[df_vol['status'].astype(str).str.strip().str.lower() == 'client']
                        if 'go_live' in df_vol.columns:
                            df_vol['go_live'] = pd.to_datetime(df_vol['go_live'], errors='coerce')
                            df_vol = df_vol[df_vol['go_live'] < (pd.Timestamp.today() - pd.DateOffset(months=3))]
                        if df_vol.empty:
                            st.error("Training data is empty after filters.")
                            st.stop()

                        for col in ALL_NUM_COLS:
                            if col in df_vol.columns:
                                df_vol[col] = pd.to_numeric(df_vol[col], errors='coerce').fillna(0)
                            else:
                                df_vol[col] = 0.0

                        if 'type' in df_vol.columns and 'subtype' in df_vol.columns:
                            df_vol['task_name'] = df_vol['type'].astype(str) + " - " + df_vol['subtype'].astype(str)
                        else:
                            df_vol['task_name'] = 'General Task'

                        vol_target_candidates = [c for c in df_vol.columns if 'closed_tickets' in c and 'proc' in c]
                        vol_target = vol_target_candidates[0] if vol_target_candidates else None
                        if vol_target is None:
                            st.error("Could not find 'Closed tickets with Proc time' column.")
                            st.stop()
                        df_vol[vol_target] = pd.to_numeric(df_vol[vol_target], errors='coerce').fillna(0)

                        for col in ALL_CAT_COLS:
                            if col not in df_vol.columns:
                                df_vol[col] = 'Unknown'
                            df_vol[col] = df_vol[col].astype(str).replace(['nan','None',''], 'Unknown').fillna('Unknown')

                        client_features = (
                            df_vol[['client_name'] + ALL_NUM_COLS + ALL_CAT_COLS]
                            .drop_duplicates(subset=['client_name'])
                            .set_index('client_name')
                        )

                        pms_enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=int)
                        pms_encoded = pms_enc.fit_transform(client_features[['pms']])
                        pms_cols = pms_enc.get_feature_names_out(['pms'])

                        cb_enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=int)
                        cb_encoded = cb_enc.fit_transform(client_features[['corp_books']])
                        cb_cols = cb_enc.get_feature_names_out(['corp_books'])

                        df_pms = pd.DataFrame(pms_encoded, columns=pms_cols, index=client_features.index)
                        df_cb  = pd.DataFrame(cb_encoded,  columns=cb_cols,  index=client_features.index)

                        feat_t0 = COLS_T0_NUM                                          # MRR only
                        feat_t1 = COLS_T1_NUM + list(pms_cols)                         # MRR + PMS
                        feat_t2 = COLS_T2_NUM + list(pms_cols)                         # MRR + PMS + res
                        feat_t3 = COLS_T3_NUM + list(pms_cols)                         # MRR + PMS + commercial
                        feat_t4 = COLS_T4_NUM + list(pms_cols) + list(cb_cols)         # Full

                        # ── 2. TRAIN MODELS PER TASK ──────────────────────────────
                        ideal_proc_col = [c for c in df_vol.columns if 'ideal_proc' in c]
                        models = {}
                        unique_tasks = df_vol['task_name'].unique()

                        for task in unique_tasks:
                            df_task = df_vol[df_vol['task_name'] == task]
                            train_data = (
                                client_features.join(df_pms).join(df_cb)
                                .join(df_task.groupby('client_name')[vol_target].sum())
                                .fillna(0)
                            )
                            if len(train_data) <= 3:
                                continue

                            p_aht_col = [c for c in df_task.columns if 'proc_aht' in c or ('final' in c and 'proc' in c)]
                            r_aht_col = [c for c in df_task.columns if 'rev_aht'  in c or ('final' in c and 'rev'  in c)]

                            if ideal_proc_col and not df_task[ideal_proc_col[0]].dropna().empty:
                                proc_role = df_task[ideal_proc_col[0]].mode().iloc[0]
                            else:
                                proc_role = 'Accountant I'

                            models[task] = {
                                'model_t0': RandomForestRegressor(100, random_state=42).fit(train_data[feat_t0], train_data[vol_target]),
                                'model_t1': RandomForestRegressor(100, random_state=42).fit(train_data[feat_t1], train_data[vol_target]),
                                'model_t2': RandomForestRegressor(100, random_state=42).fit(train_data[feat_t2], train_data[vol_target]),
                                'model_t3': RandomForestRegressor(100, random_state=42).fit(train_data[feat_t3], train_data[vol_target]),
                                'model_t4': RandomForestRegressor(100, random_state=42).fit(train_data[feat_t4], train_data[vol_target]),
                                'proc_aht':  df_task[p_aht_col[0]].mean() if p_aht_col else 15.0,
                                'rev_aht':   df_task[r_aht_col[0]].mean() if r_aht_col else 5.0,
                                'proc_role': str(proc_role).strip(),
                                'rev_role':  _reviewer_role(proc_role),
                            }

                        if not models:
                            st.error("No tasks had enough training data (need > 3 clients per task).")
                            st.stop()

                        st.info(f"✅ Trained {len(models)} task models from {len(client_features)} existing clients.")

                        # ── 3. LOAD & PREPARE NEW CLIENTS ─────────────────────────
                        if _use_manual:
                            _m = st.session_state[f"{pfx}_ai_manual_clients"].copy()
                            df_new = pd.DataFrame({
                                'company_name':          _m['Company Name'].fillna('Client'),
                                'pod':                   _m['POD'].fillna('') if 'POD' in _m.columns else '',
                                'go_live_date':          _m['Go Live Date'].fillna('') if 'Go Live Date' in _m.columns else '',
                                'mrr':                   pd.to_numeric(_m['MRR ($)'], errors='coerce').fillna(0),
                                'pms':                   _m['PMS'].fillna('Unknown') if 'PMS' in _m.columns else 'Unknown',
                                'res_doors':             pd.to_numeric(_m.get('Res Doors', 0), errors='coerce').fillna(0),
                                'res_prop':              pd.to_numeric(_m.get('Res Properties', 0), errors='coerce').fillna(0),
                                'commercial_doors':      pd.to_numeric(_m.get('Comm Doors', 0), errors='coerce').fillna(0),
                                'commercial_properties': pd.to_numeric(_m.get('Comm Properties', 0), errors='coerce').fillna(0),
                                'sqft_commercial':       pd.to_numeric(_m.get('SQFT Commercial', 0), errors='coerce').fillna(0),
                                'corp_books':            _m.get('Corp Books', pd.Series(['Unknown']*len(_m))).fillna('Unknown'),
                            })
                            st.info(f"Using {len(df_new)} manually entered clients.")
                        elif _use_queued:
                            df_new = _queued_nc.copy()
                            if 'pod' not in df_new.columns:
                                df_new['pod'] = ''
                            st.info(f"Using {len(df_new)} queued clients.")
                        else:
                            df_new = _clean_cols(pd.read_excel(_ai_nc_file, sheet_name='New Clients'))

                        df_new.rename(columns={
                            'original_cmrr':            'mrr',   # HubSpot export
                            'mrr_':                     'mrr',   # _clean_cols strips MRR ($) → mrr_
                            'mrr__':                    'mrr',   # edge case double-underscore
                            'recent_residential_doors': 'res_doors',
                            'recent_commercial_sqft':   'sqft_commercial',
                        }, inplace=True)

                        default_gl = (pd.Timestamp.today() + pd.DateOffset(days=30)).strftime('%Y-%m-%d')
                        if 'go_live_date' not in df_new.columns:
                            df_new['go_live_date'] = default_gl
                        else:
                            df_new['go_live_date'] = (
                                pd.to_datetime(df_new['go_live_date'], errors='coerce')
                                .dt.strftime('%Y-%m-%d').fillna(default_gl)
                            )
                        if 'pod' not in df_new.columns:
                            df_new['pod'] = ''

                        for col in ALL_NUM_COLS:
                            if col not in df_new.columns: df_new[col] = 0.0
                            df_new[col] = pd.to_numeric(df_new[col], errors='coerce').fillna(0)
                        for col in ALL_CAT_COLS:
                            if col not in df_new.columns: df_new[col] = 'Unknown'
                            df_new[col] = df_new[col].astype(str).replace(['nan','None',''], 'Unknown').fillna('Unknown')

                        new_pms    = pd.DataFrame(pms_enc.transform(df_new[['pms']]),       columns=pms_cols, index=df_new.index)
                        new_cb     = pd.DataFrame(cb_enc.transform(df_new[['corp_books']]),  columns=cb_cols,  index=df_new.index)
                        df_new_enc = df_new.join(new_pms).join(new_cb)

                        # ── 4. PREDICT ─────────────────────────────────────────────
                        hrs_fte_month  = st.session_state.calc_data['dict_hrs_per_fte'][_ai_month]
                        network_days_m = st.session_state.calc_data['dict_workable_days'][_ai_month]
                        vol_scale      = network_days_m / BASELINE_NETWORK_DAYS

                        rows = []
                        for idx, row in df_new.iterrows():
                            client_name = row.get('company_name', f'Client_{idx}')
                            go_live     = row['go_live_date']
                            mrr_val     = row.get('mrr', 0)
                            pod_val     = row.get('pod', '')

                            pms_val  = str(row.get('pms', 'Unknown')).strip()
                            has_pms  = pms_val.lower() not in ['unknown', '', 'nan', 'none']
                            corp_val = str(row.get('corp_books', '')).lower()
                            has_t4   = row.get('sqft_commercial', 0) > 0 or corp_val not in ['unknown', '0', '', 'nan', 'no']
                            has_t3   = row.get('commercial_properties', 0) > 0 or row.get('commercial_doors', 0) > 0
                            has_t2   = row.get('res_doors', 0) > 0 or row.get('res_prop', 0) > 0

                            if   has_t4 and has_pms:   tier, mkey, fcols = "Tier 4 (Full)",         'model_t4', feat_t4
                            elif has_t3 and has_pms:   tier, mkey, fcols = "Tier 3 (+Commercial)",  'model_t3', feat_t3
                            elif has_t2 and has_pms:   tier, mkey, fcols = "Tier 2 (+Residential)", 'model_t2', feat_t2
                            elif has_pms:               tier, mkey, fcols = "Tier 1 (MRR + PMS)",   'model_t1', feat_t1
                            else:                       tier, mkey, fcols = "Tier 0 (MRR only)",    'model_t0', feat_t0

                            feats = df_new_enc.loc[idx, fcols].values.reshape(1, -1)

                            _gl_parsed = pd.to_datetime(go_live, errors='coerce')
                            _mes_start = (today + relativedelta(months=_ai_month)).replace(day=1)
                            if pd.notna(_gl_parsed):
                                _m_diff = (_mes_start.year - _gl_parsed.year) * 12 + (_mes_start.month - _gl_parsed.month)
                                _gl_eom_p = (_gl_parsed + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).date()
                                _wd_m0_p  = int(np.busday_count(str(_gl_parsed.date()), str(_gl_eom_p)))
                                _sm0_p    = _wd_m0_p < 15
                                if   _m_diff == 0: _lc = 1.17
                                elif _m_diff == 1: _lc = 1.17 if _sm0_p else 1.03
                                elif _m_diff == 2: _lc = 1.03 if _sm0_p else 1.02
                                elif _m_diff == 3: _lc = 1.02 if _sm0_p else 1.0
                                else:              _lc = 1.0
                            else:
                                _lc = 1.17

                            for task, md in models.items():
                                pred_vol = md[mkey].predict(feats)[0] * vol_scale
                                if pred_vol <= 0.1:
                                    continue

                                p_hrs = (pred_vol * md['proc_aht'] * _lc) / 60
                                r_hrs = (pred_vol * md['rev_aht']  * _lc) / 60

                                t_parts  = str(task).split(" - ", 1) if " - " in str(task) else [str(task), ""]
                                v_type, v_subtype = t_parts[0].strip(), t_parts[1].strip()

                                util_p = utilization_map.get(md['proc_role'], util_acc1)
                                util_r = utilization_map.get(md['rev_role'],  util_sr)

                                full_p_hrs = p_hrs * (1 + (1 - util_p) + absenteeism + attrition)
                                full_r_hrs = r_hrs * (1 + (1 - util_r) + absenteeism + attrition)

                                hourly_p = cost_map.get(md['proc_role'], cost_acc1) / hrs_fte_month if hrs_fte_month > 0 else 0
                                hourly_r = cost_map.get(md['rev_role'],  cost_sr)   / hrs_fte_month if hrs_fte_month > 0 else 0

                                rows.append({
                                    '_client':     client_name,
                                    '_pod':        pod_val,
                                    '_go_live':    go_live,
                                    '_mrr':        mrr_val,
                                    '_tier':       tier,
                                    '_task':       task,
                                    '_type':       v_type,
                                    '_subtype':    v_subtype,
                                    '_proc_role':  md['proc_role'],
                                    '_rev_role':   md['rev_role'],
                                    '_pred_vol':   pred_vol,
                                    '_proc_aht':   md['proc_aht'],
                                    '_rev_aht':    md['rev_aht'],
                                    '_prod_p_hrs': p_hrs,
                                    '_prod_r_hrs': r_hrs,
                                    '_full_p_hrs': full_p_hrs,
                                    '_full_r_hrs': full_r_hrs,
                                    '_full_cost_p': full_p_hrs * hourly_p,
                                    '_full_cost_r': full_r_hrs * hourly_r,
                                })

                        if not rows:
                            st.error("All predicted volumes were 0.")
                            st.stop()

                        df_pred = pd.DataFrame(rows)

                        # ── 5. APPLY 45–55% MARGIN BAND (AHT scaled to nearest band edge) ──
                        client_costs = df_pred.groupby('_client').agg(
                            total_full_cost=('_full_cost_p', 'sum'),
                            total_full_cost_r=('_full_cost_r', 'sum'),
                            mrr=('_mrr', 'first')
                        )
                        client_costs['total_cost'] = client_costs['total_full_cost'] + client_costs['total_full_cost_r']

                        for c_name, cdata in client_costs.iterrows():
                            c_mrr, m_cost = cdata['mrr'], cdata['total_cost']
                            if c_mrr <= 0 or m_cost <= 0:
                                continue
                            # Band: 45–55% del MRR. Si cost cae fuera, escala AHT al borde más cercano del band.
                            max_t, min_t = c_mrr * 0.55, c_mrr * 0.45   # cost capped at 45–55% of MRR
                            adj = 1.0
                            if m_cost > max_t: adj = max_t / m_cost      # scale DOWN if > 55%
                            elif m_cost < min_t: adj = min_t / m_cost    # scale UP   if < 45%
                            if adj != 1.0:
                                mask = df_pred['_client'] == c_name
                                for col in ['_proc_aht', '_rev_aht']:
                                    df_pred.loc[mask, col] *= adj
                                df_pred.loc[mask, '_prod_p_hrs'] = (df_pred.loc[mask, '_pred_vol'] * df_pred.loc[mask, '_proc_aht']) / 60
                                df_pred.loc[mask, '_prod_r_hrs'] = (df_pred.loc[mask, '_pred_vol'] * df_pred.loc[mask, '_rev_aht'])  / 60
                                util_p_vals = df_pred.loc[mask, '_proc_role'].map(lambda r: utilization_map.get(r, util_acc1))
                                util_r_vals = df_pred.loc[mask, '_rev_role'].map(lambda r: utilization_map.get(r, util_sr))
                                shrink_p = util_p_vals.map(lambda u: 1 + (1 - u) + absenteeism + attrition)
                                shrink_r = util_r_vals.map(lambda u: 1 + (1 - u) + absenteeism + attrition)
                                df_pred.loc[mask, '_full_p_hrs'] = df_pred.loc[mask, '_prod_p_hrs'] * shrink_p.values
                                df_pred.loc[mask, '_full_r_hrs'] = df_pred.loc[mask, '_prod_r_hrs'] * shrink_r.values
                                hp = df_pred.loc[mask, '_proc_role'].map(lambda r: cost_map.get(r, cost_acc1) / hrs_fte_month if hrs_fte_month > 0 else 0)
                                hr = df_pred.loc[mask, '_rev_role'].map(lambda r: cost_map.get(r, cost_sr) / hrs_fte_month if hrs_fte_month > 0 else 0)
                                df_pred.loc[mask, '_full_cost_p'] = df_pred.loc[mask, '_full_p_hrs'] * hp.values
                                df_pred.loc[mask, '_full_cost_r'] = df_pred.loc[mask, '_full_r_hrs'] * hr.values

                        # ── 6. BUILD RESULT TABLES ─────────────────────────────────
                        df_pred['_prod_hrs_total'] = df_pred['_prod_p_hrs'] + df_pred['_prod_r_hrs']
                        df_pred['_full_hrs_total'] = df_pred['_full_p_hrs'] + df_pred['_full_r_hrs']
                        df_pred['_full_cost']      = df_pred['_full_cost_p'] + df_pred['_full_cost_r']
                        df_pred['_proc_fte']       = df_pred['_full_p_hrs'] / hrs_fte_month if hrs_fte_month > 0 else 0
                        df_pred['_rev_fte']        = df_pred['_full_r_hrs'] / hrs_fte_month if hrs_fte_month > 0 else 0
                        df_pred['_total_fte']      = df_pred['_proc_fte'] + df_pred['_rev_fte']

                        summary = df_pred.groupby(['_client', '_pod', '_go_live', '_mrr', '_tier']).agg(
                            Productive_Hours       = ('_prod_hrs_total', 'sum'),
                            Full_Hours_w_Shrinkage = ('_full_hrs_total', 'sum'),
                            FTEs_Required          = ('_total_fte',      'sum'),
                            Full_Cost              = ('_full_cost',       'sum'),
                        ).reset_index()
                        summary['Cost_vs_MRR_%'] = np.where(
                            summary['_mrr'] > 0,
                            (summary['Full_Cost'] / summary['_mrr'] * 100).round(2), 0
                        )
                        summary = summary.rename(columns={
                            '_client': 'Client', '_pod': 'POD', '_go_live': 'Go Live',
                            '_mrr': 'MRR ($)', '_tier': 'Prediction Tier',
                        })
                        for c in ['Productive_Hours','Full_Hours_w_Shrinkage']:
                            summary[c] = summary[c].round(2)
                        summary['FTEs_Required'] = summary['FTEs_Required'].round(3)
                        summary['Full_Cost']     = summary['Full_Cost'].round(2)

                        # ── FTE per role per client ───────────────────────────────
                        _fte_long = pd.concat([
                            df_pred[['_client', '_proc_role', '_proc_fte']].rename(
                                columns={'_proc_role': '_role', '_proc_fte': '_fte'}),
                            df_pred[['_client', '_rev_role', '_rev_fte']].rename(
                                columns={'_rev_role': '_role', '_rev_fte': '_fte'}),
                        ], ignore_index=True)
                        _fte_pivot = (
                            _fte_long.groupby(['_client', '_role'])['_fte']
                            .sum().unstack(fill_value=0.0).reset_index()
                        )
                        _fte_pivot.columns.name = None
                        for _r in roles_permitidos:
                            if _r not in _fte_pivot.columns:
                                _fte_pivot[_r] = 0.0
                        _fte_pivot = _fte_pivot.rename(
                            columns={'_client': 'Client',
                                     **{_r: f'{_r} FTEs' for _r in roles_permitidos}}
                        )[['Client'] + [f'{_r} FTEs' for _r in roles_permitidos]]
                        for _c in [f'{_r} FTEs' for _r in roles_permitidos]:
                            _fte_pivot[_c] = _fte_pivot[_c].round(3)
                        summary = summary.merge(_fte_pivot, on='Client', how='left')

                        detail = df_pred[[
                            '_client', '_pod', '_type', '_subtype', '_proc_role', '_rev_role',
                            '_pred_vol', '_proc_aht', '_rev_aht',
                            '_prod_p_hrs', '_prod_r_hrs', '_prod_hrs_total',
                            '_full_p_hrs', '_full_r_hrs', '_full_hrs_total',
                            '_proc_fte', '_rev_fte', '_total_fte', '_full_cost',
                        ]].copy()
                        detail.columns = [
                            'Client', 'POD', 'Type', 'Subtype', 'Proc Role', 'Rev Role',
                            'Predicted Vol', 'Proc AHT (min)', 'Rev AHT (min)',
                            'Prod. Proc Hrs', 'Prod. Rev Hrs', 'Prod. Total Hrs',
                            'Full Proc Hrs', 'Full Rev Hrs', 'Full Total Hrs',
                            'Proc FTEs', 'Rev FTEs', 'Total FTEs', 'Full Cost ($)',
                        ]
                        for c in ['Predicted Vol','Proc AHT (min)','Rev AHT (min)',
                                  'Prod. Proc Hrs','Prod. Rev Hrs','Prod. Total Hrs',
                                  'Full Proc Hrs','Full Rev Hrs','Full Total Hrs']:
                            detail[c] = detail[c].round(2)
                        for c in ['Proc FTEs','Rev FTEs','Total FTEs']:
                            detail[c] = detail[c].round(3)
                        detail['Full Cost ($)'] = detail['Full Cost ($)'].round(2)

                        st.session_state[f"{pfx}_ai_results"] = {
                            'summary': summary, 'detail': detail,
                            'df_pred': df_pred, 'month_idx': _ai_month,
                            'hrs_fte_month': hrs_fte_month
                        }
                        st.success(f"✅ Predictions for **{summary['Client'].nunique()}** clients across **{len(detail)}** task rows.")

                    except Exception as e:
                        import traceback
                        st.error(f"❌ Error: {e}")
                        st.code(traceback.format_exc())

        # ── DISPLAY RESULTS ────────────────────────────────────────────────
        if f"{pfx}_ai_results" in st.session_state:
            _s4r = st.session_state[f"{pfx}_ai_results"]
            ai_sum = _s4r['summary']
            ai_det = _s4r['detail']
            _mi_r  = _s4r['month_idx']
            _hfm   = _s4r['hrs_fte_month']
            _dfp   = _s4r['df_pred']

            _money = lambda lbl: st.column_config.NumberColumn(lbl, format="$%.2f")
            _pct   = lambda lbl: st.column_config.NumberColumn(lbl, format="%.2f%%")

            t_ai_s, t_ai_d = st.tabs(["📋 Client Summary", "🔍 Task Detail"])
            with t_ai_s:
                st.write(f"### New Client Projections — {meses_proyeccion[_mi_r]}")
                _role_fte_cfg = {f'{_r} FTEs': st.column_config.NumberColumn(f'{_r} FTEs', format="%.3f")
                                 for _r in roles_permitidos}
                st.dataframe(ai_sum, use_container_width=True,
                             column_config={"MRR ($)": _money("MRR ($)"), "Full_Cost": _money("Full Cost ($)"),
                                            "Cost_vs_MRR_%": _pct("Cost vs MRR (%)"),
                                            **_role_fte_cfg})
            with t_ai_d:
                st.write("### Task-Level Breakdown")
                st.dataframe(ai_det, use_container_width=True,
                             column_config={"Full Cost ($)": _money("Full Cost ($)")})

            # Download
            _ai_dl_buf = BytesIO()
            with pd.ExcelWriter(_ai_dl_buf, engine='openpyxl') as _ai_xw:
                ai_sum.to_excel(_ai_xw, sheet_name='AI_Client_Summary', index=False)
                ai_det.to_excel(_ai_xw, sheet_name='AI_Task_Detail', index=False)
            st.download_button(
                "📥 Download AI Prediction",
                _ai_dl_buf.getvalue(),
                file_name=f"AI_NewClients_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"{pfx}_ai_dl"
            )

            # ── Add to Baseline (early section — before Step 2) ────────────────
            if add_to_baseline:
                _render_ie_comparison(ai_pred=_dfp, key_sfx='_ai')
                st.divider()
                st.markdown("**Add new clients to the capacity baseline:**")
                st.caption(
                    "Injects the predicted clients into the raw data, then clears the cascade "
                    "so Step 3 re-runs with them included. Their hours will appear under "
                    "**(+) New Customer Hours** at their Go Live month."
                )
                if st.button("📥 Add to Baseline & Re-run Step 3", type="primary", key=f"{pfx}_ai_add_baseline"):
                    # ── Build property/PMS lookup from manual entry table ──────────
                    _manual_tbl = st.session_state.get(f"{pfx}_ai_manual_clients", pd.DataFrame())
                    _prop_map = {}
                    if not _manual_tbl.empty:
                        for _, _mr in _manual_tbl.iterrows():
                            _cn_key = str(_mr.get('Company Name', '')).lower().strip()
                            _prop_map[_cn_key] = {
                                'Res Prop':              float(_mr.get('Res Properties', 0) or 0),
                                'Commercial Properties': float(_mr.get('Comm Properties', 0) or 0),
                                'Res doors':             float(_mr.get('Res Doors', 0) or 0),
                                'Commercial Doors':      float(_mr.get('Comm Doors', 0) or 0),
                                'PMS':                   str(_mr.get('PMS', '') or ''),
                            }

                    # ── Build synthetic df_clean rows from df_pred ─────────────────
                    # Build Sr. Accountant lookup from existing df_clean BEFORE replacing rows
                    _existing_clean  = st.session_state.df_clean
                    _sr_lookup = {}
                    if 'Sr. Accountant' in _existing_clean.columns and 'client_name' in _existing_clean.columns:
                        _sr_lookup = (
                            _existing_clean.dropna(subset=['client_name'])
                            .groupby(_existing_clean['client_name'].str.lower().str.strip())['Sr. Accountant']
                            .first().to_dict()
                        )

                    _synth_rows = []
                    for _, _rp in _dfp.iterrows():
                        _cn    = str(_rp.get('_client', '')).strip()
                        _props = _prop_map.get(_cn.lower(), {})
                        # Carry Sr. Accountant from the existing rows being replaced (if any)
                        _sr_val = _sr_lookup.get(_cn.lower().strip(), '')
                        _pod_synth = str(_rp.get('_pod', '') or '').strip()
                        if _pod_synth.lower() in ('nan', 'none', ''): _pod_synth = ''
                        _synth_rows.append({
                            'client_name':                    _cn,
                            'POD':                            _pod_synth,
                            'Go Live':                        pd.to_datetime(_rp.get('_go_live'), errors='coerce'),
                            'Final Service Date':             pd.NaT,
                            'MRR':                            float(_rp.get('_mrr', 0) or 0),
                            'type':                           str(_rp.get('_type', '') or ''),
                            'subtype':                        str(_rp.get('_subtype', '') or ''),
                            'Closed tickets with Proc time':  float(_rp.get('_pred_vol', 0) or 0),
                            'Closed tickets with rev time':   float(_rp.get('_pred_vol', 0) or 0),
                            '>>> FINAL Capacity Proc AHT':    float(_rp.get('_proc_aht', 0) or 0),
                            '>>> FINAL Capacity Rev AHT':     float(_rp.get('_rev_aht', 0) or 0),
                            'Ideal Proc':                     str(_rp.get('_proc_role', 'Accountant I') or 'Accountant I'),
                            'Ideal Rev':                      str(_rp.get('_rev_role',  'Sr. Accountant') or 'Sr. Accountant'),
                            'Sr. Accountant':                 _sr_val,
                            'status':                         'client',
                            'PMS':                            _props.get('PMS', ''),
                            'Res Prop':                       _props.get('Res Prop', 0),
                            'Commercial Properties':          _props.get('Commercial Properties', 0),
                            'Res doors':                      _props.get('Res doors', 0),
                            'Commercial Doors':               _props.get('Commercial Doors', 0),
                        })
                    _synth_df = pd.DataFrame(_synth_rows)
                    _new_names_lower = set(_synth_df['client_name'].str.lower().str.strip())

                    # ── Merge into df_clean (replace any previous prediction for same clients)
                    _clean_ex = st.session_state.df_clean.copy()
                    _keep     = ~_clean_ex['client_name'].astype(str).str.lower().str.strip().isin(_new_names_lower)
                    st.session_state.df_clean = pd.concat([_clean_ex[_keep], _synth_df], ignore_index=True)

                    # ── Update df_clients_unique for MRR waterfall tracking ─────────
                    _duc = st.session_state.get('df_clients_unique', pd.DataFrame())
                    if not _duc.empty and 'client_name' in _duc.columns:
                        _duc_keep = _duc[~_duc['client_name'].astype(str).str.lower().str.strip().isin(_new_names_lower)]
                        _new_duc  = _synth_df.groupby('client_name', as_index=False).agg(
                            MRR=('MRR', 'first'), POD=('POD', 'first'),
                        )
                        if 'Go Live' in _synth_df.columns:
                            _new_duc['Go Live'] = _synth_df.groupby('client_name')['Go Live'].first().values
                        _new_duc['Final Service Date'] = pd.NaT
                        st.session_state.df_clients_unique = pd.concat([_duc_keep, _new_duc], ignore_index=True)
                    _build_client_master_map()   # re-sync maps after AI prediction adds new clients

                    # ── For replacement clients: purge stale df_resumen_base entries ──
                    # _ob_replace_set contains names of clients the user flagged as "replace
                    # existing data".  Their old Step-1 Base Hours must be removed so the
                    # cascade picks up only the new AI-predicted Post-Auto Hours.
                    _ob_rep_set = st.session_state.get('_ob_replace_set', set())
                    _replaced_lower = (
                        _ob_rep_set & {c.lower().strip() for c in _synth_df['client_name']}
                        if _ob_rep_set else set()
                    )
                    if _replaced_lower and 'calc_data' in st.session_state:
                        # Purge replaced clients from ALL three base keys so the cascade
                        # (which now reads df_resumen_base_ideal or df_resumen_base_real)
                        # doesn't carry stale hours for clients being replaced by AI projection.
                        for _rb_key in ('df_resumen_base', 'df_resumen_base_ideal', 'df_resumen_base_real'):
                            _rb = st.session_state.calc_data.get(_rb_key, pd.DataFrame())
                            if not _rb.empty and 'Client' in _rb.columns:
                                _rb_mask = ~_rb['Client'].astype(str).str.lower().str.strip().isin(_replaced_lower)
                                st.session_state.calc_data[_rb_key] = _rb[_rb_mask].copy()

                    # ── Clear final_dashboards and auto-trigger cascade (Step 3) ──────
                    if 'final_dashboards' in st.session_state:
                        del st.session_state['final_dashboards']
                    # Flag Step 3 to auto-run the cascade on next render
                    st.session_state['_auto_run_cascade'] = True
                    # Done with replace set — clear it so the panel resets
                    st.session_state['_ob_replace_set'] = set()

                    _n_added    = _synth_df['client_name'].nunique()
                    _n_replaced = len(_replaced_lower)
                    _n_new      = _n_added - _n_replaced
                    _msg_parts  = []
                    if _n_replaced:
                        _msg_parts.append(f"**{_n_replaced}** client(s) replaced with AI projection")
                    if _n_new:
                        _msg_parts.append(f"**{_n_new}** new client(s) added")
                    st.success(
                        f"✅ {' · '.join(_msg_parts) if _msg_parts else f'{_n_added} client(s) updated'}. "
                        "Re-running cascade automatically…"
                    )
                    st.rerun()

            # ── Apply to Scenario (Step 4 only) ────────────────────────────────
            if add_to_scenario:
                if st.session_state.get(f'{pfx}_ai_mode', _ai_mode) == "➕ Add to Step 4 Scenario":
                    st.divider()
                    st.markdown("**Apply predicted hours to Step 4 scenario:**")
                    st.caption(
                        f"This will add the predicted productive hours per role to the "
                        f"**M{_mi_r+1}** column of the Hours Adjustments table (confirmed = True). "
                        f"Existing values are added to, not replaced."
                    )
                    if st.button("✅ Apply to Scenario", type="primary", key=f"{pfx}_ai_apply"):
                        # ── 1. Hours per role ──────────────────────────────────────
                        _role_map = {r: 0.0 for r in roles_permitidos}
                        for _, _row_p in _dfp.iterrows():
                            _pr = str(_row_p.get('_proc_role', '')).strip()
                            _rr = str(_row_p.get('_rev_role',  '')).strip()
                            _ph = float(_row_p.get('_prod_p_hrs', 0) or 0)
                            _rh = float(_row_p.get('_prod_r_hrs', 0) or 0)
                            if _pr in _role_map: _role_map[_pr] += _ph
                            if _rr in _role_map: _role_map[_rr] += _rh

                        _mc_apply = _s4v2_mc[_mi_r] if _mi_r < len(_s4v2_mc) else _s4v2_mc[-1]
                        _hrs_df = st.session_state.s4v2_hrs_role_df.copy()
                        if "Confirmed" not in _hrs_df.columns:
                            _hrs_df.insert(0, "Confirmed", False)
                        for _rl, _hrs_v in _role_map.items():
                            if _hrs_v > 0:
                                _mask = _hrs_df["Role"] == _rl
                                if _mask.any():
                                    _hrs_df.loc[_mask, _mc_apply] = float(_hrs_df.loc[_mask, _mc_apply].values[0] or 0) + _hrs_v
                                    _hrs_df.loc[_mask, "Confirmed"] = True
                        st.session_state.s4v2_hrs_role_df = _hrs_df

                        # ── 2. MRR from new clients → New MRR adjustment row ───────
                        _total_new_mrr = float(
                            _dfp.groupby('_client')['_mrr'].first().sum()
                        ) if '_mrr' in _dfp.columns else 0.0
                        if _total_new_mrr > 0:
                            _mrr_df = st.session_state.s4v2_mrr_adj_df.copy()
                            if "Confirmed" not in _mrr_df.columns:
                                _mrr_df.insert(0, "Confirmed", False)
                            _new_mrr_mask = _mrr_df["Adjustment"] == "⊕ New MRR"
                            if _new_mrr_mask.any() and _mc_apply in _mrr_df.columns:
                                _mrr_df.loc[_new_mrr_mask, _mc_apply] = (
                                    float(_mrr_df.loc[_new_mrr_mask, _mc_apply].values[0] or 0)
                                    + _total_new_mrr
                                )
                                _mrr_df.loc[_new_mrr_mask, "Confirmed"] = True
                            st.session_state.s4v2_mrr_adj_df = _mrr_df

                        # Clear data-editor key so it re-reads the updated session state
                        # on the next full-page render (otherwise the editor's cached
                        # edits would silently overwrite the programmatic changes).
                        for _ek in ('s4v2_hrs_ed', 's4v2_mrr_ed'):
                            if _ek in st.session_state:
                                del st.session_state[_ek]
                        st.success(
                            f"✅ Predicted hours added to M{_mi_r+1} in Hours Adjustments"
                            + (f" and ${_total_new_mrr:,.0f} added to New MRR." if _total_new_mrr > 0 else ".")
                            + " Scroll to Step 4 to review."
                        )
                        st.rerun()  # full-page rerun so _s4v2_fragment also updates

    return _ai_frag


# ==========================================
# TAB: NEW CLIENT PREDICTION (Quick Access)

def _norm_name(s):
    """Normalize a person name for loose matching: lowercase, strip, remove accents."""
    import unicodedata
    s = str(s).strip().lower()
    s = unicodedata.normalize('NFKD', s)
    return ''.join(c for c in s if not unicodedata.combining(c))

def _reviewer_role(proc_role):
    lookup = {k.lower(): v for k, v in ROLE_HIERARCHY.items()}
    return lookup.get(str(proc_role).strip().lower(), 'Sr. Accountant')

# ==========================================
# PIPELINE HELPER FUNCTIONS
# ==========================================

_KNOWN_ROLES = set(ROLE_HIERARCHY.keys())

def _detect_file_type(uploaded_file):
    """Auto-detect which pipeline stage a file belongs to."""
    fname = uploaded_file.name.lower()
    # By filename pattern
    if any(x in fname for x in ['hubspot', 'crm-export', 'crm_export', 'capacity-client', 'capacity_client']):
        return 'hubspot'
    if any(x in fname for x in ['ideal pair', 'ideal_pair', 'idealpair']):
        return 'ideal_pairs'
    if any(x in fname for x in ['door count', 'door_count', 'doorcount']):
        return 'door_count'
    # By sheet/column content
    try:
        uploaded_file.seek(0)
        xl = pd.ExcelFile(uploaded_file)
        uploaded_file.seek(0)
        for sheet in xl.sheet_names[:3]:
            try:
                df_peek = xl.parse(sheet, nrows=3)
                cols_lower = ' '.join(str(c).lower() for c in df_peek.columns)
                if 'last billed mrr' in cols_lower or 'original cmrr' in cols_lower:
                    return 'hubspot'
                if 'sub-process' in cols_lower and 'processor' in cols_lower and 'qa' in cols_lower:
                    return 'ideal_pairs'
                if 'residential doors' in cols_lower or 'commercial doors' in cols_lower:
                    return 'door_count'
                if 'closed tickets with proc time' in cols_lower or 'final capacity proc aht' in cols_lower:
                    return 'volume_aht'
            except Exception:
                continue
    except Exception:
        pass
    return 'unknown'


def _r2(df):
    """Display-only: floats rounded to 2 decimals; rows whose label is a dollar metric
    ('($)' in the label, or the MRR Forecast header) shown as $1,234.56.
    The underlying frames keep full precision for Excel export."""
    def _is_money(label):
        lab = str(label).lstrip('━▶= ').strip()
        return '($)' in lab or lab == 'MRR Forecast'
    try:
        out = df.copy().astype(object)
        for idx in out.index:
            money = _is_money(idx)
            out.loc[idx] = [
                (f"${v:,.2f}" if money else round(v, 2)) if isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool) else v
                for v in out.loc[idx]
            ]
        return out
    except Exception:
        return df


def _clean_record_id(series):
    """
    Normalize a Record ID column to clean digit strings.
    Handles: int64, float64 (e.g. 18937637995.0), scientific notation strings,
    and IDs >15 digits without float64 precision loss.
    """
    import re as _re
    _SCI = _re.compile(r'^-?\d+(\.\d+)?[eE][+\-]?\d+$')
    def _rid_str(v):
        if v is None:
            return ''
        s = str(v).strip()
        if s.lower() in ('nan', 'none', '', 'nat'):
            return ''
        # Already a clean integer string (most common path)
        if s.isdigit():
            return s
        # Float with .0 suffix — strip without float conversion to preserve precision
        if _re.fullmatch(r'\d+\.0+', s):
            return s.split('.')[0]
        # Scientific notation — convert via int(float()) which is exact for <2^53
        if _SCI.match(s):
            try:
                return str(int(float(s)))
            except (ValueError, OverflowError):
                return s
        # Pandas int64/float64 native value passed as Python int or float
        try:
            if isinstance(v, float):
                if v != v:  # NaN check without pd.isna import
                    return ''
                return str(int(v))
            if isinstance(v, int):
                return str(v)
        except (ValueError, OverflowError):
            pass
        return s if s else ''
    return series.apply(_rid_str)


def _load_volume_aht(uploaded_file, log):
    """Load the Volume & AHT source file."""
    uploaded_file.seek(0)
    # Cache raw bytes so the export can re-read srs/dc sheets if session state is stale
    try:
        st.session_state['_vol_file_bytes'] = uploaded_file.read()
        uploaded_file.seek(0)
    except Exception:
        pass
    xl = pd.ExcelFile(uploaded_file)
    sheet = 'Query result' if 'Query result' in xl.sheet_names else xl.sheet_names[0]
    log(f"  Reading sheet '{sheet}' from {uploaded_file.name}")
    uploaded_file.seek(0)
    df = xl.parse(sheet)
    df.columns = df.columns.str.strip()

    # Fix duplicated 'Rev Role' columns (first one is actually Proc Role)
    new_cols = []
    seen = {}
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols

    # ── Capture Record ID (PK) from volume file ────────────────────────────
    _rid_candidates = [c for c in df.columns
                       if 'record' in str(c).lower() and 'id' in str(c).lower()]
    df['record_id'] = _clean_record_id(df[_rid_candidates[0]]) if _rid_candidates else ''

    if 'Proc Role' not in df.columns:
        if 'Rev Role' in df.columns:
            df = df.rename(columns={'Rev Role': 'Proc Role'})
        if 'Rev Role.1' in df.columns:
            df = df.rename(columns={'Rev Role.1': 'Rev Role'})

    log(f"  Loaded {len(df)} rows, {df['client_name'].nunique() if 'client_name' in df.columns else '?'} clients")

    # ── Read 'srs' sheet if present — authoritative client→Sr. mapping ────────
    # Columns expected: client, Email (sr email), Hubspot ID (= client record_id)
    # Emp Status: 'Active' | 'Attrition'   — only use Active Srs
    if 'srs' in xl.sheet_names:
        try:
            uploaded_file.seek(0)
            _srs = pd.read_excel(uploaded_file, sheet_name='srs')
            _srs.columns = _srs.columns.str.strip()
            # Normalize to lowercase column names for robust detection
            _srs_col = {str(c).lower().strip(): c for c in _srs.columns}

            _c_email  = _srs_col.get('email')
            _c_client = _srs_col.get('client')
            _c_status = _srs_col.get('emp status')
            _c_rid    = next((v for k, v in _srs_col.items()
                              if 'hubspot' in k and 'id' in k), None)

            # Allow srs sheet with only Email + Hubspot ID (no 'client' column):
            # in that case treat Hubspot ID as the client record_id directly.
            if _c_email and (_c_client or _c_rid):
                # Filter: only Active Srs (ignore Attrition rows)
                if _c_status:
                    _srs = _srs[_srs[_c_status].astype(str).str.strip().str.lower() != 'attrition']

                # ── Detect Client Status column (for churn exclusion) ──────────────────
                _c_cli_status = next(
                    (v for k, v in _srs_col.items() if 'client' in k and 'status' in k), None
                )

                # ── Build Sr. Ratios data from FULL (non-deduped) srs ────────────────
                # Rule 1: exclude clients whose Client Status contains 'churn' (case-insensitive)
                # Rule 2: shared clients (n Srs) → weight = 1/n so hours are never double-counted
                _srs_for_ratios = _srs.copy()
                if _c_cli_status:
                    _churn_mask = (
                        _srs_for_ratios[_c_cli_status]
                        .astype(str).str.lower().str.contains('churn', na=False)
                    )
                    _churn_excluded = int(_churn_mask.sum())
                    _srs_for_ratios = _srs_for_ratios[~_churn_mask]
                else:
                    _churn_excluded = 0

                # Build record_id → [sr_email, ...] — HubSpot ID is the ONLY key
                _cli_srs_map = {}   # {record_id → [sr_email, ...]}
                for _, _rr in _srs_for_ratios.iterrows():
                    _em_r = str(_rr.get(_c_email, '') or '').strip().lower()
                    if not _em_r or _em_r in ('nan', 'none', ''):
                        continue
                    if not _c_rid:
                        continue
                    _rid_r = _clean_record_id(pd.Series([_rr.get(_c_rid, '')])).iloc[0]
                    if not _rid_r:
                        continue
                    _cli_srs_map.setdefault(_rid_r, [])
                    if _em_r not in _cli_srs_map[_rid_r]:
                        _cli_srs_map[_rid_r].append(_em_r)

                # Share weights: 1 / max(n_srs, 1) — zero-div safe
                _sw_rid_map = {_ck: 1.0 / max(len(_el), 1) for _ck, _el in _cli_srs_map.items()}

                # Client count per Sr. directly from srs sheet (post churn filter)
                _srs_cli_cnt = {}
                for _ck, _emlist in _cli_srs_map.items():
                    for _em_c in _emlist:
                        _srs_cli_cnt[_em_c] = _srs_cli_cnt.get(_em_c, 0) + 1

                _n_shared = sum(1 for v in _cli_srs_map.values() if len(v) > 1)
                st.session_state['_srs_ratios_data'] = {
                    'cli_cnt_by_email':  _srs_cli_cnt,
                    'share_weight_rid':  _sw_rid_map,
                    'share_weight_name': {},   # name-based matching removed
                }
                log(f"  srs ratios: {len(_srs_cli_cnt)} Srs · "
                    f"{len(_cli_srs_map)} active clients "
                    f"({_churn_excluded} churn excluded, {_n_shared} shared)")

                # ── Deduped lookup for df['Sr. Accountant'] assignment ───────────────
                # Sole key: Hubspot ID (record_id). Name matching removed.
                _srs_dedup = _srs.drop_duplicates(subset=[_c_rid], keep='first') if _c_rid else _srs
                _srs_rid_map = {}
                for _, _sr_row in _srs_dedup.iterrows():
                    _sr_email = str(_sr_row.get(_c_email, '') or '').strip().lower()
                    if not _sr_email or _sr_email in ('nan', 'none', '') or not _c_rid:
                        continue
                    _sr_rid = _clean_record_id(pd.Series([_sr_row.get(_c_rid, '')])).iloc[0]
                    if _sr_rid:
                        _srs_rid_map[_sr_rid] = _sr_email

                st.session_state['_srs_rid_email_map'] = _srs_rid_map.copy()
                # Apply to df: HubSpot ID match only
                _df_rid_s = df['record_id'] if 'record_id' in df.columns else pd.Series('', index=df.index)
                _resolved = [_srs_rid_map.get(_rid_v) for _rid_v in _df_rid_s]

                _new_sr_series = pd.Series(_resolved, index=df.index)
                _updated = _new_sr_series.notna()
                if 'Sr. Accountant' not in df.columns:
                    df['Sr. Accountant'] = ''
                df.loc[_updated, 'Sr. Accountant'] = _new_sr_series[_updated]
                log(f"  srs sheet: updated Sr. Accountant for {_updated.sum()} rows "
                    f"(by HubSpot ID only — {len(_srs_rid_map)} mappings)")
            else:
                log("  srs sheet: missing 'Email' column (and no 'client'/'Hubspot ID') — skipped")
        except Exception as _srs_e:
            log(f"  srs sheet: could not read ({_srs_e}) — skipped")

    # ── Read dc sheet — HubSpot backup for Client_Mapping export ─────────────
    if 'dc' in xl.sheet_names:
        try:
            uploaded_file.seek(0)
            _dc_raw = pd.read_excel(uploaded_file, sheet_name='dc')
            _dc_raw.columns = _dc_raw.columns.astype(str).str.strip()
            st.session_state['_dc_sheet_raw'] = _dc_raw
            log(f"  dc sheet: {len(_dc_raw)} rows loaded")
        except Exception as _dc_e:
            log(f"  dc sheet: could not read ({_dc_e}) — skipped")

    # ── Cache raw srs sheet for Client_Mapping export ────────────────────────
    if 'srs' in xl.sheet_names:
        try:
            uploaded_file.seek(0)
            _srs_raw = pd.read_excel(uploaded_file, sheet_name='srs')
            _srs_raw.columns = _srs_raw.columns.astype(str).str.strip()
            st.session_state['_srs_sheet_raw'] = _srs_raw
        except Exception:
            pass

    return df


def _apply_ideal_pairs(df_vol, uploaded_file, log):
    """Merge Ideal Pairs into the volume dataframe."""
    uploaded_file.seek(0)
    df_ip = pd.read_excel(uploaded_file)
    df_ip.columns = df_ip.columns.str.strip()
    df_ip = df_ip.dropna(subset=['Process', 'Sub-process'])

    # Build lookup: (type_lower, subtype_lower) → (proc_role, rev_role)
    ideal_lookup = {}
    for _, row in df_ip.iterrows():
        proc_r = str(row.get('Processor', '')).strip()
        qa_r   = str(row.get('QA', '')).strip()
        if proc_r.lower() in ('nan', 'none', ''): continue
        if qa_r.lower()   in ('nan', 'none', ''): qa_r = ROLE_HIERARCHY.get(proc_r, 'Sr. Accountant')
        # Anything above Sr. Accountant is dynamically classified as 'Manager'
        # instead of being collapsed into Sr. Accountant — hours get
        # reassigned later (in the Ideal cascade) based on Ideal_Pairs/history.
        if proc_r not in _KNOWN_ROLES: proc_r = _classify_role(proc_r) or 'Sr. Accountant'
        if qa_r   not in _KNOWN_ROLES: qa_r   = _classify_role(qa_r) or 'Sr. Accountant'
        key = (str(row['Process']).strip().lower(), str(row['Sub-process']).strip().lower())
        ideal_lookup[key] = (proc_r, qa_r)

    log(f"  Ideal pairs loaded: {len(ideal_lookup)} task mappings")

    matched, fallback = 0, 0

    def _get_pair(row):
        nonlocal matched, fallback
        key = (str(row.get('type', '')).strip().lower(), str(row.get('subtype', '')).strip().lower())
        if key in ideal_lookup:
            matched += 1
            return ideal_lookup[key]
        # Fallback: use real Proc/Rev Role, normalize to hierarchy
        proc_r = str(row.get('Proc Role', 'Accountant I')).strip()
        rev_r  = str(row.get('Rev Role',  'Sr. Accountant')).strip()
        if proc_r not in _KNOWN_ROLES: proc_r = _classify_role(proc_r) or 'Sr. Accountant'
        if rev_r  not in _KNOWN_ROLES: rev_r  = _classify_role(rev_r) or 'Sr. Accountant'
        fallback += 1
        return (proc_r, rev_r)

    pairs = df_vol.apply(_get_pair, axis=1)
    df_vol['Ideal Proc'] = [p[0] for p in pairs]
    df_vol['Ideal Rev']  = [p[1] for p in pairs]
    log(f"  Ideal pairs matched: {matched} rows | Fallback to real roles: {fallback} rows")
    return df_vol


def _apply_door_count(df_vol, uploaded_file, log):
    """Merge door count data into the volume dataframe."""
    uploaded_file.seek(0)
    # Try header rows 0 and 1 — pick the one that has 'Client Name'
    for h in [1, 0, 2]:
        df_dc = pd.read_excel(uploaded_file, header=h)
        uploaded_file.seek(0)
        if 'Client Name' in df_dc.columns or any('client' in str(c).lower() for c in df_dc.columns):
            break

    # Normalize column names
    col_map = {}
    for c in df_dc.columns:
        cl = str(c).lower().strip()
        if 'client' in cl and 'name' in cl:      col_map[c] = 'client_name'
        elif 'res' in cl and 'door' in cl:        col_map[c] = 'Res doors'
        elif 'res' in cl and 'prop' in cl:        col_map[c] = 'Res Prop'
        elif 'commercial' in cl and 'prop' in cl: col_map[c] = 'Commercial Properties'
        elif 'commercial' in cl and 'door' in cl: col_map[c] = 'Commercial Doors'
        elif 'sqft' in cl or 'commercial' in cl and 'sqft' in cl: col_map[c] = 'SQFT Commercial'
        elif 'corp' in cl:                        col_map[c] = 'Corp Books'
        elif 'volume variation' in cl:            col_map[c] = 'Volume Variation %'
        elif 'status' in cl:                      col_map[c] = 'Status_dc'

    df_dc = df_dc.rename(columns=col_map)
    if 'client_name' not in df_dc.columns:
        log("  ⚠️  Could not identify Client Name column in door count file — skipping merge")
        return df_vol

    df_dc['client_name'] = df_dc['client_name'].astype(str).str.strip()
    dc_cols = ['client_name', 'Res doors', 'Res Prop', 'Commercial Properties',
               'Commercial Doors', 'SQFT Commercial', 'Corp Books', 'Volume Variation %']
    dc_cols = [c for c in dc_cols if c in df_dc.columns]
    df_dc = df_dc[dc_cols].drop_duplicates(subset=['client_name']).dropna(subset=['client_name'])
    df_dc = df_dc[df_dc['client_name'].str.lower() != 'nan']

    # Drop pre-existing door count cols from vol to avoid duplicates
    drop_these = [c for c in dc_cols if c in df_vol.columns and c != 'client_name']
    df_vol = df_vol.drop(columns=drop_these, errors='ignore')
    df_vol = df_vol.merge(df_dc, on='client_name', how='left')
    log(f"  Door count merged: {len(df_dc)} client records, {len(dc_cols)-1} fields")
    return df_vol


def _apply_hubspot(df_vol, uploaded_file, log, is_update=False):
    """
    Enrich vol dataframe with HubSpot data (MRR, Go Live, Final Service Date, PMS, POD).
    Also returns df_new_clients (onboarding/prospect clients not yet in vol).
    """
    uploaded_file.seek(0)
    xl = pd.ExcelFile(uploaded_file)
    uploaded_file.seek(0)
    df_hs = xl.parse(xl.sheet_names[0])
    df_hs.columns = df_hs.columns.str.strip()

    # Normalize company name
    if 'Company name' in df_hs.columns:
        df_hs = df_hs.rename(columns={'Company name': 'client_name'})
    elif 'company_name' in df_hs.columns:
        df_hs = df_hs.rename(columns={'company_name': 'client_name'})
    df_hs['client_name'] = df_hs['client_name'].astype(str).str.strip()

    # MRR: Last Billed MRR → fallback Original CMRR
    df_hs['_mrr_last'] = pd.to_numeric(df_hs.get('Last Billed MRR',    pd.Series(dtype=float)), errors='coerce')
    df_hs['_mrr_orig'] = pd.to_numeric(df_hs.get('Original CMRR',       pd.Series(dtype=float)), errors='coerce')
    df_hs['MRR']       = df_hs['_mrr_last'].fillna(df_hs['_mrr_orig'])

    # Go Live: Delivery Confirmed date → fallback Go Live Date
    df_hs['_gl_conf']  = pd.to_datetime(df_hs.get('Delivery Confirmed Go-Live Date', pd.Series(dtype=str)), errors='coerce')
    df_hs['_gl_raw']   = pd.to_datetime(df_hs.get('Go Live Date',                   pd.Series(dtype=str)), errors='coerce')
    df_hs['Go Live']   = df_hs['_gl_conf'].fillna(df_hs['_gl_raw'])

    # Onboarding clients with no Go Live → today + 30 days
    ls_col = next((c for c in df_hs.columns if 'lifecycle' in c.lower()), None)
    if ls_col:
        mask_onboard = df_hs['Go Live'].isna() & df_hs[ls_col].astype(str).str.lower().isin(
            ['customer', 'onboarding', 'subscriber'])
        df_hs.loc[mask_onboard, 'Go Live'] = pd.Timestamp.today() + pd.DateOffset(days=30)
        log(f"  Go Live defaulted to today+30 for {mask_onboard.sum()} onboarding client(s)")

    df_hs['Final Service Date'] = pd.to_datetime(df_hs.get('Final Service Date', pd.Series(dtype=str)), errors='coerce')

    pms_col = next((c for c in df_hs.columns if 'pms' in c.lower() or 'property management' in c.lower()), None)
    df_hs['PMS'] = df_hs[pms_col].astype(str).fillna('Unknown') if pms_col else 'Unknown'

    df_hs['_hs_pod'] = df_hs.get('POD', pd.Series('', index=df_hs.index)).fillna('').astype(str).str.strip()

    # Supplemental door data from HubSpot
    df_hs['_hs_res_doors'] = pd.to_numeric(df_hs.get('Recent - Residential Doors',  pd.Series(dtype=float)), errors='coerce')
    df_hs['_hs_sqft']      = pd.to_numeric(df_hs.get('Recent - Commercial SQFT',    pd.Series(dtype=float)), errors='coerce')

    # ── Build HubSpot merge tables ────────────────────────────────────────
    _hs_fields = ['MRR', 'Go Live', 'Final Service Date', 'PMS', '_hs_pod', '_hs_res_doors', '_hs_sqft']
    _hs_export_cols = ['client_name', 'record_id'] + _hs_fields
    _hs_export_cols = [c for c in _hs_export_cols if c in df_hs.columns]
    hs_all = df_hs[_hs_export_cols].copy()

    # Drop stale cols from vol
    drop_these = ['MRR', 'Go Live', 'Final Service Date', 'PMS']
    df_vol = df_vol.drop(columns=[c for c in drop_these if c in df_vol.columns], errors='ignore')

    # Ensure vol has record_id column
    if 'record_id' not in df_vol.columns:
        df_vol['record_id'] = ''

    # ── Primary merge: on record_id (where both sides have non-empty record_id) ──
    _has_rid_vol = df_vol['record_id'].ne('')
    _has_rid_hs  = hs_all['record_id'].ne('') if 'record_id' in hs_all.columns else pd.Series(False, index=hs_all.index)
    hs_by_rid = hs_all[_has_rid_hs].drop_duplicates(subset=['record_id'])

    # Secondary merge table: by client_name (for rows without record_id)
    hs_by_name = hs_all.drop_duplicates(subset=['client_name'])

    # Split vol into "has record_id" and "doesn't have record_id"
    _vol_with_rid  = df_vol[_has_rid_vol].copy()
    _vol_no_rid    = df_vol[~_has_rid_vol].copy()

    # Merge "has rid" side on record_id — HubSpot client_name overrides vol's on match
    if not _vol_with_rid.empty:
        # Preserve original client_name for rows that get no HubSpot match
        _orig_names = _vol_with_rid['client_name'].values.copy()
        _vol_with_rid = _vol_with_rid.drop(columns=['client_name'], errors='ignore')
        if not hs_by_rid.empty:
            _vol_with_rid = _vol_with_rid.merge(
                hs_by_rid[['record_id', 'client_name'] + [c for c in _hs_fields if c in hs_by_rid.columns]],
                on='record_id', how='left'
            )
        # Restore client_name for unmatched rows (NaN after left-join or merge skipped)
        if 'client_name' not in _vol_with_rid.columns:
            _vol_with_rid['client_name'] = _orig_names
        else:
            _no_match = _vol_with_rid['client_name'].isna()
            _vol_with_rid.loc[_no_match, 'client_name'] = _orig_names[_no_match.values]
        # Rows with record_id use HubSpot ID exclusively — no name-based fallback.
        pass

    # "No rid" rows have no HubSpot ID — skip HubSpot enrichment entirely.
    # (These clients are not in HubSpot or haven't been assigned a record_id yet.)

    df_vol = pd.concat([_vol_with_rid, _vol_no_rid], ignore_index=True)
    log(f"  HubSpot enrichment applied (record_id only): {len(hs_by_rid)} mappings used")

    # Ensure client_name exists after merge restructuring
    if 'client_name' not in df_vol.columns:
        df_vol['client_name'] = ''

    # POD: keep master DB value; only fall back to HubSpot POD when master DB has nothing
    if 'POD' not in df_vol.columns:
        df_vol['POD'] = ''
    df_vol['POD'] = df_vol['POD'].fillna('').astype(str).str.strip().apply(_canon_pod)
    _hs_pod_mask = df_vol['POD'].eq('') & df_vol['_hs_pod'].ne('')
    df_vol.loc[_hs_pod_mask, 'POD'] = df_vol.loc[_hs_pod_mask, '_hs_pod'].apply(_canon_pod)
    df_vol = df_vol.drop(columns=['_hs_pod'], errors='ignore')

    # Fill door count gaps from HubSpot
    if 'Res doors' not in df_vol.columns: df_vol['Res doors'] = np.nan
    if 'SQFT Commercial' not in df_vol.columns: df_vol['SQFT Commercial'] = np.nan
    df_vol['Res doors']      = df_vol['Res doors'].fillna(df_vol['_hs_res_doors'])
    df_vol['SQFT Commercial'] = df_vol['SQFT Commercial'].fillna(df_vol['_hs_sqft'])
    df_vol = df_vol.drop(columns=['_hs_res_doors', '_hs_sqft'], errors='ignore')

    # --- NEW CLIENTS (not in vol) ---
    existing_clients = set(df_vol['client_name'].str.lower().str.strip())
    df_new = df_hs[~df_hs['client_name'].str.lower().str.strip().isin(existing_clients)].copy()
    if ls_col:
        df_new = df_new[df_new[ls_col].astype(str).str.lower().isin(
            ['customer', 'onboarding', 'subscriber', 'prospect'])]

    # Build new clients in the format expected by AI prediction
    df_new_clients = pd.DataFrame({
        'company_name':     df_new['client_name'].values,
        'go_live_date':     df_new['Go Live'].dt.strftime('%Y-%m-%d').fillna(
                                (pd.Timestamp.today() + pd.DateOffset(days=30)).strftime('%Y-%m-%d')).values,
        'mrr':              df_new['MRR'].fillna(0).values,
        'pms':              df_new['PMS'].values,
        'res_doors':        df_new['_hs_res_doors'].fillna(0).values,
        'sqft_commercial':  df_new['_hs_sqft'].fillna(0).values,
        'corp_books':       'Unknown',
        'res_prop':         0,
        'commercial_properties': 0,
        'commercial_doors': 0,
        'status':           df_new[ls_col].values if ls_col else 'Onboarding',
    })
    log(f"  New clients identified for AI prediction: {len(df_new_clients)}")
    return df_vol, df_new_clients


def _run_pipeline(files_by_type, log):
    """
    Execute the full pipeline in order:
      1. Volume & AHT  2. Ideal Pairs  3. Door Count  4. HubSpot
    Returns (df_vol_merged, df_new_clients) or raises on error.
    """
    vol_file = files_by_type.get('volume_aht')
    ip_file  = files_by_type.get('ideal_pairs')
    dc_file  = files_by_type.get('door_count')
    hs_file  = files_by_type.get('hubspot')

    if vol_file is None:
        _log_event('error', "Pipeline aborted: no Volume & AHT file uploaded")
        raise ValueError("No Volume & AHT file detected. Please upload it.")

    log("── Step 1/4: Loading Volume & AHT ──────────────────")
    with _LogTimer(f"Pipeline 1/4 — Volume & AHT ({getattr(vol_file, 'name', 'file')})"):
        df_vol = _load_volume_aht(vol_file, log)
    _log_event('info', f"Volume loaded: {len(df_vol):,} rows · {df_vol['client_name'].nunique() if 'client_name' in df_vol.columns else '?'} clients")

    if ip_file:
        log("── Step 2/4: Applying Ideal Pairs ──────────────────")
        with _LogTimer("Pipeline 2/4 — Ideal Pairs"):
            df_vol = _apply_ideal_pairs(df_vol, ip_file, log)
    else:
        log("── Step 2/4: No Ideal Pairs file — using real roles ─")
        _log_event('info', "Pipeline 2/4 — No Ideal Pairs file, using real roles fallback")
        # Use Proc/Rev Role columns as Ideal Proc/Rev
        df_vol['Ideal Proc'] = df_vol.get('Proc Role', 'Accountant I')
        df_vol['Ideal Rev']  = df_vol.get('Rev Role',  'Sr. Accountant')

    if dc_file:
        log("── Step 3/4: Merging Door Count ─────────────────────")
        df_vol = _apply_door_count(df_vol, dc_file, log)
    else:
        log("── Step 3/4: No Door Count file — skipping ──────────")

    df_new_clients = pd.DataFrame()
    if hs_file:
        log("── Step 4/4: Enriching with HubSpot ─────────────────")
        df_vol, df_new_clients = _apply_hubspot(df_vol, hs_file, log)
    else:
        log("── Step 4/4: No HubSpot file — MRR/dates not enriched")

    # Ensure canonical column order matching the rest of the app
    must_have = ['record_id', 'client_name', 'type', 'subtype', 'processor', 'Proc Role',
                 'reviewer', 'Rev Role',
                 'Closed tickets with Proc time', 'Closed tickets with rev time',
                 '>>> FINAL Capacity Proc AHT', '>>> FINAL Capacity Rev AHT',
                 'Capacity Processing Hours', 'Capacity reviewing hours', 'Capacity Hours spent',
                 'Ideal Proc', 'Ideal Rev', 'Volume Variation %',
                 'Res doors', 'Res Prop', 'Commercial Properties', 'Commercial Doors',
                 'SQFT Commercial', 'Corp Books', 'PMS', 'MRR', 'Status',
                 'Go Live', 'Final Service Date', 'POD', 'Sr. Accountant']
    for c in must_have:
        if c not in df_vol.columns:
            df_vol[c] = np.nan

    log(f"✅ Pipeline complete — {len(df_vol)} rows, {df_vol['client_name'].nunique()} clients")
    return df_vol, df_new_clients


def _build_client_master_map():
    """
    Builds a unified client→{pod, sr_accountant, mrr, go_live, fsd} lookup table.

    Priority chain (later overrides earlier):
      1. Master DB  — df_clean     → POD, Sr. Accountant, MRR, Go Live, FSD
      2. Unique ref — df_clients_unique → authoritative MRR, Go Live, FSD
      3. HubSpot    — hs_parsed._pod   → POD (HubSpot beats Master DB for POD)
      4. Reconcile  — hs_client_overrides → MRR, Go Live, FSD confirmed by user

    Result stored in st.session_state.client_master_map (DataFrame) AND as fast
    lookup dicts:
      st.session_state._pod_map  = {client_key_lower: pod_name}
      st.session_state._sr_map   = {client_key_lower: sr_name}
      st.session_state._vol_map  = {client_key_lower: {mrr, go_live, fsd}}
    """
    _EMPTY = {'nan', 'none', '', 'n/a', 'na'}

    def _norm_pod(v):
        s = str(v or '').strip()
        return 'No POD' if s.lower() in _EMPTY else _canon_pod(s)

    def _norm_str(v):
        s = str(v or '').strip()
        return '' if s.lower() in _EMPTY else s

    def _first_valid(series):
        s = series.dropna()
        return s.iloc[0] if not s.empty else None

    _df  = st.session_state.get('df_clean', pd.DataFrame())
    _duc = st.session_state.get('df_clients_unique', pd.DataFrame())
    _hs  = st.session_state.get('hs_parsed')
    _ov  = st.session_state.get('hs_client_overrides', {})

    _COLS = ['record_id', 'client_name', 'client_key', 'pod', 'sr_accountant',
             'mrr', 'go_live', 'fsd', 'source']

    if _df.empty:
        st.session_state.client_master_map = pd.DataFrame(columns=_COLS)
        st.session_state._pod_map = {}
        st.session_state._sr_map  = {}
        st.session_state._vol_map = {}
        return

    # ── LAYER 1: Master DB (df_clean) ─────────────────────────────────────────
    _df2 = _df.copy()
    _df2['_key'] = _df2['client_name'].astype(str).str.lower().str.strip()
    if 'record_id' in _df2.columns:
        _df2['_rid'] = _clean_record_id(_df2['record_id'])
    else:
        _df2['_rid'] = ''

    _rows = []
    for _k, _g in _df2.groupby('_key', sort=False):
        _cn  = _g['client_name'].iloc[0]
        _rid_val = _g['_rid'].replace('', pd.NA).dropna()
        _rid_val = _rid_val.iloc[0] if not _rid_val.empty else ''
        _pod = _norm_pod(_first_valid(_g['POD']) if 'POD' in _g.columns else None)
        _sr  = _norm_str(_first_valid(_g['Sr. Accountant']) if 'Sr. Accountant' in _g.columns else None)
        _mrr = float(_first_valid(_g['MRR']) or 0)              if 'MRR'                  in _g.columns else 0.0
        _gl  = _first_valid(_g['Go Live'])                       if 'Go Live'              in _g.columns else pd.NaT
        _fsd = _first_valid(_g['Final Service Date'])            if 'Final Service Date'   in _g.columns else pd.NaT
        _rows.append({'record_id': _rid_val, 'client_name': _cn, 'client_key': _k,
                      'pod': _pod, 'sr_accountant': _sr,
                      'mrr': _mrr, 'go_live': _gl, 'fsd': _fsd,
                      'source': 'master_db'})

    _cmap = pd.DataFrame(_rows)

    # ── LAYER 2: df_clients_unique (authoritative MRR / Go Live / FSD) ────────
    if not _duc.empty and 'client_name' in _duc.columns:
        _duc2 = _duc.copy()
        _duc2['_key'] = _duc2['client_name'].astype(str).str.lower().str.strip()
        for _col, _tgt in [('MRR', 'mrr'), ('Go Live', 'go_live'), ('Final Service Date', 'fsd')]:
            if _col in _duc2.columns:
                _lkp = dict(zip(_duc2['_key'], _duc2[_col]))
                _hit = _cmap['client_key'].isin(_lkp)
                _cmap.loc[_hit, _tgt] = _cmap.loc[_hit, 'client_key'].map(_lkp)
        # Sync record_id from df_clients_unique
        if 'record_id' in _duc2.columns:
            _rid_lkp = dict(zip(_duc2['_key'], _clean_record_id(_duc2['record_id'])))
            _hit_rid = _cmap['client_key'].isin(_rid_lkp)
            _cmap.loc[_hit_rid & (_cmap['record_id'] == ''), 'record_id'] = (
                _cmap.loc[_hit_rid & (_cmap['record_id'] == ''), 'client_key'].map(_rid_lkp)
            )
        # Add clients that are ONLY in df_clients_unique (edge case)
        _dup_keys = set(_cmap['client_key'])
        for _, _dr in _duc2.iterrows():
            if _dr['_key'] in _dup_keys:
                continue
            _cmap = pd.concat([_cmap, pd.DataFrame([{
                'record_id': str(_dr.get('record_id', '') or '').strip(),
                'client_name': _dr['client_name'], 'client_key': _dr['_key'],
                'pod': 'No POD', 'sr_accountant': '',
                'mrr':   float(_dr.get('MRR', 0) or 0),
                'go_live': _dr.get('Go Live', pd.NaT),
                'fsd':     _dr.get('Final Service Date', pd.NaT),
                'source': 'master_db'
            }])], ignore_index=True)

    # ── LAYER 3: HubSpot POD enrichment (_pod column) ─────────────────────────
    if _hs is not None and not _hs.empty:
        # 'client_name' is the canonical name after _parse_hubspot_file renames the column
        _hs_cn_col = next((c for c in _hs.columns
                           if c.lower() in ('company name', 'company', 'name', 'client_name')), None)
        if _hs_cn_col and '_pod' in _hs.columns:
            _hs2 = _hs.copy()
            _hs2['_key'] = _hs2[_hs_cn_col].astype(str).str.lower().str.strip()
            _hs_pod_lkp = {}
            for _, _hr in _hs2.iterrows():
                _hk  = _hr['_key']
                _hp  = _norm_pod(_hr.get('_pod', ''))
                if _hp != 'No POD':
                    _hs_pod_lkp[_hk] = _hp
            # Update POD for existing clients
            _hit = _cmap['client_key'].isin(_hs_pod_lkp)
            _cmap.loc[_hit, 'pod']    = _cmap.loc[_hit, 'client_key'].map(_hs_pod_lkp)
            _cmap.loc[_hit, 'source'] = _cmap.loc[_hit, 'source'].apply(
                lambda s: 'hubspot' if s == 'master_db' else s)

            # Also build record_id → pod lookup from HubSpot
            _hs_rid_pod_lkp = {}
            if 'record_id' in _hs2.columns:
                for _, _hr in _hs2.iterrows():
                    _hr_rid = str(_hr.get('record_id', '')).strip()
                    _hp = _norm_pod(_hr.get('_pod', ''))
                    if _hr_rid and _hp != 'No POD':
                        _hs_rid_pod_lkp[_hr_rid] = _hp

            # Update POD by record_id (overrides name-based for renamed clients)
            for _cidx, _crow in _cmap.iterrows():
                _crow_rid = str(_crow.get('record_id', '')).strip()
                if _crow_rid in _hs_rid_pod_lkp:
                    _cmap.at[_cidx, 'pod']    = _hs_rid_pod_lkp[_crow_rid]
                    _cmap.at[_cidx, 'source'] = 'hubspot'

            # Also pull MRR / Go Live from HubSpot for existing & new clients
            _hs_mrr_col = next((c for c in _hs.columns
                                if 'mrr' in c.lower() or 'amount' in c.lower()), None)
            _hs_gl_col  = next((c for c in _hs.columns
                                if 'go live' in c.lower() or 'go_live' in c.lower()
                                or 'start date' in c.lower()), None)
            _hs_fsd_col = next((c for c in _hs.columns
                                if 'final service' in c.lower()), None)

            _existing_keys = set(_cmap['client_key'])
            for _, _hr in _hs2.iterrows():
                _hk = _hr['_key']
                _hr_rid = str(_hr.get('record_id', '') or '').strip()
                _m  = _cmap['client_key'] == _hk
                # Fallback: if name didn't match, try record_id (client was renamed in HubSpot)
                if not _m.any() and _hr_rid and 'record_id' in _cmap.columns:
                    _m_rid = _cmap['record_id'] == _hr_rid
                    if _m_rid.any():
                        # Client renamed — adopt HubSpot's name as the canonical name
                        _cmap.loc[_m_rid, 'client_name'] = _hr[_hs_cn_col]
                        _cmap.loc[_m_rid, 'client_key']  = _hk
                        _cmap.loc[_m_rid, 'source']      = 'hubspot'
                        _m = _m_rid   # use rid-based mask for field updates below
                if _m.any():
                    if _hs_mrr_col:
                        _hmrr = pd.to_numeric(_hr.get(_hs_mrr_col, None), errors='coerce')
                        if pd.notna(_hmrr) and _hmrr > 0:
                            _cmap.loc[_m, 'mrr'] = float(_hmrr)
                    if _hs_gl_col:
                        _hgl = pd.to_datetime(_hr.get(_hs_gl_col, None), errors='coerce')
                        if pd.notna(_hgl):
                            _cmap.loc[_m, 'go_live'] = _hgl
                    if _hs_fsd_col:
                        _hfsd = pd.to_datetime(_hr.get(_hs_fsd_col, None), errors='coerce')
                        if pd.notna(_hfsd):
                            _cmap.loc[_m, 'fsd'] = _hfsd
                else:
                    # New client only in HubSpot (not yet in Master DB)
                    _hmrr = float(pd.to_numeric(_hr.get(_hs_mrr_col, 0), errors='coerce') or 0) if _hs_mrr_col else 0.0
                    _hgl  = pd.to_datetime(_hr.get(_hs_gl_col,  None), errors='coerce') if _hs_gl_col  else pd.NaT
                    _hfsd = pd.to_datetime(_hr.get(_hs_fsd_col, None), errors='coerce') if _hs_fsd_col else pd.NaT
                    _hp   = _hs_pod_lkp.get(_hk, 'No POD')
                    _cmap = pd.concat([_cmap, pd.DataFrame([{
                        'record_id': str(_hr.get('record_id', '') or '').strip(),
                        'client_name': _hr[_hs_cn_col], 'client_key': _hk,
                        'pod': _hp, 'sr_accountant': '',
                        'mrr': _hmrr, 'go_live': _hgl, 'fsd': _hfsd,
                        'source': 'hubspot'
                    }])], ignore_index=True)

    # ── LAYER 4: hs_client_overrides (user-confirmed reconciliation) ───────────
    for _ov_cli, _ov_vals in _ov.items():
        _ov_key = str(_ov_cli).lower().strip()
        _m = _cmap['client_key'] == _ov_key
        if not _m.any():
            continue
        if _ov_vals.get('mrr'):
            try: _cmap.loc[_m, 'mrr'] = float(_ov_vals['mrr'])
            except Exception: pass
        if _ov_vals.get('start_date'):
            try: _cmap.loc[_m, 'go_live'] = pd.to_datetime(_ov_vals['start_date'])
            except Exception: pass
        if _ov_vals.get('fsd'):
            try: _cmap.loc[_m, 'fsd'] = pd.to_datetime(_ov_vals['fsd'])
            except Exception: pass
        if _ov_vals.get('pod'):
            _cmap.loc[_m, 'pod'] = str(_ov_vals['pod']).strip()
        if _ov_vals.get('is_terminating') and not _ov_vals.get('fsd'):
            pass  # FSD already set above if present
        _cmap.loc[_m, 'source'] = 'reconciled'

    # ── Normalize final POD column ─────────────────────────────────────────────
    _cmap['pod'] = _cmap['pod'].apply(_norm_pod)
    _cmap['sr_accountant'] = _cmap['sr_accountant'].apply(_norm_str)

    # ── Store results ──────────────────────────────────────────────────────────
    st.session_state.client_master_map = _cmap
    st.session_state._pod_map = dict(zip(_cmap['client_key'], _cmap['pod']))
    st.session_state._sr_map  = dict(zip(_cmap['client_key'], _cmap['sr_accountant']))
    st.session_state._vol_map = {
        row['client_key']: {
            'mrr':      row['mrr'],
            'go_live':  row['go_live'],
            'fsd':      row['fsd'],
            'source':   row['source'],
        }
        for _, row in _cmap.iterrows()
    }
    # _rid_map: full data keyed by HubSpot record_id — the canonical single source of truth
    # All field lookups should prefer this map (record_id) over the name-keyed maps below.
    st.session_state._rid_map = {
        str(row['record_id']).strip(): {
            'client_key':    row['client_key'],
            'client_name':   row['client_name'],
            'pod':           row['pod'],
            'sr_accountant': row['sr_accountant'],
            'mrr':           row['mrr'],
            'go_live':       row['go_live'],
            'fsd':           row['fsd'],
        }
        for _, row in _cmap.iterrows()
        if str(row.get('record_id', '')).strip()
    }

    # ── Write HubSpot canonical names back to df_clean and df_clients_unique ──
    # Any client matched by record_id uses HubSpot's client_name as ground truth.
    # This runs on every map rebuild so names stay in sync across all reruns.
    _rid_to_canonical = {
        row['record_id']: row['client_name']
        for _, row in _cmap.iterrows()
        if str(row.get('record_id', '')).strip() and str(row.get('client_name', '')).strip()
    }
    if _rid_to_canonical:
        for _ss_key in ('df_clean', 'df_clients_unique'):
            _ss_df = st.session_state.get(_ss_key, pd.DataFrame())
            if _ss_df.empty or 'record_id' not in _ss_df.columns:
                continue
            _rid_s   = _clean_record_id(_ss_df['record_id'])
            _has_rid = _rid_s.ne('') & _rid_s.isin(_rid_to_canonical)
            if _has_rid.any():
                _ss_df = _ss_df.copy()
                _ss_df.loc[_has_rid, 'client_name'] = _rid_s[_has_rid].map(_rid_to_canonical)
                st.session_state[_ss_key] = _ss_df


def _parse_hubspot_file(uploaded_file):
    """Parse a HubSpot export and return a cleaned DataFrame with derived columns."""
    uploaded_file.seek(0)
    xl = pd.ExcelFile(uploaded_file)
    uploaded_file.seek(0)
    df = xl.parse(xl.sheet_names[0])
    df.columns = df.columns.str.strip()

    # ── Capture Record ID (Column A / explicit column) ─────────────────────
    _rid_col_hs = next(
        (c for c in df.columns if str(c).lower().strip() in ('record id', 'record_id', 'hubspot record id', 'id')),
        None
    )
    # Fallback: first column only if it looks numeric (HubSpot puts Record ID in col A)
    if _rid_col_hs is None:
        _col0 = df.columns[0]
        _sample = df[_col0].dropna().head(10)
        _looks_numeric = pd.to_numeric(_sample, errors='coerce').notna().sum() >= len(_sample) * 0.8
        _rid_col_hs = _col0 if _looks_numeric else None
    if _rid_col_hs is not None:
        df['record_id'] = _clean_record_id(df[_rid_col_hs])
    else:
        df['record_id'] = ''

    # Normalize company name column
    _name_candidates = [c for c in df.columns if c.lower() in ['company name', 'company', 'client name', 'client_name']]
    if _name_candidates:
        df = df.rename(columns={_name_candidates[0]: 'client_name'})
    if 'client_name' not in df.columns:
        raise ValueError("HubSpot file must have a 'Company name' or 'Client name' column.")
    df['client_name'] = df['client_name'].astype(str).str.strip()
    df = df[df['client_name'].str.lower() != 'nan'].copy()

    # MRR: Last Billed MRR first, then Original CMRR
    _mrr1 = next((c for c in df.columns if 'last billed mrr' in c.lower()), None)
    _mrr2 = next((c for c in df.columns if 'original cmrr' in c.lower()), None)
    df['_mrr'] = pd.to_numeric(df[_mrr1] if _mrr1 else pd.Series(dtype=float), errors='coerce')
    if _mrr2:
        df['_mrr'] = df['_mrr'].fillna(pd.to_numeric(df[_mrr2], errors='coerce'))
    df['_mrr'] = df['_mrr'].fillna(0.0)

    # Smart Start Date: Go Live Date first, then Delivery Confirmed Go-Live Date
    _gl_col  = next((c for c in df.columns if c.lower() == 'go live date'), None)
    _cgl_col = next((c for c in df.columns if 'delivery confirmed go-live' in c.lower()
                     or ('confirmed' in c.lower() and 'go-live' in c.lower())
                     or ('confirmed' in c.lower() and 'go live' in c.lower())), None)
    _raw_gl  = pd.to_datetime(df[_gl_col]  if _gl_col  else pd.Series(dtype=str), errors='coerce')
    _raw_cgl = pd.to_datetime(df[_cgl_col] if _cgl_col else pd.Series(dtype=str), errors='coerce')
    df['_go_live']        = _raw_gl
    df['_confirmed_gl']   = _raw_cgl
    df['_start_date']     = _raw_gl.fillna(_raw_cgl)   # Go Live preferred, fallback to Confirmed

    # Final Service Date
    _fsd_col = next((c for c in df.columns if 'final service date' in c.lower()), None)
    df['_fsd'] = pd.to_datetime(df[_fsd_col] if _fsd_col else pd.Series(dtype=str), errors='coerce')

    # Lifecycle Stage
    _ls_col = next((c for c in df.columns if 'lifecycle' in c.lower()), None)
    df['_lifecycle'] = df[_ls_col].astype(str).str.strip() if _ls_col else 'Unknown'

    # Retention Status
    _ret_col = next((c for c in df.columns if 'retention' in c.lower()), None)
    df['_retention'] = df[_ret_col].astype(str).str.strip() if _ret_col else ''

    # PMS
    _pms_col = next((c for c in df.columns if 'pms' in c.lower()
                     or 'property management software' in c.lower()
                     or 'property management system' in c.lower()), None)
    df['_pms'] = df[_pms_col].astype(str).str.strip() if _pms_col else 'Unknown'

    # POD — match 'pod' anywhere in the column name, or team/squad, but
    # exclude columns that are clearly about something else (e.g. "Upload", "Episode")
    _pod_col = next(
        (c for c in df.columns
         if ('pod' in c.lower() or 'team' in c.lower() or 'squad' in c.lower())
         and not any(x in c.lower() for x in ('upload', 'episode', 'period', 'template',
                                               'update', 'report', 'export', 'import'))),
        None
    )
    df['_pod'] = df[_pod_col].astype(str).str.strip() if _pod_col else ''

    # Termination flag: Lifecycle ∈ {Pending Termination, On Notice} AND
    #                   Retention  ∈ {Declined Retention, Pending Termination}
    _term_lc  = {'pending termination', 'on notice'}
    _term_ret = {'declined retention', 'pending termination'}
    df['_is_terminating'] = (
        df['_lifecycle'].str.lower().isin(_term_lc) &
        df['_retention'].str.lower().isin(_term_ret)
    )

    return df


def _enrich_ai_from_hs(df_clients, df_hs_parsed):
    """
    Enrich an ai_manual_clients DataFrame with data from the parsed HubSpot file.
    Only fills fields that are empty / zero / Unknown — never overwrites user edits.

    Columns enriched: POD, Go Live Date, MRR ($), PMS, Res Doors, SQFT Commercial.
    Matching is done case-insensitively on Company Name ↔ client_name.
    """
    if df_hs_parsed is None or df_hs_parsed.empty or df_clients.empty:
        return df_clients

    df = df_clients.copy()

    # Build lookup: lower-stripped client_name → HubSpot row
    _hs_lkp = {}
    for _, _hr in df_hs_parsed.iterrows():
        _cn = str(_hr.get('client_name', '')).strip().lower()
        if _cn and _cn not in ('nan', 'none', ''):
            _hs_lkp[_cn] = _hr

    # Detect door / sqft / pod column names in the raw HubSpot frame
    _rd_col   = next((c for c in df_hs_parsed.columns if 'residential doors'  in c.lower()), None)
    _sqft_col = next((c for c in df_hs_parsed.columns
                      if 'commercial sqft' in c.lower() or 'sqft commercial' in c.lower()), None)
    # Fallback raw POD column — in case _parse_hubspot_file missed the mapping
    _raw_pod_col = next(
        (c for c in df_hs_parsed.columns
         if ('pod' in c.lower() or 'team' in c.lower() or 'squad' in c.lower())
         and not any(x in c.lower() for x in ('upload', 'episode', 'period', 'template',
                                               'update', 'report', 'export', 'import'))),
        None
    )

    _EMPTY = {'', 'nan', 'none', 'unknown', 'nat'}

    for _idx, _row in df.iterrows():
        _key = str(_row.get('Company Name', '') or '').strip().lower()
        if _key not in _hs_lkp:
            continue
        _hs = _hs_lkp[_key]

        # ── POD ──────────────────────────────────────────────────────────────
        if 'POD' in df.columns:
            _cur = str(_row.get('POD', '') or '').strip().lower()
            if _cur in _EMPTY:
                # Try parsed _pod first, then fall back to the raw column
                _val = str(_hs.get('_pod', '') or '').strip()
                if _val.lower() in _EMPTY and _raw_pod_col:
                    _val = str(_hs.get(_raw_pod_col, '') or '').strip()
                if _val.lower() not in _EMPTY:
                    df.at[_idx, 'POD'] = _val

        # ── Go Live Date ─────────────────────────────────────────────────────
        if 'Go Live Date' in df.columns:
            _cur = str(_row.get('Go Live Date', '') or '').strip().lower()
            if _cur in _EMPTY:
                _gl = pd.to_datetime(_hs.get('_start_date', pd.NaT), errors='coerce')
                if pd.notna(_gl):
                    df.at[_idx, 'Go Live Date'] = _gl.strftime('%Y-%m-%d')

        # ── MRR ($) ──────────────────────────────────────────────────────────
        if 'MRR ($)' in df.columns:
            try:
                _cur_mrr = float(_row.get('MRR ($)', 0) or 0)
            except (TypeError, ValueError):
                _cur_mrr = 0.0
            if _cur_mrr == 0.0:
                try:
                    _hs_mrr = float(_hs.get('_mrr', 0) or 0)
                except (TypeError, ValueError):
                    _hs_mrr = 0.0
                if _hs_mrr > 0:
                    df.at[_idx, 'MRR ($)'] = _hs_mrr

        # ── PMS ──────────────────────────────────────────────────────────────
        if 'PMS' in df.columns:
            _cur = str(_row.get('PMS', '') or '').strip().lower()
            if _cur in _EMPTY:
                _val = str(_hs.get('_pms', '') or '').strip()
                if _val.lower() not in _EMPTY:
                    df.at[_idx, 'PMS'] = _val

        # ── Res Doors ────────────────────────────────────────────────────────
        if 'Res Doors' in df.columns and _rd_col:
            try:
                _cur_rd = float(_row.get('Res Doors', 0) or 0)
            except (TypeError, ValueError):
                _cur_rd = 0.0
            if _cur_rd == 0.0:
                try:
                    _hs_rd = float(_hs.get(_rd_col, 0) or 0)
                except (TypeError, ValueError):
                    _hs_rd = 0.0
                if _hs_rd > 0:
                    df.at[_idx, 'Res Doors'] = _hs_rd

        # ── SQFT Commercial ──────────────────────────────────────────────────
        if 'SQFT Commercial' in df.columns and _sqft_col:
            try:
                _cur_sq = float(_row.get('SQFT Commercial', 0) or 0)
            except (TypeError, ValueError):
                _cur_sq = 0.0
            if _cur_sq == 0.0:
                try:
                    _hs_sq = float(_hs.get(_sqft_col, 0) or 0)
                except (TypeError, ValueError):
                    _hs_sq = 0.0
                if _hs_sq > 0:
                    df.at[_idx, 'SQFT Commercial'] = _hs_sq

    return df


def _apply_hubspot_update(df_vol_base, df_new_base, uploaded_file, log):
    """
    Apply a fresh HubSpot export on top of an existing scenario:
     - Updates MRR, Go Live, Final Service Date for existing clients
     - Adds brand-new clients to df_new_clients
    """
    uploaded_file.seek(0)
    xl = pd.ExcelFile(uploaded_file)
    uploaded_file.seek(0)
    df_hs = xl.parse(xl.sheet_names[0])
    df_hs.columns = df_hs.columns.str.strip()

    if 'Company name' in df_hs.columns: df_hs = df_hs.rename(columns={'Company name': 'client_name'})
    df_hs['client_name'] = df_hs['client_name'].astype(str).str.strip()

    df_hs['_mrr'] = pd.to_numeric(df_hs.get('Last Billed MRR', pd.Series(dtype=float)), errors='coerce')
    df_hs['_mrr'] = df_hs['_mrr'].fillna(pd.to_numeric(df_hs.get('Original CMRR', pd.Series(dtype=float)), errors='coerce'))
    df_hs['_gl']  = pd.to_datetime(df_hs.get('Delivery Confirmed Go-Live Date', pd.Series(dtype=str)), errors='coerce')
    df_hs['_gl']  = df_hs['_gl'].fillna(pd.to_datetime(df_hs.get('Go Live Date', pd.Series(dtype=str)), errors='coerce'))
    df_hs['_fsd'] = pd.to_datetime(df_hs.get('Final Service Date', pd.Series(dtype=str)), errors='coerce')

    df_vol = df_vol_base.copy()
    updates = {'MRR': 0, 'Go Live': 0, 'Final Service Date': 0, 'New Clients': 0}

    # Parse record_id from HubSpot update file
    _rid_col_upd = next(
        (c for c in df_hs.columns if str(c).lower().strip() in ('record id', 'record_id', 'hubspot record id', 'id')),
        None
    )
    if _rid_col_upd:
        df_hs['record_id'] = _clean_record_id(df_hs[_rid_col_upd])
    else:
        df_hs['record_id'] = ''

    if 'record_id' not in df_vol.columns:
        df_vol['record_id'] = ''

    for _, hs_row in df_hs.iterrows():
        cname = hs_row['client_name']
        rid   = str(hs_row.get('record_id', '')).strip()
        # Primary: match by record_id; fallback: by client_name
        if rid:
            mask = df_vol['record_id'] == rid
            if not mask.any():
                mask = df_vol['client_name'].str.strip().str.lower() == cname.lower()
        else:
            mask = df_vol['client_name'].str.strip().str.lower() == cname.lower()
        if mask.any():
            if pd.notna(hs_row['_mrr']):
                df_vol.loc[mask, 'MRR'] = hs_row['_mrr']; updates['MRR'] += 1
            if pd.notna(hs_row['_gl']):
                df_vol.loc[mask, 'Go Live'] = hs_row['_gl']; updates['Go Live'] += 1
            if pd.notna(hs_row['_fsd']):
                df_vol.loc[mask, 'Final Service Date'] = hs_row['_fsd']; updates['Final Service Date'] += 1
            # Sync client_name to HubSpot's authoritative name when matched by record_id
            if rid and mask.any():
                df_vol.loc[mask, 'client_name'] = cname

    log(f"  Updated existing clients — MRR: {updates['MRR']}, Go Live: {updates['Go Live']}, FSD: {updates['Final Service Date']}")

    # New clients not in vol
    existing = set(df_vol['client_name'].str.lower().str.strip())
    df_new_extra = df_hs[~df_hs['client_name'].str.lower().str.strip().isin(existing)].copy()

    pms_col = next((c for c in df_hs.columns if 'pms' in c.lower() or 'property management' in c.lower()), None)
    ls_col  = next((c for c in df_hs.columns if 'lifecycle' in c.lower()), None)

    if not df_new_extra.empty:
        df_add = pd.DataFrame({
            'company_name':          df_new_extra['client_name'].values,
            'go_live_date':          df_new_extra['_gl'].dt.strftime('%Y-%m-%d').fillna(
                                         (pd.Timestamp.today()+pd.DateOffset(days=30)).strftime('%Y-%m-%d')).values,
            'mrr':                   df_new_extra['_mrr'].fillna(0).values,
            'pms':                   df_new_extra[pms_col].astype(str).values if pms_col else 'Unknown',
            'res_doors':             pd.to_numeric(df_new_extra.get('Recent - Residential Doors', 0), errors='coerce').fillna(0).values,
            'sqft_commercial':       pd.to_numeric(df_new_extra.get('Recent - Commercial SQFT', 0), errors='coerce').fillna(0).values,
            'corp_books':            'Unknown',
            'res_prop':              0,
            'commercial_properties': 0,
            'commercial_doors':      0,
            'status':                df_new_extra[ls_col].values if ls_col else 'Onboarding',
        })
        df_new_clients = pd.concat([df_new_base, df_add], ignore_index=True).drop_duplicates(subset=['company_name'])
        log(f"  New clients added from HubSpot update: {len(df_add)}")
    else:
        df_new_clients = df_new_base.copy()
        log("  No new clients found in HubSpot update")

    return df_vol, df_new_clients


# ── SCENARIO PERSISTENCE ─────────────────────────────────────────────────────

def _save_scenario(name, description, df_vol, df_new_clients, source_files=None):
    safe_name = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in name).strip().replace(' ', '_')
    ts        = datetime.now().strftime('%Y%m%d_%H%M%S')
    fpath     = os.path.join(SCENARIOS_DIR, f"{safe_name}_{ts}.pkl")
    payload   = {
        'name':          name,
        'description':   description,
        'vol_merged':    df_vol,
        'new_clients':   df_new_clients,
        'source_files':  source_files or [],
        'saved_at':      datetime.now().isoformat(),
    }
    with open(fpath, 'wb') as f:
        pickle.dump(payload, f)
    return fpath


def _list_scenarios():
    paths = sorted(glob.glob(os.path.join(SCENARIOS_DIR, "*.pkl")), reverse=True)
    result = []
    for p in paths:
        try:
            with open(p, 'rb') as f:
                meta = pickle.load(f)
            result.append({
                'path':        p,
                'name':        meta.get('name', os.path.basename(p)),
                'description': meta.get('description', ''),
                'saved_at':    meta.get('saved_at', ''),
                'clients':     len(meta.get('vol_merged', pd.DataFrame())['client_name'].unique())
                               if 'client_name' in meta.get('vol_merged', pd.DataFrame()).columns else 0,
                'new_clients': len(meta.get('new_clients', pd.DataFrame())),
            })
        except Exception:
            pass
    return result


def _load_scenario(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _save_step4_scenario(name, description, payload):
    """Save a full Step 4 scenario (results + all inputs) to disk."""
    safe = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in name).strip().replace(' ', '_')
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    fpath = os.path.join(SCENARIOS_DIR, f"S4_{safe}_{ts}.pkl")
    payload['name']     = name
    payload['description'] = description
    payload['saved_at'] = datetime.now().isoformat()
    payload['type']     = 'step4'
    with open(fpath, 'wb') as f:
        pickle.dump(payload, f)
    return fpath


def _list_step4_scenarios():
    paths = sorted(glob.glob(os.path.join(SCENARIOS_DIR, "S4_*.pkl")), reverse=True)
    result = []
    for p in paths:
        try:
            with open(p, 'rb') as f:
                meta = pickle.load(f)
            result.append({
                'path':        p,
                'name':        meta.get('name', os.path.basename(p)),
                'description': meta.get('description', ''),
                'saved_at':    meta.get('saved_at', ''),
            })
        except Exception:
            pass
    return result


# ── GLOBAL PARAMS CONFIG SAVE / LOAD ─────────────────────────────────────────

def _save_params_config(name, params: dict) -> str:
    """Persist a named set of global parameters to disk."""
    safe  = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in name).strip().replace(' ', '_')
    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    fpath = os.path.join(PARAMS_CONFIG_DIR, f"PARAMS_{safe}_{ts}.json")
    payload = {
        'name':     name,
        'saved_at': datetime.now().isoformat(),
        'params':   params,
    }
    with open(fpath, 'w') as f:
        json.dump(payload, f, indent=2)
    return fpath


def _list_params_configs() -> list:
    """Return saved parameter configs sorted newest-first."""
    paths  = sorted(glob.glob(os.path.join(PARAMS_CONFIG_DIR, "PARAMS_*.json")), reverse=True)
    result = []
    for p in paths:
        try:
            with open(p) as f:
                meta = json.load(f)
            result.append({
                'path':     p,
                'name':     meta.get('name', os.path.basename(p)),
                'saved_at': meta.get('saved_at', ''),
                'params':   meta.get('params', {}),
            })
        except Exception:
            pass
    return result


def _load_params_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f).get('params', {})


# ── HC REPORT PROCESSING ─────────────────────────────────────────────────────

_HC_ROLE_MAP = {
    'accountant i':            'Accountant I',
    'accountant ii':           'Accountant II',
    'general accountant':      'General Accountant',
    'general accountant ii':   'General Accountant',    # alias — only 1 person today
    'sr. accountant':          'Sr. Accountant',
    'sr accountant':           'Sr. Accountant',
    'accounting manager':      'Acct. Manager',
    'assistant manager':       'Principal Accountant',  # merged — same role as Principal Accountant
    'principal accountant':    'Principal Accountant',
    'sr. accounting manager':  'Sr. Acct. Manager',
    'sr accounting manager':   'Sr. Acct. Manager',
}

@st.cache_data(show_spinner=False)
def _process_hc_report(file_bytes: bytes):
    """
    Parse HC Weekly Report.
    Returns dict: {by_role, by_pod_role (DataFrame), total, detail (DataFrame)}
    Active Pod employees only; job titles mapped to 4 capacity planning roles.
    Decorated with @st.cache_data so the same file is not reprocessed on every rerun.
    """
    df = pd.read_excel(BytesIO(file_bytes), sheet_name='Weekly Report')
    df.columns = df.columns.str.strip()

    active = df[df['Worker Status'].astype(str).str.lower() == 'active'].copy()
    pod_mask = active['Department unit'].astype(str).str.strip().str.lower().str.startswith('pod')
    active_pods = active[pod_mask].copy()

    # ── Per-employee roster for dynamic HC (Ramp Up / Ramp Down) ─────────────
    # Includes ALL pod employees regardless of Worker Status so that employees
    # starting or leaving mid-month are counted proportionally (via Start Date
    # + 14-day ramp and Last Working Day). Static totals above stay unchanged.
    _cap_roles_dyn = {'Accountant I', 'Accountant II', 'General Accountant',
                      'Sr. Accountant', 'Acct. Manager', 'Principal Accountant',
                      'Sr. Acct. Manager'}
    _all_pod_mask = df['Department unit'].astype(str).str.strip().str.lower().str.startswith('pod')
    _all_pod_df   = df[_all_pod_mask].copy()
    _all_pod_df['Capacity Role'] = (
        _all_pod_df['Job title'].astype(str).str.lower().str.strip()
        .map(_HC_ROLE_MAP).fillna('Other')
    )
    _all_pod_df['POD'] = _all_pod_df['Department unit'].astype(str).str.strip().str.title().apply(_canon_pod)
    _all_pod_df = _all_pod_df[_all_pod_df['Capacity Role'].isin(_cap_roles_dyn)]
    _all_pod_df['_sd']  = pd.to_datetime(
        _all_pod_df['Start Date']       if 'Start Date'       in _all_pod_df.columns else pd.NaT,
        errors='coerce'
    )
    _all_pod_df['_lwd'] = pd.to_datetime(
        _all_pod_df['Last Working Day'] if 'Last Working Day' in _all_pod_df.columns else pd.NaT,
        errors='coerce'
    )
    employees = [
        {
            'email':            str(row.get('Work Email',    '')).strip().lower(),
            'manager_email':    str(row.get('Manager email', '')).strip().lower(),
            'name':             str(row.get('Full name',     '')).strip(),
            'role':             row['Capacity Role'],
            'pod':              row['POD'],
            'country':          str(row.get('Country', '') or '').strip(),
            'start_date':       row['_sd'],
            'last_working_day': row['_lwd'],
        }
        for _, row in _all_pod_df.iterrows()
    ]

    active_pods['Capacity Role'] = (
        active_pods['Job title'].astype(str).str.lower().str.strip()
        .map(_HC_ROLE_MAP).fillna('Other')
    )
    active_pods['POD'] = active_pods['Department unit'].astype(str).str.strip().str.title().apply(_canon_pod)

    _jt_lower = active_pods['Job title'].astype(str).str.lower().str.strip()
    _mgr_roles_set = {'Principal Accountant', 'Acct. Manager', 'Sr. Acct. Manager'}
    _mgr_mask   = active_pods['Capacity Role'].isin(_mgr_roles_set)
    n_principal_acct = int((active_pods['Capacity Role'] == 'Principal Accountant').sum())
    n_acct_mgr       = int((active_pods['Capacity Role'] == 'Acct. Manager').sum())
    n_sr_acct_mgr    = int((active_pods['Capacity Role'] == 'Sr. Acct. Manager').sum())
    n_mgr_total = int(_mgr_mask.sum())

    # Managers per POD (all supervisor tiers combined)
    _mgr_df = active_pods[_mgr_mask]
    mgr_by_pod = (
        _mgr_df.groupby('POD')['Full name'].count().to_dict()
        if not _mgr_df.empty else {}
    )

    _productive_roles = {'Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant'}
    by_role     = {k: v for k, v in active_pods.groupby('Capacity Role')['Full name'].count().to_dict().items()
                   if k in _productive_roles}
    by_pod_role = (active_pods[active_pods['Capacity Role'].isin(_productive_roles)]
                   .groupby(['POD', 'Capacity Role'])['Full name']
                   .count().reset_index().rename(columns={'Full name': 'HC'}))
    total       = int(active_pods['Capacity Role'].isin(_productive_roles).sum())  # productive roles only (no managers)

    # ── HC Mix % (denominator = productive roles + managers = full accounting HC) ──
    _hc_total_with_mgr = total + n_mgr_total
    mix_pct = {}
    if _hc_total_with_mgr > 0:
        for _rn in ['Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant']:
            mix_pct[_rn] = round(by_role.get(_rn, 0) / _hc_total_with_mgr, 6)
        mix_pct['Principal Accountant'] = round(n_principal_acct / _hc_total_with_mgr, 6)
        mix_pct['Acct. Manager']        = round(n_acct_mgr / _hc_total_with_mgr, 6)
        mix_pct['Sr. Acct. Manager']    = round(n_sr_acct_mgr / _hc_total_with_mgr, 6)

    # ── Sr. Accountant → direct reports mapping (via Manager email — encoding-safe) ──
    _sr_jt_lower  = active_pods['Job title'].astype(str).str.lower().str.strip()
    _sr_staff     = active_pods[_sr_jt_lower.isin({'sr. accountant', 'sr accountant'})]
    # Use email as the reliable key; names are kept for display only
    _sr_email_map = {
        str(r['Work Email']).strip().lower(): str(r['Full name']).strip()
        for _, r in _sr_staff.iterrows()
        if str(r.get('Work Email', '')).strip()
    }  # email → full name
    _sr_email_set = set(_sr_email_map.keys())
    # Search ALL active workers for direct reports (not just pods)
    _all_active_cap = active.copy()
    _all_active_cap['Capacity Role'] = (
        _all_active_cap['Job title'].astype(str).str.lower().str.strip()
        .map(_HC_ROLE_MAP).fillna('Other')
    )
    _all_active_cap['_mgr_email_norm'] = (
        _all_active_cap['Manager email'].astype(str).str.strip().str.lower()
    )
    _dr_mask = _all_active_cap['_mgr_email_norm'].isin(_sr_email_set)
    _dr_df   = _all_active_cap[_dr_mask].copy()
    by_sr       = {}   # exact Sr. Full name key
    by_sr_norm  = {}   # normalized Sr. name key → same data (for fuzzy external lookup)
    by_sr_email = {}   # Sr. email key → same data
    for _email, _sn in _sr_email_map.items():
        _rpts     = _dr_df[_dr_df['_mgr_email_norm'] == _email]
        _dr_roles = _rpts['Capacity Role'].value_counts().to_dict()
        _dr_total = int((_rpts['Capacity Role'] != 'Other').sum())
        # Managers among this Sr.'s direct reports (rare, but counted for display)
        _sr_mgrs  = int(_rpts['Capacity Role'].isin(
            {'Principal Accountant', 'Acct. Manager', 'Sr. Acct. Manager'}
        ).sum())
        # Sr. themselves counts as 1 under 'Sr. Accountant' — total = DRs + 1
        _sr_roles = dict(_dr_roles)
        _sr_roles['Sr. Accountant'] = 1          # always exactly 1 (themselves)
        _sr_total = _dr_total + 1
        # Hire date & POD for this Sr. (used by Sr. Ratios tab)
        _sr_own_row = _sr_staff[_sr_staff['Work Email'].astype(str).str.strip().str.lower() == _email]
        _sr_start   = pd.to_datetime(
            _sr_own_row['Start Date'].iloc[0] if not _sr_own_row.empty and 'Start Date' in _sr_own_row.columns else pd.NaT,
            errors='coerce'
        )
        _sr_pod_v   = str(_sr_own_row['POD'].iloc[0]) if not _sr_own_row.empty else ''
        _sr_data  = {
            'total':      _sr_total,
            'dr_total':   _dr_total,               # direct reports only (no Sr.)
            'by_role':    _sr_roles,
            'managers':   _sr_mgrs,
            'email':      _email,
            'start_date': _sr_start,               # hire date for tenure calc
            'pod':        _sr_pod_v,               # POD assignment
        }
        by_sr[_sn]                  = _sr_data
        by_sr_norm[_norm_name(_sn)] = _sr_data
        by_sr_email[_email]         = _sr_data

    # ── Supervisor tiers (Principal Accountant, Acct. Manager, Sr. Acct.
    # Manager) → direct reports (parallel structure to Sr., no execution
    # tasks — span of control only, same Ops Rhythm formula as Sr.) ────────
    def _build_supervisor_email_map(capacity_role):
        _staff = active_pods[active_pods['Capacity Role'] == capacity_role]
        _email_map = {
            str(r['Work Email']).strip().lower(): str(r['Full name']).strip()
            for _, r in _staff.iterrows()
            if str(r.get('Work Email', '')).strip()
        }
        _email_set = set(_email_map.keys())
        _dr_mask_x = _all_active_cap['_mgr_email_norm'].isin(_email_set)
        _dr_df_x   = _all_active_cap[_dr_mask_x].copy()
        _by_email  = {}
        for _email, _nm in _email_map.items():
            _rpts     = _dr_df_x[_dr_df_x['_mgr_email_norm'] == _email]
            _dr_total = int((_rpts['Capacity Role'] != 'Other').sum())
            _own_row  = _staff[_staff['Work Email'].astype(str).str.strip().str.lower() == _email]
            _start    = pd.to_datetime(
                _own_row['Start Date'].iloc[0] if not _own_row.empty and 'Start Date' in _own_row.columns else pd.NaT,
                errors='coerce'
            )
            _pod_v = str(_own_row['POD'].iloc[0]) if not _own_row.empty else ''
            _by_email[_email] = {
                'name':       _nm,
                'dr_total':   _dr_total,
                'email':      _email,
                'start_date': _start,
                'pod':        _pod_v,
            }
        return _by_email

    by_principal_acct_email = _build_supervisor_email_map('Principal Accountant')
    by_acctmgr_email        = _build_supervisor_email_map('Acct. Manager')
    by_sracctmgr_email      = _build_supervisor_email_map('Sr. Acct. Manager')

    # ── General Accountants → no direct reports, just identity + start date ────
    _ga_jt_lower = active_pods['Job title'].astype(str).str.lower().str.strip()
    _ga_staff    = active_pods[_ga_jt_lower.str.contains('general accountant', na=False)]
    by_ga_email = {}
    by_lead_email = {}   # GA / GA II who DO have direct reports -> Sr-style HC (own role + reports), used by the Sr waterfall
    for _, _r in _ga_staff.iterrows():
        _email = str(_r.get('Work Email', '')).strip().lower()
        if not _email or _email in ('nan', 'none'):
            continue
        _nm = str(_r.get('Full name', '')).strip()
        _ga_start = pd.to_datetime(_r.get('Start Date', pd.NaT), errors='coerce')
        _ga_pod   = str(_r.get('POD', '')).strip()
        _ga_rpts  = _all_active_cap[_all_active_cap['_mgr_email_norm'] == _email]
        _ga_dr    = int((_ga_rpts['Capacity Role'] != 'Other').sum())
        by_ga_email[_email] = {
            'name':       _nm,
            'dr_total':   _ga_dr,      # most GAs manage nobody; a lead GA / GA II can have reports
            'email':      _email,
            'start_date': _ga_start,
            'pod':        _ga_pod,
        }
        if _ga_dr > 0:
            _lead_roles = _ga_rpts['Capacity Role'].value_counts().to_dict()
            _lead_roles['General Accountant'] = _lead_roles.get('General Accountant', 0) + 1   # the lead themselves
            by_lead_email[_email] = {
                'total':      _ga_dr + 1,
                'dr_total':   _ga_dr,
                'by_role':    _lead_roles,
                'managers':   int(_ga_rpts['Capacity Role'].isin({'Principal Accountant', 'Acct. Manager', 'Sr. Acct. Manager'}).sum()),
                'email':      _email,
                'start_date': _ga_start,
                'pod':        _ga_pod,
                'name':       _nm,
            }

    # ── Attrited (non-active) employees — kept so the Employee Level tab
    # can surface them with a "<role> Att" suffix, indicating they are no
    # longer productively available. We only include people who had a POD
    # and a Capacity-mapped role at some point; otherwise the list balloons
    # with support / corporate headcount unrelated to capacity planning.
    attrited_raw = df[~df['Worker Status'].astype(str).str.lower().isin(['active', 'ready to start'])].copy()
    if not attrited_raw.empty:
        _att_pod_mask = attrited_raw['Department unit'].astype(str).str.strip().str.lower().str.startswith('pod')
        attrited_pods = attrited_raw[_att_pod_mask].copy()
        attrited_pods['Capacity Role'] = (
            attrited_pods['Job title'].astype(str).str.lower().str.strip()
            .map(_HC_ROLE_MAP).fillna('Other')
        )
        attrited_pods['POD'] = attrited_pods['Department unit'].astype(str).str.strip().str.title().apply(_canon_pod)
        attrited_pods = attrited_pods[attrited_pods['Capacity Role'].isin(
            ['Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant']
        )]
        attrited_detail = attrited_pods[['Full name', 'Work Email', 'Job title',
                                         'Capacity Role', 'POD', 'Worker Status']].copy()
    else:
        attrited_detail = pd.DataFrame(columns=[
            'Full name', 'Work Email', 'Job title', 'Capacity Role', 'POD', 'Worker Status'
        ])

    # ── Super Pod groups — the PODs in each Sr. Accounting Manager's full
    # downline (direct + indirect reports via Manager email chain). SAMs
    # themselves are tagged under a non-POD department (e.g. "Delivery"), so
    # this must walk the FULL active roster (not the pod-only subset) —
    # confirmed with the user (2026-09-14): "Super Pod" = all PODs under one
    # SAM, not a lettered POD split. ─────────────────────────────────────────
    sam_pod_groups = {}
    _all_active_roles = (
        active['Job title'].astype(str).str.lower().str.strip()
        .map(_HC_ROLE_MAP).fillna('Other')
    )
    _sam_rows_idx = active.index[_all_active_roles == 'Sr. Acct. Manager']
    if len(_sam_rows_idx):
        _email_norm_all = active['Work Email'].astype(str).str.strip().str.lower()
        _mgr_norm_all    = active['Manager email'].astype(str).str.strip().str.lower()
        _by_mgr_children = {}
        for _idx in active.index:
            _by_mgr_children.setdefault(_mgr_norm_all.loc[_idx], []).append(_idx)

        def _downline_indices(root_email):
            seen, stack, out = set(), [root_email], []
            while stack:
                e = stack.pop()
                for _ci in _by_mgr_children.get(e, []):
                    if _ci in seen:
                        continue
                    seen.add(_ci)
                    out.append(_ci)
                    stack.append(_email_norm_all.loc[_ci])
            return out

        for _idx in _sam_rows_idx:
            _sam_name  = str(active.loc[_idx, 'Full name']).strip()
            _sam_email = _email_norm_all.loc[_idx]
            if not _sam_email or _sam_name.lower() in ('', 'nan'):
                continue
            _dl_idx  = _downline_indices(_sam_email)
            _dl_pods = {
                _canon_pod(str(active.loc[_di, 'Department unit']).strip())
                for _di in _dl_idx
                if str(active.loc[_di, 'Department unit']).strip().lower().startswith('pod')
            }
            if _dl_pods:
                sam_pod_groups[_sam_name] = sorted(_dl_pods)

    return {
        'by_role':        by_role,
        'by_pod_role':    by_pod_role,
        'by_sr':          by_sr,
        'by_sr_norm':     by_sr_norm,
        'by_sr_email':    by_sr_email,
        'by_am_email':          by_principal_acct_email,  # kept for back-compat — Assistant Manager merged into Principal Accountant
        'by_principal_acct_email': by_principal_acct_email,
        'by_acctmgr_email':        by_acctmgr_email,
        'by_sracctmgr_email':      by_sracctmgr_email,
        'by_ga_email':    by_ga_email,    # General Accountants (dr_total > 0 only for lead GAs)
        'by_lead_email':  by_lead_email,  # lead GA / GA II with direct reports (Sr-style HC)
        'total':          total,
        'acct_managers':        n_acct_mgr,
        'asst_managers':        n_principal_acct,  # kept for back-compat — now Principal Accountant count
        'principal_accountants': n_principal_acct,
        'sr_acct_managers':      n_sr_acct_mgr,
        'mgr_total':      n_mgr_total,
        'mgr_by_pod':     mgr_by_pod,
        'mix_pct':        mix_pct,
        'detail':         active_pods[
            [c for c in ['Full name', 'Work Email', 'Job title', 'Capacity Role', 'POD',
                         'Start Date', 'Last Working Day']
             if c in active_pods.columns]
        ],
        'attrited_detail': attrited_detail,
        'employees':       employees,   # [{email,name,role,pod,start_date,last_working_day}] — all pods, all statuses
        'sam_pod_groups':  sam_pod_groups,  # {SAM full name: sorted[POD labels in their full downline]}
    }


# ==========================================
# LOADING OVERLAY + UX HELPERS
# ==========================================
def _loading_overlay(container, step_name: str, icon: str, stage: int, total: int, message: str):
    """Render a full-screen loading overlay with live progress. Call repeatedly to update."""
    pct = int(stage / max(total, 1) * 100)
    done = pct >= 100
    bar_color   = "#22c55e" if done else "#3b82f6"
    bar_color2  = "#16a34a" if done else "#6366f1"
    bottom_text = "✅ All done! Click <b>Continue</b> below." if done else f"{pct}% — Please wait…"
    container.markdown(f"""
<div style="
    position:fixed;top:0;left:0;width:100%;height:100%;
    z-index:999999;background:rgba(15,23,42,0.88);
    display:flex;align-items:center;justify-content:center;
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
  <div style="
    background:#fff;border-radius:20px;padding:52px 60px;
    min-width:480px;max-width:560px;text-align:center;
    box-shadow:0 32px 80px rgba(0,0,0,0.45);">
    <div style="font-size:48px;margin-bottom:18px;">{icon}</div>
    <h2 style="margin:0 0 10px;color:#0f172a;font-size:22px;font-weight:700;">{step_name}</h2>
    <p style="color:#475569;margin:0 0 28px;font-size:15px;min-height:22px;">{message}</p>
    <div style="background:#e2e8f0;border-radius:999px;height:10px;overflow:hidden;margin-bottom:12px;">
      <div style="background:linear-gradient(90deg,{bar_color},{bar_color2});
        height:100%;width:{pct}%;border-radius:999px;"></div>
    </div>
    <p style="color:#94a3b8;font-size:13px;margin:0;" id="ov-bottom">{bottom_text}</p>
  </div>
</div>""", unsafe_allow_html=True)


def _df_height(n_rows: int, min_h: int = 150, max_h: int = 700, row_px: int = 35) -> int:
    """Compute an appropriate st.dataframe height for n_rows rows."""
    return min(max_h, max(min_h, 38 + n_rows * row_px))


def _inject_scroll_reset():
    """Inject JS to smoothly scroll the Streamlit main panel to the top."""
    st.markdown("""<script>
setTimeout(function(){
    var d = window.parent.document;
    var m = d.querySelector('section[data-testid="stMain"]') || d.querySelector('section.main');
    if(m) m.scrollTo({top:0, behavior:'smooth'});
}, 350);
</script>""", unsafe_allow_html=True)


# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Capacity & FTE Projections", layout="wide", initial_sidebar_state="collapsed")

# ── Global layout CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Remove Streamlit's default max-width so the app uses the full browser window */
.main .block-container {
    max-width: 100% !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    padding-top: 1rem !important;
}
/* Horizontal-scrollable tab bars everywhere (main + nested) */
div[data-testid="stTabs"] > div:first-child {
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    scrollbar-width: auto;
    scrollbar-color: #888 #2a2a2a;
    -webkit-overflow-scrolling: touch;
    gap: 0 !important;
    padding-bottom: 4px !important;
}
div[data-testid="stTabs"] > div:first-child::-webkit-scrollbar {
    height: 5px;
}
div[data-testid="stTabs"] > div:first-child::-webkit-scrollbar-thumb {
    background: #888;
    border-radius: 4px;
}
div[data-testid="stTabs"] > div:first-child > button {
    white-space: nowrap !important;
    flex-shrink: 0 !important;
    min-width: fit-content !important;
    min-height: 42px !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    font-size: 0.88rem !important;
    cursor: pointer !important;
}
/* Dataframes fill available width */
[data-testid="stDataFrame"] > div { width: 100% !important; }
/* Tighten expander padding to save vertical space */
[data-testid="stExpander"] > details > summary {
    padding-top: 0.4rem !important;
    padding-bottom: 0.4rem !important;
}

/* ── Sidebar scroll fix ─────────────────────────────────────────────────
   Force the sidebar to be fully scrollable with the mouse wheel no matter
   how tall the content is. Without this, Streamlit sometimes traps scroll
   events on buttons/dividers and only arrow keys can move the view. */
section[data-testid="stSidebar"] {
    overflow-y: auto !important;
    overflow-x: hidden !important;
}
section[data-testid="stSidebar"] > div:first-child {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding-bottom: 3rem !important;   /* breathing room at the bottom */
    -webkit-overflow-scrolling: touch;
    scrollbar-width: thin;
    scrollbar-color: #888 transparent;
}
section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
    width: 8px;
}
section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
    background: #888;
    border-radius: 4px;
}
/* Make sidebar buttons slightly tighter so more fit on short screens */
section[data-testid="stSidebar"] .stButton > button {
    padding: 0.35rem 0.6rem !important;
    min-height: 2rem !important;
    font-size: 0.86rem !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    margin-bottom: 0.25rem !important;
}
</style>
""", unsafe_allow_html=True)

_h_col, _v_col = st.columns([8, 1])
with _h_col:
    st.title("📊 Capacity Planning & FTE Projections")
    st.markdown("Operational projection integrating learning curves, automations, financial savings, and cascade adjustments.")
with _v_col:
    st.markdown(
        f"<div style='text-align:right; padding-top:18px;'>"
        f"<span style='background:#1f77b4; color:white; padding:4px 10px; "
        f"border-radius:12px; font-size:0.78rem; font-weight:600; "
        f"letter-spacing:0.5px;'>{APP_VERSION}</span></div>",
        unsafe_allow_html=True,
    )

# ── GLOSSARY OVERLAY ──────────────────────────────────────────────────────────
if st.session_state.get('_show_glossary', False):
    # ── Define all glossary entries ──────────────────────────────────────────
    _GLOSSARY = [
        # ── GENERAL ──────────────────────────────────────────────────────────
        ("General", "Network Days",
         "Working days in the selected period (Mon–Fri, excluding configured holidays).",
         "=NETWORKDAYS(start, end) − holidays"),
        ("General", "Base Month",
         "The reference month from which projections are calculated.",
         "User-selected in Global Parameters"),
        ("General", "FTE (Full-Time Equivalent)",
         "Represents one full-time employee's monthly workload.",
         "Final Hours ÷ (Network Days × 7.5 hrs/day)"),
        ("General", "AHT (Average Handle Time)",
         "Average minutes to process or review one ticket/task.",
         "Σ(time per closed ticket) ÷ count of closed tickets"),
        ("General", "MRR (Monthly Recurring Revenue)",
         "Monthly revenue collected from a client.",
         "From volume file / HubSpot CRM"),

        # ── HEADCOUNT ────────────────────────────────────────────────────────
        ("Headcount (HC)", "Active HC",
         "Employees with Worker Status = 'Active' in the HC Weekly Report.",
         "HC file: Worker Status == 'Active'"),
        ("Headcount (HC)", "Productive Roles",
         "Roles counted toward billable/productive capacity: Accountant I, II, General Accountant, Sr. Accountant.",
         "Excludes Principal Accountant, Accounting Manager and Sr. Accounting Manager"),
        ("Headcount (HC)", "Manager Roles",
         "Principal Accountant (formerly Assistant Manager), Accounting Manager and Sr. Accounting Manager — pure "
         "supervisors with span of control, tracked separately, not in productive headcount.",
         "HC file: Job Title matches a supervisor tier"),
        ("Headcount (HC)", "Direct Reports",
         "Active productive employees whose Manager Email = Sr. Accountant's Work Email.",
         "HC file: COUNT WHERE Manager Email = Sr. Email AND Worker Status = 'Active'"),
        ("Headcount (HC)", "Attrited",
         "Employees no longer active. Shown in Employee Level tab with '- Alert Relocate' suffix.",
         "HC file: Worker Status ≠ 'Active'"),
        ("Headcount (HC)", "Tenure",
         "Time elapsed since the employee's Start Date in the HC file.",
         "TODAY() − Start Date → formatted as X Yrs, X Mo, X Days"),

        # ── CAPACITY ─────────────────────────────────────────────────────────
        ("Capacity", "Capacity Processing Hours",
         "Hours assigned to processing tasks for a client in the volume file.",
         "Volume file column: 'Capacity Processing Hours'  (processor = employee email, col D)"),
        ("Capacity", "Capacity Reviewing Hours",
         "Hours assigned to reviewing / QA tasks for a client in the volume file.",
         "Volume file column: 'Capacity reviewing hours'  (reviewer = employee email, col F)"),
        ("Capacity", "Productive Hours",
         "Total billable client-facing hours for an employee or client.",
         "= Capacity Processing Hours + Capacity Reviewing Hours"),
        ("Capacity", "Base Hours",
         "Projected required hours before any cascade adjustments are applied.",
         "= (Closed Tickets × AHT) ÷ 60  ×  shrinkage factor"),
        ("Capacity", "Shrinkage",
         "Difference between Base Hours and Productive Hours — accounts for non-billable activity within capacity.",
         "= Base Hours − Productive Hours"),
        ("Capacity", "Final Hours",
         "Net required hours after all cascade adjustments (automations, new clients, churn, manual).",
         "= Base Hours − Auto Savings − Churn + New Clients + Adj(+) − Adj(−)"),
        ("Capacity", "Final FTEs",
         "Number of full-time equivalents needed to cover Final Hours.",
         "= Final Hours ÷ (Network Days × 7.5)"),

        # ── WATERFALL / CASCADE ───────────────────────────────────────────────
        ("Waterfall", "Automation Savings (Hrs)",
         "Hours eliminated through confirmed process automations.",
         "= Base Hours × automation reduction %  (confirmed rows only)"),
        ("Waterfall", "New Customer Hours",
         "Additional hours for clients whose Go Live date falls in the projection month.",
         "= Σ Base Hours of clients with Go Live in month M"),
        ("Waterfall", "Confirmed Churn (Hrs)",
         "Hours removed for clients whose Final Service Date falls in the projection month.",
         "= Σ Base Hours of clients with FSD in month M"),
        ("Waterfall", "Manual Adjustments (+/−)",
         "Ad-hoc hour additions or reductions confirmed by the user in Step 2.",
         "User-entered and confirmed in Step 2 — Efficiency Initiatives"),
        ("Waterfall", "Cost Saving ($)",
         "Dollar value of hours saved through automations.",
         "= (Auto Saving Hrs ÷ FTE Hours) × Role Monthly Cost"),

        # ── SR. RATIOS ────────────────────────────────────────────────────────
        ("Sr. Ratios", "Total Hours",
         "Gross available hours for the Sr. Accountant in the period.",
         "= 7.5 hrs/day × Network Days"),
        ("Sr. Ratios", "Ops Rhythm Hours",
         "Hours consumed by operational activities (meetings, 1:1s, SOP reviews, etc.).",
         "= (35.0 fixed + 1.5 × Direct Reports) × (Network Days ÷ 20)\n"
         "Fixed (35 hrs/month base): Morning dashboard (8.3) + EOD review (5.0) + "
         "Weekly metrics (5.3) + Weekly team meeting (8.0) + Bi-weekly AM review (8.0) + Quarterly QBR (0.3)\n"
         "Variable: 1:1 per DR = 0.5 hr/DR/month · SOP review per DR = 1.0 hr/DR/month"),
        ("Sr. Ratios", "Productive Capacity",
         "Hours available for client work after ops rhythm obligations are subtracted.",
         "= Total Hours − Ops Rhythm Hours"),
        ("Sr. Ratios", "Remaining Hours",
         "Unused productive capacity after actual client hours are accounted for.",
         "= Productive Capacity − Productive Hours"),
        ("Sr. Ratios", "% Remaining",
         "Proportion of productive capacity still available.",
         "= (Remaining Hours ÷ Productive Capacity) × 100"),
        ("Sr. Ratios", "Status — 🟢 Available",
         "Sr. has meaningful capacity headroom.",
         "% Remaining > +7%"),
        ("Sr. Ratios", "Status — ✅ On Track",
         "Sr. is within the healthy utilisation band.",
         "−7% ≤ % Remaining ≤ +7%"),
        ("Sr. Ratios", "Status — 🔴 Potential Burnout",
         "Client hours exceed productive capacity — Sr. lacks time to cover all activities.",
         "% Remaining < −7%"),
        ("Sr. Ratios", "Ideal Direct Reports",
         "Target range for healthy team span-of-control.",
         "7 – 9 direct reports"),
        ("Sr. Ratios", "Ideal Clients Assigned",
         "Target range for manageable client portfolio per Sr.",
         "3 – 5 clients"),

        # ── RECONCILIATION ────────────────────────────────────────────────────
        ("Reconciliation", "In Both",
         "Client exists in both the volume file and HubSpot — data is reconciled.",
         "MATCH on normalised client name (lowercase, trimmed whitespace)"),
        ("Reconciliation", "Only in HubSpot",
         "Client found in HubSpot CRM but absent from the volume file.",
         "Active lifecycle + has POD + not in volume file baseline"),
        ("Reconciliation", "Only in Volume",
         "Client found in the volume file but absent from HubSpot.",
         "In volume baseline + not matched to any active HubSpot record"),
        ("Reconciliation", "Lifecycle Status",
         "HubSpot field indicating client relationship stage (Client, Onboarding, etc.). "
         "Churn/blank/NA statuses are excluded from reconciliation.",
         "HubSpot CRM export field"),

        # ── FINANCIAL ────────────────────────────────────────────────────────
        ("Financial", "Margin ($)",
         "Revenue minus team cost for a client or Sr. portfolio.",
         "= MRR − (Σ Role FTEs × Role Monthly Cost)"),
        ("Financial", "Margin (%)",
         "Margin as a percentage of MRR.",
         "= (Margin $ ÷ MRR) × 100"),
        ("Financial", "Revenue per FTE",
         "MRR divided by total FTEs serving that client / Sr. portfolio.",
         "= MRR ÷ Total FTEs"),
    ]

    _gl_df = pd.DataFrame(_GLOSSARY, columns=["Section", "Term", "Definition", "Formula / Source"])

    with st.expander("❓ Help & Glossary — All Terms, Formulas & Calculations", expanded=True):
        # Section filter
        _gl_sections = ["All"] + sorted(_gl_df["Section"].unique().tolist())
        _gl_sec_sel  = st.selectbox("Filter by section", _gl_sections, key="_gl_sec_sel")
        _gl_view     = _gl_df if _gl_sec_sel == "All" else _gl_df[_gl_df["Section"] == _gl_sec_sel]

        st.dataframe(
            _gl_view,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Section":         st.column_config.TextColumn("Section",          width="small"),
                "Term":            st.column_config.TextColumn("Term",             width="medium"),
                "Definition":      st.column_config.TextColumn("Definition",       width="large"),
                "Formula / Source":st.column_config.TextColumn("Formula / Source", width="large"),
            }
        )

        # ── Export to Excel ──────────────────────────────────────────────────
        _gl_buf = BytesIO()
        with pd.ExcelWriter(_gl_buf, engine='openpyxl') as _gl_xw:
            _gl_df.to_excel(_gl_xw, sheet_name='Glossary', index=False)
            _ws = _gl_xw.sheets['Glossary']
            # Column widths
            for _col, _w in zip(['A','B','C','D'], [18, 28, 60, 60]):
                _ws.column_dimensions[_col].width = _w
            # Header bold
            from openpyxl.styles import Font, PatternFill, Alignment
            _hdr_fill = PatternFill("solid", fgColor="1F3864")
            for _cell in _ws[1]:
                _cell.font      = Font(bold=True, color="FFFFFF")
                _cell.fill      = _hdr_fill
                _cell.alignment = Alignment(wrap_text=True)
            # Body wrap
            for _row in _ws.iter_rows(min_row=2):
                for _cell in _row:
                    _cell.alignment = Alignment(wrap_text=True, vertical='top')

        st.download_button(
            label="📥 Download Glossary (.xlsx)",
            data=_gl_buf.getvalue(),
            file_name="Capacity_Planning_Glossary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="_gl_download",
        )
        if st.button("✕ Close", key="_gl_close"):
            st.session_state['_show_glossary'] = False
            st.rerun()

# ── Sidebar — quick-jump navigation ───────────────────────────────────────────
with st.sidebar:
    st.markdown("## Navigation")
    st.caption("Click to jump to a section")

    _nav_sections = [
        ("📂 Data Load & Filters",         0),
        ("📊 Volume & AHT",                1),
        ("🧠 AI Prediction",               2),
        ("🔄 Recon",                        3),
        ("📊 Actual Hours",                4),
    ]
    st.markdown("**Main Tabs**")
    for _nav_label, _nav_idx in _nav_sections:
        if st.button(_nav_label, key=f"_nav_main_{_nav_idx}", use_container_width=True):
            st.session_state['_nav_tab_idx'] = _nav_idx
            st.rerun()

    st.divider()
    st.markdown("**Within Data Load**")

    # Step anchors — use JS scroll to the matching header element
    import streamlit.components.v1 as _stc_nav

    _step_anchors = [
        ("⚙️ Step 1 — Base Math",     "STEP 1"),
        ("🔧 Step 2 — Simulator",      "STEP 2"),
        ("📊 Step 3 — Dashboards",     "STEP 3"),
        ("📐 Step 4 — Scenario",       "STEP 4"),
    ]
    for _sa_label, _sa_text in _step_anchors:
        if st.button(_sa_label, key=f"_nav_{_sa_text.replace(' ','_')}", use_container_width=True):
            # Switch to tab1 (Data Load), then scroll to the step header via JS
            st.session_state['_nav_tab_idx'] = 0
            st.session_state['_nav_scroll_to'] = _sa_text
            st.rerun()

    # Inject scroll JS if a scroll target is queued
    if '_nav_scroll_to' in st.session_state:
        _scroll_text = st.session_state.pop('_nav_scroll_to')
        _stc_nav.html(f"""<script>
        setTimeout(function(){{
            var els = window.parent.document.querySelectorAll('h3, h4, .stMarkdown');
            for (var i = 0; i < els.length; i++) {{
                if (els[i].innerText && els[i].innerText.includes('{_scroll_text}')) {{
                    els[i].scrollIntoView({{behavior:'smooth', block:'start'}});
                    break;
                }}
            }}
        }}, 400);
        </script>""", height=0)

    st.divider()
    st.markdown("**Quick Actions**")
    if st.button("🔄 Clear Cache & Reload", key="_nav_clear_cache", use_container_width=True):
        for _ck in ['df_clean', 'df_clients_unique', 'calc_data', 'final_dashboards',
                    '_cascade_export_buf_ideal', '_cascade_export_buf_real']:
            st.session_state.pop(_ck, None)
        st.rerun()

    # Show data status
    st.divider()
    st.markdown("**Status**")
    _sb_data_ok  = "df_clean"       in st.session_state
    _sb_calc_ok  = "calc_data"      in st.session_state
    _sb_dash_ok  = "final_dashboards" in st.session_state
    st.markdown(f"Data loaded: {'✅' if _sb_data_ok else '❌'}")
    st.markdown(f"Step 1 done: {'✅' if _sb_calc_ok else '❌'}")
    st.markdown(f"Step 3 done: {'✅' if _sb_dash_ok else '❌'}")
    _sb_ideal_ok = bool(st.session_state.get('_cascade_export_buf_ideal'))
    _sb_real_ok  = bool(st.session_state.get('_cascade_export_buf_real'))
    st.markdown(f"Export Ideal: {'✅' if _sb_ideal_ok else '⬜'}")
    st.markdown(f"Export Real:  {'✅' if _sb_real_ok  else '⬜'}")

# --- GENERATE MONTHS: previous month (base) + 6 forward ---
# Starting from last month means the first column is always the reference/base month
# (e.g. if today is March, columns are: Feb, Mar, Apr, May, Jun, Jul)
_actual_today   = datetime.today()
_prev_month_dt  = _actual_today.replace(day=1) - relativedelta(months=1)

# Read user-selected base month/year from session state (set in Master Database expander)
_sel_base_month = st.session_state.get('base_month_sel', _prev_month_dt.month)
_sel_base_year  = st.session_state.get('base_year_sel',  _prev_month_dt.year)

# Derive `today` so that offset -1 always points to the user-chosen base month
_base_date = datetime(_sel_base_year, _sel_base_month, 15)  # mid-month avoids edge cases
today = _base_date + relativedelta(months=1)

_month_offsets   = list(range(-1, 6))   # -1=base month, 0=month after base, 1..5=forward
meses_proyeccion = [(today + relativedelta(months=off)).strftime("%B %Y") for off in _month_offsets]
roles_permitidos = ["Accountant I", "Accountant II", "General Accountant", "Sr. Accountant"]

_APPROVED_COUNTRIES = {'backfill', 'incremental'}   # HC-report placeholders: approved positions, not hired yet


def _build_exec_summary(exec_df, hc, sel_pods, meses, month_offsets, today_ref):
    """Copy-paste executive summary (English): current month -> last projected month."""
    if exec_df is None or exec_df.empty or not meses:
        return None
    cur_label = datetime.now().strftime("%B %Y")
    i0 = meses.index(cur_label) if cur_label in meses else min(1, len(meses) - 1)
    i1 = len(meses) - 1
    sub = exec_df.iloc[i0:i1 + 1]

    def _m(col):
        return float(pd.to_numeric(sub[col], errors='coerce').fillna(0).sum()) if col in sub.columns else 0.0

    new_n, new_mrr = int(round(_m("New Clients (Go Live)"))), _m("New MRR ($)")
    out_n, out_mrr = int(round(_m("Clients Ending (#)"))), _m("Lost MRR (Churn) ($)")
    req0 = float(exec_df.iloc[i0].get("Total FTEs", 0) or 0)
    req1 = float(exec_df.iloc[i1].get("Total FTEs", 0) or 0)
    mon0, mon1 = meses[i0].split()[0][:3], meses[i1].split()[0][:3]
    yr0, yr1 = meses[i0].split()[-1], meses[i1].split()[-1]

    hired = approved = None
    emps = list((hc or {}).get('employees') or [])
    if emps and 'country' in emps[0]:
        if sel_pods:
            _sel = {str(p).lower().replace(' ', '').strip() for p in sel_pods}
            emps = [e for e in emps if str(e['pod']).lower().replace(' ', '').strip() in _sel]
        m_start = pd.Timestamp((today_ref + relativedelta(months=month_offsets[i1])).replace(day=1).date())
        m_end   = pd.Timestamp((m_start + relativedelta(months=1) - relativedelta(days=1)).date())
        _roles  = ('Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant')
        _is_appr = lambda e: str(e.get('country', '')).strip().lower() in _APPROVED_COUNTRIES
        _h = _compute_dynamic_hc([e for e in emps if not _is_appr(e)], m_start, m_end)
        _a = _compute_dynamic_hc([e for e in emps if _is_appr(e)], m_start, m_end)
        hired    = sum(float(_h.get(r, 0) or 0) for r in _roles)
        approved = sum(float(_a.get(r, 0) or 0) for r in _roles)

    lines = [
        f"{mon0} {yr0} - {mon1} {yr1}",
        f"We have {new_n} new clients with ${new_mrr:,.0f} MRR and {out_n} clients leaving the company, representing ${out_mrr:,.0f} MRR.",
        f"Our required headcount goes from {req0:,.0f} heads in {mon0} to {req1:,.0f} in {mon1}.",
    ]
    if hired is not None:
        lines.append(f"We have {hired:,.0f} hired and {approved:,.0f} approved for {mon1}.")
    return "\n".join(lines)


def _render_exec_summary(exec_df, hc, sel_pods):
    _txt = _build_exec_summary(exec_df, hc, sel_pods, meses_proyeccion, _month_offsets, today)
    if not _txt:
        return
    st.markdown("#### 📝 Executive Summary")
    try:
        st.code(_txt, language=None, wrap_lines=True)
    except TypeError:
        st.code(_txt, language=None)


def _compute_dynamic_hc(emp_list, m_start, m_end):
    """
    Compute fractional FTE per Capacity Role for month [m_start, m_end].

    Rules:
    - Productive start = Start Date + 14 days (Ramp Up grace period).
      If Start Date is NaT the employee is assumed fully productive.
    - End = Last Working Day (Ramp Down). If NaT the employee is still active.
    - FTE per employee = busday_count(eff_start, eff_end+1)
                         / busday_count(m_start,  m_end+1)
      clamped to [0.0, 1.0].

    Returns dict {role: total_fte} — only roles with FTE > 0.
    """
    from collections import defaultdict
    role_fte = defaultdict(float)
    try:
        total_bdays = int(np.busday_count(
            m_start.date(), (m_end + pd.Timedelta(days=1)).date()
        ))
    except Exception:
        total_bdays = 21   # safe fallback
    if total_bdays <= 0:
        return {}
    for emp in emp_list:
        sd  = emp.get('start_date')
        lwd = emp.get('last_working_day')
        # Ramp Up: productive from Start Date + 14 days
        if pd.notna(sd):
            ramp_start = sd + pd.Timedelta(days=14)
        else:
            ramp_start = m_start   # no date → assume fully active
        eff_start = max(m_start, ramp_start)
        # Ramp Down: last day active = last_working_day (NaT → still active)
        eff_end = min(m_end, lwd) if pd.notna(lwd) else m_end
        if eff_start > eff_end:
            continue   # not active at all this month
        try:
            work_bdays = int(np.busday_count(
                eff_start.date(), (eff_end + pd.Timedelta(days=1)).date()
            ))
        except Exception:
            continue
        fte = max(0.0, min(1.0, work_bdays / total_bdays))
        if fte > 0:
            role_fte[emp['role']] += fte
    return dict(role_fte)


def _insert_rid_after_client(df):
    """Move or insert Record ID column immediately after Client column."""
    if 'record_id' not in df.columns and 'Record ID' not in df.columns:
        return df
    rid_col = 'Record ID' if 'Record ID' in df.columns else 'record_id'
    if 'Client' not in df.columns:
        return df
    cols = [c for c in df.columns if c != rid_col]
    idx  = cols.index('Client') + 1
    cols.insert(idx, rid_col)
    return df[cols]


def _build_proj_export_df(pdata):
    """Tabular MRR Forecast summary (M3-M7) from _projection_data dict.
    Defined at module level so it's available from @st.fragment callbacks
    without depending on a prior full-page run of the Step 3 export block.
    """
    if not pdata:
        return pd.DataFrame()
    _rows = []
    for _pmi in sorted(pdata.keys()):   # 2..5 → M3..M6
        _pd_i  = pdata[_pmi]
        _hbr   = _pd_i.get('hc_by_role') or {}
        _ahbr  = _pd_i.get('actual_hc_by_role') or {}
        # Tasks HC — executor roles only (AC1 + AC2 + GA), excludes Sr. and Managers
        # Required = current month required + forecast additions (true future demand)
        _t_curr_req  = _pd_i.get('current_required_tasks_hc') or 0
        _t_addition  = (_hbr.get('Accountant I') or 0) + (_hbr.get('Accountant II') or 0) + (_hbr.get('General Accountant') or 0)
        _t_req       = _t_curr_req + _t_addition
        _t_hired     = ((_ahbr.get('Accountant I') or 0) + (_ahbr.get('Accountant II') or 0) + (_ahbr.get('General Accountant') or 0)) if _ahbr.get('Accountant I') is not None else None
        _t_delta     = (_t_hired - _t_req) if _t_hired is not None else None
        _rows.append({
            'Month':                          f'M{_pmi + 1}',
            'Forecasted MRR Growth ($)':      _pd_i.get('forecasted_mrr_growth'),
            'HC — Accountant I':              _hbr.get('Accountant I'),
            'HC — Accountant II':             _hbr.get('Accountant II'),
            'HC — General Accountant':        _hbr.get('General Accountant'),
            'HC — Sr. Accountant':            _hbr.get('Sr. Accountant'),
            'Tasks HC Required':              _t_req,
            'Tasks HC Hired':                 _t_hired,
            'Δ Tasks HC (Over/Under)':        _t_delta,
        })
    return pd.DataFrame(_rows)


def _get_srs_emails_with_clients():
    """Return the set of emails that have assigned clients (from srs sheet).
    Tries 4 fallback sources so we work even if session_state cache is stale:
      1. _srs_rid_email_map dict
      2. _srs_sheet_raw cached DataFrame
      3. _vol_file_bytes (cached vol file)
      4. main_data_upload widget (live uploaded file)
    """
    # Source 1: session_state map
    srs_map = st.session_state.get('_srs_rid_email_map', {}) or {}
    if srs_map:
        return set(str(v).strip().lower() for v in srs_map.values() if '@' in str(v))
    # Source 2: cached srs sheet
    srs_df = st.session_state.get('_srs_sheet_raw', pd.DataFrame())
    if hasattr(srs_df, 'empty') and not srs_df.empty:
        _scol = {str(c).lower().strip(): c for c in srs_df.columns}
        _e_c = _scol.get('email')
        if _e_c:
            emails = {str(e).strip().lower() for e in srs_df[_e_c] if '@' in str(e)}
            if emails:
                return emails
    # Source 3/4: vol bytes (cached) or live uploader widget
    vol_bytes = st.session_state.get('_vol_file_bytes', None)
    if not vol_bytes:
        live_up = st.session_state.get('main_data_upload', None)
        if live_up is not None:
            try:
                live_up.seek(0)
                vol_bytes = live_up.read()
                live_up.seek(0)
                st.session_state['_vol_file_bytes'] = vol_bytes
            except Exception:
                pass
    if vol_bytes:
        try:
            from io import BytesIO as _BIO_l
            _xln = pd.ExcelFile(_BIO_l(vol_bytes))
            if 'srs' in _xln.sheet_names:
                _srs_now = pd.read_excel(_BIO_l(vol_bytes), sheet_name='srs')
                _srs_now.columns = _srs_now.columns.astype(str).str.strip()
                _scol = {str(c).lower().strip(): c for c in _srs_now.columns}
                _e_c = _scol.get('email')
                if _e_c:
                    return {str(e).strip().lower() for e in _srs_now[_e_c] if '@' in str(e)}
        except Exception:
            pass
    return set()


def _get_srs_rid_email_map():
    """Return {record_id (clean str): email} from the srs sheet — same 4-source
    fallback chain as `_get_srs_emails_with_clients`, but keeping the record_id
    key (needed to cross-reference MRR/client name/status). This matters for
    clients that have no volume rows yet (e.g. still Onboarding) — they have
    no 'Sr. Accountant' value in df_clean, so the srs sheet is the ONLY place
    that knows who they're assigned to."""
    srs_map = st.session_state.get('_srs_rid_email_map', {}) or {}
    if srs_map:
        return {str(k).strip(): str(v).strip().lower() for k, v in srs_map.items() if '@' in str(v)}

    def _extract(srs_df):
        srs_df = srs_df.copy()
        srs_df.columns = srs_df.columns.astype(str).str.strip()
        _scol = {str(c).lower().strip(): c for c in srs_df.columns}
        _e_c = _scol.get('email')
        _r_c = next((srs_df.columns[i] for i, c in enumerate(srs_df.columns)
                     if 'hubspot' in str(c).lower() and 'id' in str(c).lower()), None)
        if not _e_c or not _r_c:
            return {}
        _rid_clean = _clean_record_id(srs_df[_r_c])
        _out = {}
        for _rid_v, _email_v in zip(_rid_clean, srs_df[_e_c].astype(str).str.strip().str.lower()):
            if _rid_v and '@' in _email_v:
                _out.setdefault(_rid_v, _email_v)
        return _out

    srs_df = st.session_state.get('_srs_sheet_raw', pd.DataFrame())
    if hasattr(srs_df, 'empty') and not srs_df.empty:
        _out = _extract(srs_df)
        if _out:
            return _out

    vol_bytes = st.session_state.get('_vol_file_bytes', None)
    if not vol_bytes:
        live_up = st.session_state.get('main_data_upload', None)
        if live_up is not None:
            try:
                live_up.seek(0)
                vol_bytes = live_up.read()
                live_up.seek(0)
                st.session_state['_vol_file_bytes'] = vol_bytes
            except Exception:
                pass
    if vol_bytes:
        try:
            from io import BytesIO as _BIO_r
            _xln = pd.ExcelFile(_BIO_r(vol_bytes))
            if 'srs' in _xln.sheet_names:
                _srs_now = pd.read_excel(_BIO_r(vol_bytes), sheet_name='srs')
                return _extract(_srs_now)
        except Exception:
            pass
    return {}


def _build_person_client_extras(rid_email_map):
    """
    Return {email: {'mrr': float, 'client_names': str, 'status': str}} for the
    "MRR" / "Client Status" / "Client Names" columns of the Clients Assigned /
    Sr Ratios table.

    `rid_email_map` (record_id -> email, e.g. the srs-sheet-derived
    `_srs_rid_email_map`) is used when available, but NOT required: not every
    upload path runs `_load_volume_aht` (the plain "Generate Baseline" button
    reads the Excel directly and never populates that map), so this also
    self-derives record_id -> email from `df_clean`'s own 'Sr. Accountant'
    column (the assigned-owner email present on every row regardless of
    upload path — same column the 'Clients Assigned' count already falls
    back to). The srs-sheet map, when non-empty, takes priority per record_id.

    MRR/client name come from the volume file (`df_clean`, record_id-keyed)
    by default; if a HubSpot export was uploaded (`hs_parsed`), its MRR/name
    take priority for any record_id it covers (HubSpot always wins when
    present, cross-referenced by record_id/HubSpot ID). Client status
    (Onboarding/On Notice/Termination Notice) only exists in HubSpot data —
    '—' for everyone if that file isn't loaded.
    """
    _df_src = st.session_state.get('df_clean', pd.DataFrame())

    # Self-derived record_id -> email from df_clean (always available)
    _rid_to_email = {}
    if (_df_src is not None and not _df_src.empty
            and 'record_id' in _df_src.columns and 'Sr. Accountant' in _df_src.columns):
        _own = _df_src.copy()
        _own['_rid_clean'] = _clean_record_id(_own['record_id'])
        _own['_email'] = _own['Sr. Accountant'].astype(str).str.strip().str.lower()
        _own = _own[(_own['_rid_clean'] != '') & _own['_email'].str.contains('@', na=False)]
        for _rid_v, _email_v in zip(_own['_rid_clean'], _own['_email']):
            _rid_to_email.setdefault(_rid_v, _email_v)
    # srs-sheet map (record_id -> email) — robust fallback that re-reads the
    # srs sheet directly if session state never got it (e.g. the plain
    # "Generate Baseline" button path). Takes priority: it's the ONLY source
    # for clients with no volume rows yet (still Onboarding, no 'Sr.
    # Accountant' value in df_clean to derive from).
    for _rid_k, _email_k in _get_srs_rid_email_map().items():
        _rid_to_email[_rid_k] = _email_k
    for _rid_k, _email_k in (rid_email_map or {}).items():
        _ek0 = str(_email_k).strip().lower()
        if '@' in _ek0:
            _rid_to_email[str(_rid_k).strip()] = _ek0

    _rid_base = {}   # record_id (clean str) -> {'mrr': float, 'client_name': str}
    if _df_src is not None and not _df_src.empty and 'record_id' in _df_src.columns and 'client_name' in _df_src.columns:
        _tmp = _df_src.copy()
        _tmp['_rid_clean'] = _clean_record_id(_tmp['record_id'])
        _tmp = _tmp[_tmp['_rid_clean'] != '']
        _mrr_num = pd.to_numeric(_tmp['MRR'], errors='coerce') if 'MRR' in _tmp.columns else None
        for _rid_v, _idx in _tmp.groupby('_rid_clean').groups.items():
            _grp = _tmp.loc[_idx]
            _cname_v = str(_grp['client_name'].iloc[0]).strip()
            _mrr_v = 0.0
            if _mrr_num is not None:
                _mrr_vals = _mrr_num.loc[_idx].dropna()
                _mrr_v = float(_mrr_vals.iloc[0]) if not _mrr_vals.empty else 0.0
            _rid_base[_rid_v] = {'mrr': _mrr_v, 'client_name': _cname_v}

    _hs_x = st.session_state.get('hs_parsed')
    _hs_status_by_rid = {}
    if _hs_x is not None and hasattr(_hs_x, 'empty') and not _hs_x.empty and 'record_id' in _hs_x.columns:
        for _, _hr in _hs_x.iterrows():
            _rid_h = str(_hr.get('record_id', '')).strip()
            if not _rid_h:
                continue
            # HubSpot always wins over the volume file when it covers this record_id
            _base = _rid_base.setdefault(_rid_h, {'mrr': 0.0, 'client_name': ''})
            _hs_mrr = pd.to_numeric(_hr.get('_mrr', None), errors='coerce')
            if pd.notna(_hs_mrr):
                _base['mrr'] = float(_hs_mrr)
            _hs_name = str(_hr.get('client_name', '') or '').strip()
            if _hs_name:
                _base['client_name'] = _hs_name
            _lc = str(_hr.get('_lifecycle', '')).strip().lower()
            if bool(_hr.get('_is_terminating', False)):
                _hs_status_by_rid[_rid_h] = 'Termination Notice'
            elif _lc == 'onboarding':
                _hs_status_by_rid[_rid_h] = 'Onboarding'
            elif _lc == 'on notice':
                _hs_status_by_rid[_rid_h] = 'On Notice'

    _agg = {}
    for _rid_k, _email_k in _rid_to_email.items():
        _ek = str(_email_k).strip().lower()
        if not _ek or '@' not in _ek:
            continue
        _rid_s = str(_rid_k).strip()
        _cinfo = _rid_base.get(_rid_s, {}) or {}
        _d = _agg.setdefault(_ek, {'mrr': 0.0, 'names': [], 'rids': [], 'statuses': {}})
        _d['mrr'] += float(_cinfo.get('mrr', 0) or 0)
        _cname = str(_cinfo.get('client_name', '') or '').strip()
        if _cname:
            _d['names'].append(_cname)
            _d['rids'].append(_rid_s)   # kept parallel to names, same client
        _st_v = _hs_status_by_rid.get(_rid_s)
        if _st_v:
            _d['statuses'][_st_v] = _d['statuses'].get(_st_v, 0) + 1

    result = {}
    for _ek, _d in _agg.items():
        # Sort names/rids together so they stay aligned (client_names and
        # record_ids must correspond position-for-position for auditing)
        _pairs = sorted(zip(_d['names'], _d['rids']))
        result[_ek] = {
            'mrr':           _d['mrr'],
            'client_names':  ', '.join(n for n, _ in _pairs),
            'record_ids':    ', '.join(r for _, r in _pairs),
            'status':        ' · '.join(f"{k}: {v}" for k, v in _d['statuses'].items()) if _d['statuses'] else '—',
        }
    return result


def _ensure_am_ga_maps(hc_data):
    """Backfill by_am_email (Principal Accountant) / by_acctmgr_email /
    by_sracctmgr_email / by_ga_email if HC cache is stale or empty.
    Uses detail DataFrame as primary source (job titles direct from HC file),
    employees list as DR-count source.
    ALWAYS rebuilds — does NOT skip if keys exist but are empty."""
    if not hc_data:
        return hc_data
    # Skip ONLY if all maps are present AND non-empty (truly populated)
    if (hc_data.get('by_am_email') and hc_data.get('by_ga_email')
            and hc_data.get('by_acctmgr_email') and hc_data.get('by_sracctmgr_email')):
        return hc_data
    by_am  = {}   # Principal Accountant (merged w/ former Assistant Manager)
    by_acctmgr = {}
    by_sracctmgr = {}
    by_ga  = {}
    # ── Direct Report counts from employees list ──
    employees = hc_data.get('employees', []) or []
    _prod_roles = {'Accountant I', 'Accountant II', 'General Accountant', 'Sr. Accountant'}
    dr_counts = {}
    for emp in employees:
        mgr = str(emp.get('manager_email', '') or '').strip().lower()
        if mgr and emp.get('role') in _prod_roles:
            dr_counts[mgr] = dr_counts.get(mgr, 0) + 1

    def _classify_jt(jt):
        if 'sr. accounting manager' in jt or 'sr accounting manager' in jt:
            return 'sracctmgr'
        if 'assistant manager' in jt or 'principal accountant' in jt:
            return 'principal'
        if 'accounting manager' in jt:
            return 'acctmgr'
        if 'general accountant' in jt:
            return 'ga'
        return None

    # ── Primary: detail DataFrame (always has Job title for active POD employees) ──
    detail = hc_data.get('detail', pd.DataFrame())
    if not detail.empty and 'Job title' in detail.columns and 'Work Email' in detail.columns:
        for _, row in detail.iterrows():
            jt = str(row.get('Job title', '')).lower().strip()
            em = str(row.get('Work Email', '')).strip().lower()
            if not em or em in ('nan', 'none'):
                continue
            base = {
                'name':       str(row.get('Full name', '')),
                'email':      em,
                'start_date': pd.to_datetime(row.get('Start Date', pd.NaT), errors='coerce')
                              if 'Start Date' in detail.columns else pd.NaT,
                'pod':        str(row.get('POD', '')),
            }
            _kind = _classify_jt(jt)
            if _kind == 'sracctmgr':
                base['dr_total'] = dr_counts.get(em, 0)
                by_sracctmgr[em] = base
            elif _kind == 'principal':
                base['dr_total'] = dr_counts.get(em, 0)
                by_am[em] = base
            elif _kind == 'acctmgr':
                base['dr_total'] = dr_counts.get(em, 0)
                by_acctmgr[em] = base
            elif _kind == 'ga':
                base['dr_total'] = 0
                by_ga[em] = base
    # ── Fallback: employees list (if detail was empty) ──
    if not by_am and not by_ga and not by_acctmgr and not by_sracctmgr:
        for emp in employees:
            em = str(emp.get('email', '') or '').strip().lower()
            if not em or em in ('nan', 'none'):
                continue
            role = emp.get('role', '')
            base = {
                'name':       emp.get('name', ''),
                'email':      em,
                'start_date': emp.get('start_date', pd.NaT),
                'pod':        emp.get('pod', ''),
            }
            if role == 'Principal Accountant':
                base['dr_total'] = dr_counts.get(em, 0)
                by_am[em] = base
            elif role == 'Acct. Manager':
                base['dr_total'] = dr_counts.get(em, 0)
                by_acctmgr[em] = base
            elif role == 'Sr. Acct. Manager':
                base['dr_total'] = dr_counts.get(em, 0)
                by_sracctmgr[em] = base
            elif role == 'General Accountant':
                base['dr_total'] = dr_counts.get(em, 0)
                by_ga[em] = base
    hc_data['by_am_email']            = by_am
    hc_data['by_principal_acct_email'] = by_am
    hc_data['by_acctmgr_email']        = by_acctmgr
    hc_data['by_sracctmgr_email']      = by_sracctmgr
    hc_data['by_ga_email']            = by_ga
    return hc_data


def _mrr_sum_with_dc(duc_df, mask, month_idx):
    """Sum MRR for masked clients in df_clients_unique, applying door count
    variation multiplier per (client_lower, month_idx). The multiplier dict is
    published by the Step 3 cascade in st.session_state['_dc_mrr_mult'].

    Returns a plain MRR sum when no multiplier is active or client has no entry.
    Module-level so every scope (cascade, dashboard rendering, export builder) can use it."""
    if duc_df is None or len(duc_df) == 0 or 'MRR' not in duc_df.columns:
        return 0.0
    if mask is None:
        return 0.0
    try:
        rows = duc_df.loc[mask]
    except Exception:
        return 0.0
    if rows.empty:
        return 0.0
    mrr_series = pd.to_numeric(rows['MRR'], errors='coerce').fillna(0.0)
    dc_mult = st.session_state.get('_dc_mrr_mult', {}) or {}
    if not dc_mult:
        return float(mrr_series.sum())
    name_col = 'client_name' if 'client_name' in rows.columns else None
    if not name_col:
        return float(mrr_series.sum())
    keys = rows[name_col].astype(str).str.strip().str.lower()
    mult = keys.map(lambda k: dc_mult.get((k, month_idx), 1.0))
    return float((mrr_series.values * mult.values).sum())



def _build_org_chart_data(hc_raw_df):
    """Build role-level org chart from raw HC DataFrame (active employees only).
    Returns: (root_role, role_metrics, role_children) where:
      role_metrics[role] = {'count': N, 'adr': float, 'idr_avg': float, 'is_single': bool}
      role_children[role] = list of child roles (placed under most-frequent parent role)
    """
    if hc_raw_df is None or hc_raw_df.empty:
        return None, {}, {}
    df = hc_raw_df[hc_raw_df['Worker Status'].astype(str).str.lower() == 'active'].copy()
    if df.empty:
        return None, {}, {}
    # Normalize
    df['_email']     = df['Work Email'].astype(str).str.strip().str.lower()
    df['_mgr_email'] = df['Manager email'].astype(str).str.strip().str.lower()
    df['_role']      = df['Job title'].astype(str).str.strip()
    df = df[df['_email'].ne('') & df['_email'].ne('nan')]

    # Build direct reports map: manager_email → [report_emails]
    reports_map = {}
    for _, r in df.iterrows():
        mgr = r['_mgr_email']
        if mgr and mgr not in ('nan', 'none', ''):
            reports_map.setdefault(mgr, []).append(r['_email'])

    # Compute DR + IDR per person (full cascade for IDR)
    email_to_role = dict(zip(df['_email'], df['_role']))
    dr_per_person = {em: len(reports_map.get(em, [])) for em in df['_email']}
    idr_per_person = {}
    def _idr_cascade(em, visited):
        if em in visited: return 0
        visited.add(em)
        total = 0
        for sub in reports_map.get(em, []):
            total += 1 + _idr_cascade(sub, visited)
        # IDR = total descendants - direct reports
        return total
    for em in df['_email']:
        total_desc = _idr_cascade(em, set())
        idr_per_person[em] = max(0, total_desc - dr_per_person[em])

    # Aggregate metrics per role
    role_metrics = {}
    role_people  = {}
    for _, r in df.iterrows():
        role = r['_role']
        if role in ('', 'nan'): continue
        role_people.setdefault(role, []).append(r['_email'])
    for role, people in role_people.items():
        drs  = [dr_per_person.get(p, 0) for p in people]
        idrs = [idr_per_person.get(p, 0) for p in people]
        role_metrics[role] = {
            'count':    len(people),
            'adr':      sum(drs) / len(drs) if drs else 0.0,
            'idr_avg':  sum(idrs) / len(idrs) if idrs else 0.0,
            'is_single': len(people) == 1,
            'dr_sum':   sum(drs),
            'idr_sum':  sum(idrs),
        }

    # Determine root: role whose people have no manager
    no_mgr_emails = df[df['_mgr_email'].isin(['', 'nan', 'none'])]['_email'].tolist()
    if not no_mgr_emails:
        # fallback: pick role with highest IDR
        root_role = max(role_metrics.items(), key=lambda kv: kv[1]['idr_sum'])[0] if role_metrics else None
    else:
        root_role = email_to_role.get(no_mgr_emails[0])

    # Build parent_role → child_roles (each child placed under its MOST FREQUENT parent role)
    # For each role A, find which role most of its members report to. That's A's parent.
    parent_of_role = {}
    for role, people in role_people.items():
        if role == root_role: continue
        parent_role_counts = {}
        for em in people:
            # Find this person's manager's role
            mgr_email = df[df['_email'] == em]['_mgr_email'].iloc[0]
            if mgr_email and mgr_email in email_to_role:
                parent_r = email_to_role[mgr_email]
                if parent_r and parent_r != role:
                    parent_role_counts[parent_r] = parent_role_counts.get(parent_r, 0) + 1
        if parent_role_counts:
            parent_of_role[role] = max(parent_role_counts.items(), key=lambda kv: kv[1])[0]

    # Invert: parent → [children]
    role_children = {}
    for child, parent in parent_of_role.items():
        role_children.setdefault(parent, []).append(child)
    # Sort children by IDR descending (biggest subtrees first)
    for parent in role_children:
        role_children[parent].sort(
            key=lambda r: role_metrics.get(r, {}).get('idr_sum', 0), reverse=True
        )
    return root_role, role_metrics, role_children


def _write_org_chart_sheet(writer, hc_raw_df):
    """Write the 'Org Chart' sheet — indented role-level tree with ADR/IDR per node."""
    root_role, metrics, children = _build_org_chart_data(hc_raw_df)
    book = writer.book
    ws   = book.add_worksheet('Org Chart')
    ws.hide_gridlines(2)
    ws.set_column('A:A', 90)

    f_title = book.add_format({'bold': True, 'font_size': 16, 'font_color': '#1F3864'})
    f_lvl   = [
        book.add_format({'bold': True, 'font_size': 14, 'font_color': '#FFFFFF', 'bg_color': '#1F3864', 'indent': 0}),
        book.add_format({'bold': True, 'font_size': 12, 'font_color': '#FFFFFF', 'bg_color': '#2E75B6', 'indent': 1}),
        book.add_format({'bold': True, 'font_size': 11, 'font_color': '#FFFFFF', 'bg_color': '#5B9BD5', 'indent': 2}),
        book.add_format({'bold': True, 'font_size': 11, 'font_color': '#1F3864', 'bg_color': '#BDD7EE', 'indent': 3}),
        book.add_format({'bold': True, 'font_size': 11, 'font_color': '#1F3864', 'bg_color': '#DDEBF7', 'indent': 4}),
        book.add_format({'bold': False, 'font_size': 11, 'font_color': '#000000', 'bg_color': '#F2F2F2', 'indent': 5}),
        book.add_format({'bold': False, 'font_size': 11, 'font_color': '#404040', 'indent': 6}),
        book.add_format({'bold': False, 'font_size': 11, 'font_color': '#404040', 'indent': 7}),
    ]
    f_leaf = book.add_format({'italic': True, 'font_size': 10, 'font_color': '#7F7F7F'})

    r = 0
    ws.write(r, 0, '🏢 Organizational Chart — Role Hierarchy', f_title); ws.set_row(r, 32); r += 2
    ws.write(r, 0, 'Built from HC Weekly Report — Active employees only. '
                   'Each node shows DR (Direct Reports) and IDR (Indirect Reports — full cascade). '
                   'When a role has multiple people, ADR (Average DR) is shown.',
             book.add_format({'text_wrap': True, 'valign': 'top', 'font_size': 11}))
    ws.set_row(r, 45); r += 2

    if not root_role:
        ws.write(r, 0, '⚠️ No HC data available — upload the HC Weekly Report.', f_leaf)
        return

    def _fmt_node(role, depth):
        m = metrics.get(role, {})
        if m.get('is_single'):
            return f"{role} (DR: {int(m.get('dr_sum', 0))}, IDR: {int(m.get('idr_sum', 0))})"
        return f"{role} (ADR: {m.get('adr', 0):.1f}, IDR: {m.get('idr_avg', 0):.1f})"

    def _walk(role, depth, prefix='', visited=None):
        nonlocal r
        if visited is None: visited = set()
        if role in visited: return
        visited.add(role)
        fmt = f_lvl[min(depth, len(f_lvl) - 1)]
        bullet = ''
        if depth == 0:
            line = _fmt_node(role, depth)
        else:
            line = f"{prefix}{_fmt_node(role, depth)}"
        ws.write(r, 0, line, fmt)
        r += 1
        kids = children.get(role, [])
        for i, child in enumerate(kids):
            is_last = (i == len(kids) - 1)
            branch = '└── ' if is_last else '├── '
            next_prefix = prefix.replace('├── ', '│   ').replace('└── ', '    ')
            child_prefix = next_prefix + branch
            _walk(child, depth + 1, child_prefix, visited)

    _walk(root_role, 0)
    ws.set_tab_color('#7030A0')


_NON_DELIVERY_DEPT_MAP = {
    'Customer Success Manager':          'Customer Success',
    'Lead Customer Success Manager':     'Customer Success',
    'HR Operations Analyst':             'HR - Performance',
    'Performance Management Lead':       'HR - Performance',
    'IT Specialist':                     'IT',
    'IT Support Manager':                'IT',
    'Payroll Specialist':                'Payroll',
    'Senior Manager of People Operations': 'POPs',
    'Lead Technical Recruiter':          'TA',
    'Talent Acquisition Specialist':     'TA',
}

_NON_DELIVERY_BENCHMARKS = {
    'Payroll':          {'min': 200, 'max': 350},
    'IT':               {'min': 100, 'max': 150},
    'HR - Performance': {'min': 200, 'max': 300},
    'POPs':             {'min': 150, 'max': 200},
    # TA: monthly hires per recruiter — flat benchmark of 8 hires/mo per TA staff
    'TA':               {'max_hires_monthly': 8},
    'Customer Success': {'min_clients': 15, 'max_clients': 30},
}

_NON_DELIVERY_RECS = {
    'Payroll': {
        '🟢': 'Payroll staffing is within industry benchmarks. Monitor as company scales.',
        '🟡': 'Payroll specialist is approaching capacity limits. Consider cross-training or partial automation for multi-country payroll processing.',
        '🔴': 'Payroll is severely understaffed. Risk of errors and compliance issues with multi-country (MX+COL) payroll. Recommend hiring 1 additional Payroll Specialist or implementing payroll automation software.',
    },
    'IT': {
        '🟢': 'IT support staffing is adequate for current employee count.',
        '🟡': 'IT support ratio is stretched. Consider adding 1 IT Specialist to prevent bottlenecks, especially for a tech-dependent BPO operation.',
        '🔴': 'IT is critically understaffed. Response times and system reliability are at risk. Immediate hire recommended. Target ratio: 1:150.',
    },
    'HR - Performance': {
        '🟢': 'HR Performance staffing is within benchmarks.',
        '🟡': 'Performance management may become strained as company grows. Consider adding capacity when headcount exceeds 500.',
        '🔴': 'HR Performance function is understaffed. Risk of inadequate performance reviews, employee development, and retention issues. Recommend adding 1 HR specialist.',
    },
    'POPs': {
        '🟢': 'People Operations leadership ratio is appropriate.',
        '🟡': 'Senior Manager is spread thin across the workforce. Consider adding a People Operations Manager to handle day-to-day operations.',
        '🔴': 'People Operations is critically under-resourced. One senior leader cannot effectively support 450+ employees. Recommend adding at least 1-2 People Ops professionals.',
    },
    'TA': {
        '🟢': 'Talent Acquisition team can handle current hiring volume based on attrition rate.',
        '🟡': 'TA team is approaching capacity. If attrition increases, hiring targets may not be met. Consider building a recruitment coordinator bench.',
        '🔴': 'TA team is overwhelmed by hiring volume. Recruiters are handling more hires than industry standard. Recommend adding 1 recruiter.',
    },
    'Customer Success': {
        '🟢': 'CS team ratio is within benchmarks for accounting outsourcing BPO.',
        '🟡': 'CS managers are handling too many clients for effective relationship management in a service business. Consider adding 1 CSM.',
        '🔴': 'CS is critically understaffed. Client retention and satisfaction are at risk in a relationship-driven business. Recommend immediate hire.',
    },
}


def _compute_non_delivery_ratios(hc_raw_df, attrition_monthly, active_clients):
    """Compute department-level ratios + health status.
    Returns: (summary_dict, rows_list) where rows = list of dicts per dept."""
    summary = {
        'total_active_employees': 0,
        'attrition_monthly':      attrition_monthly,
        'attrition_annual':       None,
        'active_clients':         active_clients,
        'health_score':           '',
    }
    if hc_raw_df is None or hc_raw_df.empty:
        return summary, []
    df = hc_raw_df[hc_raw_df['Worker Status'].astype(str).str.lower() == 'active'].copy()
    total_emp = len(df)
    summary['total_active_employees'] = total_emp
    if attrition_monthly is not None and attrition_monthly >= 0:
        summary['attrition_annual'] = 1 - (1 - attrition_monthly) ** 12
        annual_hires = total_emp * summary['attrition_annual']
        monthly_hires = annual_hires / 12
    else:
        annual_hires = None
        monthly_hires = None

    # Group by department
    dept_roles = {}
    for jt, dept in _NON_DELIVERY_DEPT_MAP.items():
        dept_roles.setdefault(dept, []).append(jt)

    rows = []
    healthy_count = 0
    total_depts   = 0
    for dept in ['Payroll', 'IT', 'HR - Performance', 'POPs', 'TA', 'Customer Success']:
        roles = dept_roles.get(dept, [])
        staff = df[df['Job title'].isin(roles)]
        staff_n = len(staff)
        bench = _NON_DELIVERY_BENCHMARKS.get(dept, {})
        if dept == 'TA':
            if monthly_hires is None or staff_n == 0:
                ratio_val   = None
                ratio_disp  = 'N/A — Set attrition rate in Global Parameters' if monthly_hires is None else 'N/A — No TA staff'
                denom_disp  = 'N/A'
                bench_disp  = f"1 TA to ≤ {bench['max_hires_monthly']:.0f} hires/mo"
                status      = '⚪'
            else:
                hires_per_ta_monthly = monthly_hires / staff_n
                ratio_val   = hires_per_ta_monthly
                ratio_disp  = f"1 TA to {hires_per_ta_monthly:.1f} hires/mo"
                denom_disp  = f"{monthly_hires:.1f} hires/mo"
                bench_disp  = f"1 TA to ≤ {bench['max_hires_monthly']:.0f} hires/mo"
                bench_max   = bench['max_hires_monthly']
                if hires_per_ta_monthly <= bench_max:               status = '🟢'
                elif hires_per_ta_monthly <= bench_max * 1.25:      status = '🟡'
                else:                                                status = '🔴'
        elif dept == 'Customer Success':
            if active_clients is None or staff_n == 0:
                ratio_val   = None
                ratio_disp  = 'N/A — Upload volume or HubSpot file' if active_clients is None else 'N/A — No CS staff'
                denom_disp  = 'N/A' if active_clients is None else f"{active_clients} clients"
                bench_disp  = f"1 CS to {bench['min_clients']}–{bench['max_clients']} clients"
                status      = '⚪'
            else:
                clients_per_cs = active_clients / staff_n
                ratio_val   = clients_per_cs
                ratio_disp  = f"1 CS to {int(round(clients_per_cs))} clients"
                denom_disp  = f"{active_clients} clients"
                bench_disp  = f"1 CS to {bench['min_clients']}–{bench['max_clients']} clients"
                bench_max   = bench['max_clients']
                if clients_per_cs <= bench_max:                     status = '🟢'
                elif clients_per_cs <= bench_max * 1.25:            status = '🟡'
                else:                                                status = '🔴'
        else:
            if staff_n == 0:
                ratio_val   = None
                ratio_disp  = 'N/A — No staff in this role'
                denom_disp  = f"{total_emp}"
                bench_disp  = f"1 to {bench['min']}–{bench['max']}"
                status      = '⚪'
            else:
                r_val = total_emp / staff_n
                ratio_val  = r_val
                ratio_disp = f"1 to {int(round(r_val))}"
                denom_disp = f"{total_emp}"
                bench_disp = f"1 to {bench['min']}–{bench['max']}"
                bench_max  = bench['max']
                if r_val <= bench_max:                               status = '🟢'
                elif r_val <= bench_max * 1.25:                      status = '🟡'
                else:                                                status = '🔴'
        rec = _NON_DELIVERY_RECS.get(dept, {}).get(status, '')
        if status == '🟢':
            healthy_count += 1
        if status in ('🟢', '🟡', '🔴'):
            total_depts += 1
        rows.append({
            'Department':            dept,
            'Roles Included':        ' · '.join(roles),
            'Staff Count':           staff_n,
            'Denominator':           denom_disp,
            'Current Ratio':         ratio_disp,
            'Benchmark Range':       bench_disp,
            'Health Status':         status + (' Healthy' if status == '🟢' else ' At Risk' if status == '🟡' else ' Critical' if status == '🔴' else ' N/A'),
            'Recommendation':        rec,
        })
    summary['health_score'] = f"{healthy_count}/{total_depts} departments Healthy" if total_depts else 'N/A'
    return summary, rows


def _write_non_delivery_sheet(writer, hc_raw_df, attrition_monthly, active_clients):
    """Write the 'Non-Delivery Department Ratios and Health' sheet."""
    summary, rows = _compute_non_delivery_ratios(hc_raw_df, attrition_monthly, active_clients)
    book = writer.book
    ws   = book.add_worksheet('Non-Delivery Dept Ratios')
    ws.hide_gridlines(2)
    ws.set_column('A:A', 22)
    ws.set_column('B:B', 60)
    ws.set_column('C:C', 13)
    ws.set_column('D:D', 22)
    ws.set_column('E:E', 32)
    ws.set_column('F:F', 32)
    ws.set_column('G:G', 18)
    ws.set_column('H:H', 70)

    f_title = book.add_format({'bold': True, 'font_size': 16, 'font_color': '#1F3864'})
    f_kpi_l = book.add_format({'bold': True, 'font_size': 11, 'font_color': '#1F3864', 'align': 'right'})
    f_kpi_v = book.add_format({'bold': True, 'font_size': 12, 'font_color': '#000000', 'align': 'left'})
    f_hdr   = book.add_format({'bold': True, 'font_color': 'white', 'bg_color': '#1F3864',
                                'align': 'center', 'valign': 'vcenter', 'text_wrap': True, 'font_size': 11})
    f_body  = book.add_format({'text_wrap': True, 'valign': 'top', 'font_size': 10})
    f_body_c = book.add_format({'text_wrap': True, 'valign': 'vcenter', 'align': 'center', 'font_size': 10})
    f_green = book.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100', 'bold': True, 'align': 'center', 'valign': 'vcenter'})
    f_yel   = book.add_format({'bg_color': '#FFEB9C', 'font_color': '#9C5700', 'bold': True, 'align': 'center', 'valign': 'vcenter'})
    f_red   = book.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006', 'bold': True, 'align': 'center', 'valign': 'vcenter'})
    f_gray  = book.add_format({'bg_color': '#D9D9D9', 'font_color': '#595959', 'italic': True, 'align': 'center', 'valign': 'vcenter'})

    r = 0
    ws.merge_range(r, 0, r, 7, '📊 Non-Delivery Department Ratios and Health',
                   book.add_format({'bold': True, 'font_size': 16, 'font_color': '#1F3864'}))
    ws.set_row(r, 32); r += 2

    # Summary dashboard
    ws.write(r, 0, 'Total Active Employees:', f_kpi_l)
    ws.write(r, 1, summary['total_active_employees'], f_kpi_v); r += 1
    if summary['attrition_monthly'] is not None:
        ws.write(r, 0, 'Attrition (Monthly):', f_kpi_l)
        ws.write(r, 1, f"{summary['attrition_monthly']*100:.2f}%", f_kpi_v); r += 1
        ws.write(r, 0, 'Attrition (Annual):', f_kpi_l)
        ws.write(r, 1, f"{summary['attrition_annual']*100:.2f}%", f_kpi_v); r += 1
    else:
        ws.write(r, 0, 'Attrition:', f_kpi_l)
        ws.write(r, 1, 'N/A — Set in Global Parameters', f_kpi_v); r += 1
    if summary['active_clients'] is not None:
        ws.write(r, 0, 'Active Clients:', f_kpi_l)
        ws.write(r, 1, summary['active_clients'], f_kpi_v); r += 1
    else:
        ws.write(r, 0, 'Active Clients:', f_kpi_l)
        ws.write(r, 1, 'N/A — Upload volume or HubSpot file', f_kpi_v); r += 1
    ws.write(r, 0, 'Overall Health Score:', f_kpi_l)
    ws.write(r, 1, summary['health_score'], f_kpi_v); r += 2

    # Header row
    headers = ['Department', 'Roles Included', 'Staff Count', 'Total Employees / Clients',
               'Current Ratio', 'Benchmark Range', 'Health Status', 'Recommendation']
    for c, h in enumerate(headers):
        ws.write(r, c, h, f_hdr)
    ws.set_row(r, 32); r += 1

    for row_d in rows:
        ws.write(r, 0, row_d['Department'],       f_body)
        ws.write(r, 1, row_d['Roles Included'],   f_body)
        ws.write(r, 2, row_d['Staff Count'],      f_body_c)
        ws.write(r, 3, row_d['Denominator'],      f_body_c)
        ws.write(r, 4, row_d['Current Ratio'],    f_body_c)
        ws.write(r, 5, row_d['Benchmark Range'],  f_body)
        status = row_d['Health Status']
        if status.startswith('🟢'):   fmt_s = f_green
        elif status.startswith('🟡'): fmt_s = f_yel
        elif status.startswith('🔴'): fmt_s = f_red
        else:                          fmt_s = f_gray
        ws.write(r, 6, status, fmt_s)
        ws.write(r, 7, row_d['Recommendation'], f_body)
        ws.set_row(r, 60)
        r += 1
    ws.freeze_panes(0, 0)
    ws.set_tab_color('#7030A0')


# ============================================================
#  EXCEL EXPORT — PROFESSIONAL FORMATTING (POST-PROCESS)
# ============================================================
def _apply_pro_formatting(xlsx_bytes: bytes) -> bytes:
    """Apply professional formatting to an exported workbook.
    Loads with openpyxl, applies number formats / headers / freezes / colors /
    conditional formatting, returns the re-saved bytes. ~3-8s overhead.
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
        from openpyxl.formatting.rule import ColorScaleRule, CellIsRule, FormulaRule
        from io import BytesIO
    except Exception:
        return xlsx_bytes  # openpyxl unavailable, skip silently

    # ── Palette ──────────────────────────────────────────────
    HDR_BG, HDR_FG = '1F3864', 'FFFFFF'
    SECTION_BG, SR_HDR_BG, TOTAL_BG, WFPOD_SEC, BAND_BG = (
        'D9E1F2', 'BDD7EE', 'FFF2CC', 'E2EFDA', 'F2F2F2',
    )
    TAB_COLORS = {
        'overall': '4472C4', 'pod': '70AD47', 'sr': 'FFC000',
        'client':  '7030A0', 'audit': 'C00000',
    }
    MONTH_NAMES = {'jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec',
                   'january','february','march','april','june','july','august',
                   'september','october','november','december'}

    def detect_format(col_name):
        if not col_name: return None
        c = str(col_name).lower()
        if any(k in c for k in ['mrr ($', 'cost ($', 'margin ($', 'saving ($', 'budget', 'revenue / hc']):
            return '$#,##0'
        if 'mrr' in c and '($)' in c: return '$#,##0'
        if '%' in c or 'rate' in c or 'productivity' in c: return '0.0%'
        if 'over/under' in c or c.startswith('δ') or ' δ ' in c or 'delta' in c:
            return '+0.00;[Red]-0.00;0.00'
        if 'fte' in c or 'tasks hc' in c or 'fcast hc' in c or 'required hc' in c or 'actual hc' in c:
            return '0.00'
        if 'aht' in c and 'min' in c: return '0.0" min"'
        if 'hrs' in c or 'hours' in c: return '#,##0'
        if 'hubspot id' in c or 'record id' in c: return '0'
        if any(k in c for k in ['tickets', 'clients', 'reports', 'count', 'doors', 'sqft', 'books', 'days']):
            return '#,##0'
        if any(k in c for k in ['date', 'go live', 'hire']): return 'mmm dd, yyyy'
        return None

    # Sheet-level format overrides — values stored as literal % numbers (1 = 1%, not 0.01)
    SHEET_OVERRIDES = {
        'MRR_Growth_Settings': {'ALL_PERCENT_LITERAL': True},
        'Employee_Level': {
            'util %': '0.0"%"', 'util': '0.0"%"',
            '% remaining': '0.0"%"', 'productivity': '0.0"%"',
        },
        'Client_Management_Hrs': {'% remaining': '0.0"%"', '% remaining (mec)': '0.0"%"'},
        'Client_MRR': {'ALL_MONTH_AS_DOLLAR': True, 'mrr (base)': '$#,##0'},
    }

    def resolve_format(sheet_name, header):
        ov = SHEET_OVERRIDES.get(sheet_name, {})
        h = str(header).lower().strip() if header else ''
        for pat, fmt in ov.items():
            if pat in ('ALL_PERCENT_LITERAL', 'ALL_MONTH_AS_DOLLAR'): continue
            if pat in h: return fmt
        if ov.get('ALL_PERCENT_LITERAL') and h and 'm' in h: return '0.0"%"'
        if ov.get('ALL_MONTH_AS_DOLLAR'):
            if any(m in h for m in MONTH_NAMES): return '$#,##0'
        return detect_format(header)

    import re

    def _detect_wf_row_format(label):
        """Number format for one row of a Waterfall-style sheet (metric per row,
        month per column — every column header is just a month name, so the
        column-based `detect_format` above can't tell hours from dollars from
        FTEs). Inferred from the row label text in column A instead.
        The underlying values here are stored on a 0-100 scale (e.g. 77.51 for
        "77.51%"), not Excel's native 0-1 fraction — hence the literal `"%"`
        suffix format instead of a true `%` format, which would multiply by 100.

        Keywords are matched with a word boundary (`\\b`), not plain substring
        containment — "count" as a bare substring also matches inside
        "Accountant"/"Sr. Accountant", which are row labels here, not metrics."""
        if not label:
            return None
        l = label.lower()
        # Exact-match override: a group HEADER row whose own text never says
        # "%" (its detail rows do — "Capacity Margin (%)" etc.) but whose
        # stored value always IS a percentage (exp_margin_pct at every one of
        # its call sites) — label-keyword inference alone can't tell, since
        # "cost"/"margin" would otherwise route it to the $ branch below.
        if l.strip('━ ').strip() == 'cost & margin':
            return '0.00"%"'
        if 'productivity' in l or '%' in l:
            return '0.00"%"'
        if '($)' in l or re.search(r'\b(mrr|cost|margin|saving|budget|revenue)\b', l):
            return '$#,##0'
        if re.search(r'\b(fte|hc)\b', l):
            return '0.00'
        if re.search(r'\b(hrs|hours|churn|clients|tickets|doors|reports|count|days|'
                     r'automations|adjustments|property)\b', l):
            return '#,##0'
        return None

    FREEZE_MAP = {
        'Capacity_Overview_Waterfall': 'B2', 'MRR_Forecast': 'A2',
        'MRR_Growth_Settings': 'A2', 'Sr_Accountant_Waterfalls': 'B2',
        'General_Summary': 'B2', 'Summary_by_POD': 'C2',
        'POD_x_SrAccountant': 'D2', 'Client_Role_Detail': 'F2',
        'Baseline_Audit': 'E2', 'Employee_Level': 'C2',
        'Client_Management_Hrs': 'D2', 'Client_FTEs_by_Month': 'E2',
        'Client_MRR': 'D2', 'Client_Mapping': 'B2',
    }
    TAB_MAP = {
        'Capacity_Overview_Waterfall': TAB_COLORS['overall'],
        'MRR_Forecast': TAB_COLORS['overall'],
        'MRR_Growth_Settings': TAB_COLORS['overall'],
        'General_Summary': TAB_COLORS['overall'],
        'Summary_by_POD': TAB_COLORS['pod'],
        'POD_x_SrAccountant': TAB_COLORS['pod'],
        'Sr_Accountant_Waterfalls': TAB_COLORS['sr'],
        'Client_Management_Hrs': TAB_COLORS['sr'],
        'Client_Role_Detail': TAB_COLORS['client'],
        'Client_FTEs_by_Month': TAB_COLORS['client'],
        'Client_MRR': TAB_COLORS['client'],
        'Client_Mapping': TAB_COLORS['client'],
        'Baseline_Audit': TAB_COLORS['audit'],
        'Employee_Level': TAB_COLORS['audit'],
    }
    TABULAR = {
        'Summary_by_POD', 'POD_x_SrAccountant', 'Client_Role_Detail',
        'Baseline_Audit', 'Employee_Level', 'Client_Management_Hrs',
        'Client_FTEs_by_Month', 'Client_MRR', 'Client_Mapping',
        'General_Summary', 'MRR_Forecast', 'MRR_Growth_Settings',
    }
    SECTION_HIGHLIGHT_SHEETS = {
        'Capacity_Overview_Waterfall', 'Sr_Accountant_Waterfalls',
        'Summary_by_POD', 'POD_x_SrAccountant', 'Client_Role_Detail',
    }

    # ── Load workbook ────────────────────────────────────────
    try:
        wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    except Exception:
        return xlsx_bytes

    hdr_fill = PatternFill('solid', fgColor=HDR_BG)
    hdr_font = Font(bold=True, color=HDR_FG, size=11)
    hdr_align = Alignment(horizontal='center', vertical='center', wrap_text=True)
    band_fill = PatternFill('solid', fgColor=BAND_BG)
    sec_fill   = PatternFill('solid', fgColor=SECTION_BG)
    sr_fill    = PatternFill('solid', fgColor=SR_HDR_BG)
    total_fill = PatternFill('solid', fgColor=TOTAL_BG)
    pod_fill   = PatternFill('solid', fgColor=WFPOD_SEC)
    sec_font   = Font(bold=True, size=11)
    sr_font    = Font(bold=True, size=12)

    for sn in wb.sheetnames:
        try:
            ws = wb[sn]
            n_rows = ws.max_row
            n_cols = ws.max_column
            # For very large sheets (>2000 rows), skip per-cell heavy ops to keep export fast
            is_huge = n_rows > 2000

            # 1. Header row
            for c in range(1, n_cols + 1):
                cell = ws.cell(1, c)
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = hdr_align
            ws.row_dimensions[1].height = 30

            # 2. Number formats per column (skip per-cell pass on huge sheets — too slow)
            headers = [ws.cell(1, c).value for c in range(1, n_cols + 1)]
            if not is_huge:
                for c, hdr in enumerate(headers, start=1):
                    fmt = resolve_format(sn, hdr)
                    if not fmt: continue
                    for r in range(2, n_rows + 1):
                        cell = ws.cell(r, c)
                        if cell.value is not None and not isinstance(cell.value, str):
                            cell.number_format = fmt
            else:
                # Huge sheet: only format the first data row to set column-default-ish behavior
                # (openpyxl doesn't support true column-default number format)
                for c, hdr in enumerate(headers, start=1):
                    fmt = resolve_format(sn, hdr)
                    if not fmt: continue
                    for r in range(2, min(202, n_rows + 1)):   # cap at 200 rows
                        cell = ws.cell(r, c)
                        if cell.value is not None and not isinstance(cell.value, str):
                            cell.number_format = fmt

            # 3. Column widths (sampled from first 50 rows)
            for c in range(1, n_cols + 1):
                col_letter = get_column_letter(c)
                max_len = 0
                hv = ws.cell(1, c).value
                if hv: max_len = min(len(str(hv)), 42)
                for r in range(2, min(52, n_rows + 1)):
                    v = ws.cell(r, c).value
                    if v is not None:
                        ln = len(str(v))
                        if ln > max_len: max_len = ln
                ws.column_dimensions[col_letter].width = max(10, min(max_len + 2, 42))

            # 4. Banded rows for tabular sheets — use conditional formatting (instant, no row iteration)
            if sn in TABULAR and n_rows > 1:
                rng_all = f'A2:{get_column_letter(n_cols)}{n_rows}'
                ws.conditional_formatting.add(rng_all, FormulaRule(
                    formula=['MOD(ROW(),2)=0'], fill=band_fill
                ))

            # 5. Section row highlights + row-based number formats — skip on huge
            # sheets (no ━/▶/=== rows there anyway). Waterfall-style sheets have a
            # metric per ROW and a month per COLUMN, so the column-header-based
            # number formatting in step 2 never applies here (every header is just
            # a month name) — infer the format from the row label instead, and let
            # bullet/blank sub-rows inherit the enclosing section's format.
            if (sn in SECTION_HIGHLIGHT_SHEETS or sn.startswith('WF_')) and not is_huge:
                _wf_row_fmt = None
                for r in range(2, n_rows + 1):
                    v = ws.cell(r, 1).value
                    s = str(v).strip() if v is not None else ''
                    target_fill = target_font = None
                    if s.startswith('━'):
                        target_fill, target_font = sec_fill, sec_font
                    elif s.startswith('▶'):
                        target_fill, target_font = sr_fill, sr_font
                    elif s.startswith('==='):
                        target_fill, target_font = pod_fill, sec_font
                    else:
                        for cc in range(1, min(n_cols + 1, 7)):
                            cv = ws.cell(r, cc).value
                            if cv and isinstance(cv, str) and '>>>' in cv:
                                target_fill, target_font = total_fill, sec_font
                                break
                    if target_fill:
                        for c in range(1, n_cols + 1):
                            cell = ws.cell(r, c)
                            cell.fill = target_fill
                            cell.font = target_font

                    _detected_fmt = _detect_wf_row_format(s.lstrip('━▶='))
                    if _detected_fmt:
                        _wf_row_fmt = _detected_fmt
                    elif not s or s.startswith('·'):
                        pass  # blank / bullet sub-row — inherit the section's format
                    else:
                        _wf_row_fmt = None  # unrecognized label — don't misformat other rows
                    if _wf_row_fmt:
                        for c in range(2, n_cols + 1):
                            cell = ws.cell(r, c)
                            if cell.value is not None and not isinstance(cell.value, str):
                                cell.number_format = _wf_row_fmt
            # 6. Conditional formatting (Δ and margin %)
            for c in range(1, n_cols + 1):
                hv = ws.cell(1, c).value
                if not hv: continue
                h = str(hv).lower()
                col_letter = get_column_letter(c)
                rng = f'{col_letter}2:{col_letter}{n_rows}'
                if 'δ' in h or 'over/under' in h or 'delta' in h:
                    ws.conditional_formatting.add(rng, CellIsRule(
                        operator='lessThan', formula=['-0.5'],
                        fill=PatternFill('solid', fgColor='FFC7CE'),
                        font=Font(color='9C0006'),
                    ))
                    ws.conditional_formatting.add(rng, CellIsRule(
                        operator='greaterThan', formula=['0.5'],
                        fill=PatternFill('solid', fgColor='C6EFCE'),
                        font=Font(color='006100'),
                    ))
                if 'margin' in h and '%' in h:
                    ws.conditional_formatting.add(rng, ColorScaleRule(
                        start_type='num', start_value=0,    start_color='F8696B',
                        mid_type='num',   mid_value=0.35,   mid_color='FFEB84',
                        end_type='num',   end_value=0.6,    end_color='63BE7B',
                    ))

            # 7. Freeze panes
            if sn in FREEZE_MAP:
                ws.freeze_panes = FREEZE_MAP[sn]
            elif sn.startswith('WF_'):
                ws.freeze_panes = 'B2'

            # 8. Tab color
            if sn in TAB_MAP:
                ws.sheet_properties.tabColor = TAB_MAP[sn]
            elif sn.startswith('WF_'):
                ws.sheet_properties.tabColor = TAB_COLORS['pod']
        except Exception:
            # If any single sheet fails, skip it and continue with others
            continue

    out = BytesIO()
    wb.save(out)
    return out.getvalue()


# ============================================================
#  EVENT LOG — runtime tracing for debugging and audit
# ============================================================
_EVENT_LOG_MAX = 500   # cap to prevent unbounded growth

def _log_event(level: str, msg: str, duration_ms: float = None):
    """Append a timestamped event to st.session_state['_event_log'].
    level: 'info' | 'success' | 'warn' | 'error' | 'step' | 'start' | 'end'
    """
    try:
        if '_event_log' not in st.session_state:
            st.session_state['_event_log'] = []
        ts = pd.Timestamp.now().strftime('%H:%M:%S')
        entry = {'ts': ts, 'level': str(level).lower(), 'msg': str(msg)}
        if duration_ms is not None:
            entry['duration_ms'] = round(float(duration_ms), 1)
        st.session_state['_event_log'].append(entry)
        # Trim to keep the most recent N events
        if len(st.session_state['_event_log']) > _EVENT_LOG_MAX:
            st.session_state['_event_log'] = st.session_state['_event_log'][-_EVENT_LOG_MAX:]
    except Exception:
        pass   # logging must never break the app


def _clear_event_log():
    st.session_state['_event_log'] = []


def _render_event_log(container=None):
    """Render the event log inside a Streamlit expander.
    container: optional container (e.g. st.sidebar). Defaults to st."""
    if container is None:
        container = st
    log = st.session_state.get('_event_log', []) or []
    with container.expander(f"📜 Event Log ({len(log)} entries)", expanded=False):
        if not log:
            st.caption("Log is empty. Actions will appear here as you work.")
            return
        col_a, col_b = st.columns([3, 1])
        with col_a:
            _filter = st.selectbox(
                "Filter:", ['All', 'Errors only', 'Warnings + Errors', 'Steps only'],
                key='_event_log_filter', label_visibility='collapsed'
            )
        with col_b:
            if st.button("🗑️ Clear", key='_event_log_clear_btn', use_container_width=True):
                _clear_event_log()
                st.rerun()
        # Filter
        if _filter == 'Errors only':
            shown = [e for e in log if e['level'] == 'error']
        elif _filter == 'Warnings + Errors':
            shown = [e for e in log if e['level'] in ('warn', 'error')]
        elif _filter == 'Steps only':
            shown = [e for e in log if e['level'] in ('step', 'start', 'end')]
        else:
            shown = log
        # Render most recent first, in a compact monospace block
        ICON = {
            'info':    'ℹ️',  'success': '✅',  'warn':  '⚠️',  'error': '❌',
            'step':    '⚙️',  'start':   '⏳',  'end':   '🏁',
        }
        _lines = []
        for e in reversed(shown[-200:]):   # cap render at 200 to keep UI snappy
            icon = ICON.get(e['level'], '•')
            dur  = f" ({e['duration_ms']:.0f} ms)" if 'duration_ms' in e else ''
            _lines.append(f"[{e['ts']}] {icon} {e['msg']}{dur}")
        st.code('\n'.join(_lines) if _lines else '(no entries match filter)', language=None)


# ============================================================
#  AIO (All-in-One) INPUT — Phase 2
# ============================================================
# A single Excel file that bundles every input the cascade needs so the
# user can rerun the full pipeline with one upload instead of stepping
# through Step 0 each time. Selective: user picks which sheets to apply.

_AIO_VERSION = "1.0"

_AIO_SHEETS = [
    # (sheet_name, description, required_columns_for_validation)
    ('_README',           'Instructions and sheet reference.', []),
    ('Global_Parameters', 'Cascade parameters (Parameter | Value).',
        ['Parameter', 'Value']),
    ('Volume',            'Main volume & AHT data — replaces the vol sheet of the volume Excel.',
        ['client_name', 'record_id', 'type', 'subtype',
         'processor', 'reviewer',
         'Closed tickets with Proc time', 'Closed tickets with rev time',
         '>>> FINAL Capacity Proc AHT', '>>> FINAL Capacity Rev AHT',
         'POD', 'Sr. Accountant', 'MRR', 'Go Live', 'Final Service Date']),
    ('SRS',               'Sr / AM / GA client assignments (Email + Hubspot ID).',
        ['Email', 'Hubspot ID']),
    ('DC',                'Door count + HubSpot backup (Record ID, Company name, Lifecycle Stage at column T onward).',
        ['Record ID', 'Company name', 'Lifecycle Stage']),
    ('Ideal_Pairs',       '(Optional) Processor / QA ideal role mapping.',
        ['Process', 'Sub-process', 'Processor', 'QA']),
    ('HC_Weekly',         'HC Weekly Report (same schema as the standalone HC file).',
        ['Full name', 'Work Email', 'Job title', 'Worker Status',
         'Department unit', 'Manager email', 'Start Date']),
    ('HubSpot',           '(Optional) HubSpot export.',
        ['Record ID']),
]

_AIO_GLOBAL_PARAM_MAP = {
    # AIO parameter name → session_state key
    'attrition_monthly_pct': 'gp_att',
    'absenteeism_pct':       'gp_abs',
    'util_acc1_pct':         'gp_util_acc1',
    'util_gen_pct':          'gp_util_gen',
    'util_sr_pct':           'gp_util_sr',
    'fixed_days':            'gp_fixed_days',
}

_AIO_DEFAULT_PARAMS = {
    'attrition_monthly_pct': 3.0,
    'absenteeism_pct':       10.0,
    'util_acc1_pct':         85.0,
    'util_gen_pct':          80.0,
    'util_sr_pct':           50.0,
    'fixed_days':            21,
}


def _build_aio_template_bytes() -> bytes:
    """Generate a clean, empty AIO Input template. Light/compact xlsx."""
    out = BytesIO()
    with pd.ExcelWriter(out, engine='xlsxwriter') as wr:
        book = wr.book
        f_hdr  = book.add_format({'bold': True, 'bg_color': '#1F3864',
                                  'font_color': 'white', 'align': 'center',
                                  'valign': 'vcenter', 'text_wrap': True, 'font_size': 11})
        f_title = book.add_format({'bold': True, 'font_size': 16, 'font_color': '#1F3864'})
        f_h2    = book.add_format({'bold': True, 'font_size': 12, 'font_color': '#1F3864'})
        f_body  = book.add_format({'text_wrap': True, 'valign': 'top', 'font_size': 11})

        # README
        ws = book.add_worksheet('_README')
        ws.hide_gridlines(2)
        ws.set_column('A:A', 28); ws.set_column('B:B', 80)
        ws.write(0, 0, f'📦 AIO Input Template — v{_AIO_VERSION}', f_title)
        ws.set_row(0, 28)
        ws.merge_range(1, 0, 1, 1,
            'Single file that bundles every input the Capacity cascade needs. '
            'Fill in only the sheets you want to use — leave others empty or delete them. '
            'When uploaded via "📦 Load AIO Input" the loader will auto-detect populated sheets '
            'and apply only the ones you check.', f_body)
        ws.set_row(1, 60)
        r = 3
        ws.write(r, 0, 'Sheet', f_hdr); ws.write(r, 1, 'Purpose', f_hdr); r += 1
        for sn, desc, _ in _AIO_SHEETS:
            if sn == '_README': continue
            ws.write(r, 0, sn, f_h2)
            ws.write(r, 1, desc, f_body)
            ws.set_row(r, 32); r += 1
        ws.write(r + 1, 0, 'Global_Parameters reference', f_h2); r += 2
        ws.write(r, 0, 'Parameter', f_hdr); ws.write(r, 1, 'Meaning / unit', f_hdr); r += 1
        for p, key in _AIO_GLOBAL_PARAM_MAP.items():
            ws.write(r, 0, p)
            ws.write(r, 1, f'Maps to session_state key "{key}".')
            r += 1
        ws.set_tab_color('#4472C4')

        # Global_Parameters — pre-filled with defaults
        gp_ws = book.add_worksheet('Global_Parameters')
        gp_ws.set_column('A:A', 30); gp_ws.set_column('B:B', 18)
        gp_ws.write(0, 0, 'Parameter', f_hdr); gp_ws.write(0, 1, 'Value', f_hdr)
        gp_r = 1
        for p_name, default_val in _AIO_DEFAULT_PARAMS.items():
            gp_ws.write(gp_r, 0, p_name)
            gp_ws.write(gp_r, 1, default_val)
            gp_r += 1
        gp_ws.set_tab_color('#70AD47')

        # All other data sheets — header row only
        for sn, _, cols in _AIO_SHEETS:
            if sn in ('_README', 'Global_Parameters'): continue
            sws = book.add_worksheet(sn)
            for ci, col in enumerate(cols):
                sws.write(0, ci, col, f_hdr)
            sws.set_column(0, max(0, len(cols) - 1), 18)
            sws.set_tab_color('#5B9BD5')
    return out.getvalue()


def _parse_aio_file(uploaded_file):
    """Read AIO file. Returns dict {sheet_name: {'df': DataFrame, 'rows': int, 'has_data': bool, 'missing_cols': [..]}}"""
    if uploaded_file is None:
        return {}
    try:
        uploaded_file.seek(0)
        data = uploaded_file.read()
    except Exception:
        return {}
    try:
        xl = pd.ExcelFile(BytesIO(data))
    except Exception as _e:
        _log_event('error', f"AIO file unreadable: {_e}")
        return {}
    parsed = {'_raw_bytes': data, '_sheet_names': xl.sheet_names}
    for sn, _, required_cols in _AIO_SHEETS:
        if sn not in xl.sheet_names:
            continue
        try:
            df = pd.read_excel(BytesIO(data), sheet_name=sn)
            df.columns = df.columns.astype(str).str.strip()
        except Exception as _e:
            _log_event('warn', f"AIO sheet '{sn}' failed to parse: {_e}")
            continue
        non_empty = df.dropna(how='all')
        missing = []
        if required_cols and not non_empty.empty:
            present = set(c.lower().strip() for c in df.columns)
            missing = [c for c in required_cols if c.lower().strip() not in present]
        parsed[sn] = {
            'df':           df,
            'rows':         len(non_empty),
            'has_data':     not non_empty.empty,
            'missing_cols': missing,
        }
    return parsed


def _synthesize_vol_file(vol_df, srs_df=None, dc_df=None, ip_df=None) -> bytes:
    """Build a synthetic Volume Excel (Query result + srs + dc + Ideal sheets) for downstream parsing."""
    out = BytesIO()
    with pd.ExcelWriter(out, engine='xlsxwriter') as wr:
        if vol_df is not None and not vol_df.empty:
            vol_df.to_excel(wr, sheet_name='Query result', index=False)
        if srs_df is not None and not srs_df.empty:
            srs_df.to_excel(wr, sheet_name='srs', index=False)
        if dc_df is not None and not dc_df.empty:
            dc_df.to_excel(wr, sheet_name='dc', index=False)
        if ip_df is not None and not ip_df.empty:
            ip_df.to_excel(wr, sheet_name='Ideal', index=False)
    return out.getvalue()


def _synthesize_hc_file(hc_df) -> bytes:
    """Build a synthetic HC Excel with a single 'Weekly Report' sheet."""
    out = BytesIO()
    with pd.ExcelWriter(out, engine='xlsxwriter') as wr:
        hc_df.to_excel(wr, sheet_name='Weekly Report', index=False)
    return out.getvalue()


class _BytesUploadedFile:
    """Wraps bytes as a file-like object compatible with _load_volume_aht / _process_hc_report."""
    def __init__(self, name: str, data: bytes):
        self.name  = name
        self.size  = len(data)
        self._data = data
        self._buf  = BytesIO(data)
    def read(self, *a, **kw):
        return self._buf.read(*a, **kw)
    def seek(self, pos, *a, **kw):
        return self._buf.seek(pos, *a, **kw)
    def getbuffer(self):
        return self._buf.getbuffer()


def _apply_aio_selections(parsed, selections):
    """Apply selected AIO sheets to session_state.
    selections: dict {sheet_name: bool}
    Returns: dict with status info per sheet."""
    results = {}
    # ── 1. Global_Parameters ──
    if selections.get('Global_Parameters') and 'Global_Parameters' in parsed:
        try:
            with _LogTimer("AIO — Global Parameters"):
                gp_df = parsed['Global_Parameters']['df']
                applied = []
                for _, row in gp_df.iterrows():
                    p_name = str(row.get('Parameter', '')).strip()
                    if not p_name or p_name.lower() == 'nan': continue
                    val = row.get('Value', None)
                    if pd.isna(val): continue
                    sess_key = _AIO_GLOBAL_PARAM_MAP.get(p_name)
                    if sess_key:
                        try:
                            st.session_state[sess_key] = float(val) if sess_key != 'gp_fixed_days' else int(val)
                            applied.append(p_name)
                        except Exception:
                            pass
                _log_event('success', f"Global Parameters applied: {applied}")
                results['Global_Parameters'] = {'ok': True, 'detail': f"{len(applied)} params"}
        except Exception as _e:
            _log_event('error', f"Global Parameters failed: {_e}")
            results['Global_Parameters'] = {'ok': False, 'detail': str(_e)}

    # ── 2. Volume + SRS + DC + Ideal_Pairs ──> synthesize a single vol file ──
    use_vol = selections.get('Volume') and 'Volume' in parsed and parsed['Volume']['has_data']
    if use_vol:
        try:
            with _LogTimer("AIO — Volume + SRS + DC synthesis"):
                vol_df = parsed['Volume']['df']
                srs_df = parsed.get('SRS', {}).get('df') if selections.get('SRS') else None
                dc_df  = parsed.get('DC',  {}).get('df') if selections.get('DC')  else None
                ip_df  = parsed.get('Ideal_Pairs', {}).get('df') if selections.get('Ideal_Pairs') else None
                synth_bytes = _synthesize_vol_file(vol_df, srs_df, dc_df, ip_df)
                synth_file  = _BytesUploadedFile('AIO_synth_volume.xlsx', synth_bytes)
                st.session_state['_aio_synth_vol_file']  = synth_file
                st.session_state['_aio_synth_vol_bytes'] = synth_bytes
                # Pre-populate _vol_file_bytes so downstream readers find srs/dc immediately
                st.session_state['_vol_file_bytes'] = synth_bytes
                # Run the actual loader to populate df_clean
                _aio_log = lambda m: _log_event('info', m)
                df_vol = _load_volume_aht(synth_file, _aio_log)
                # If Ideal_Pairs was provided as a separate sheet but no ideal mapping yet, apply
                if ip_df is not None and not ip_df.empty and 'Ideal Proc' not in df_vol.columns:
                    try:
                        ip_file = _BytesUploadedFile('AIO_ideal.xlsx',
                            _synthesize_vol_file(None, None, None, ip_df))
                        df_vol = _apply_ideal_pairs(df_vol, ip_file, _aio_log)
                    except Exception as _e_ip:
                        _log_event('warn', f"Ideal Pairs apply failed (will fall back to Proc/Rev Role): {_e_ip}")
                # If no ideal pairs at all, mirror real roles
                if 'Ideal Proc' not in df_vol.columns:
                    df_vol['Ideal Proc'] = df_vol.get('Proc Role', 'Accountant I')
                    df_vol['Ideal Rev']  = df_vol.get('Rev Role',  'Sr. Accountant')
                # Clean dates / numerics (mirrors Step 1 pre-processing)
                for _dc_col in ['Go Live', 'Final Service Date']:
                    if _dc_col in df_vol.columns:
                        df_vol[_dc_col] = pd.to_datetime(df_vol[_dc_col], errors='coerce')
                if 'MRR' in df_vol.columns:
                    df_vol['MRR'] = (df_vol['MRR'].astype(str)
                                     .str.replace(r'[$, ]', '', regex=True))
                    df_vol['MRR'] = pd.to_numeric(df_vol['MRR'], errors='coerce').fillna(0.0)
                for _nc in ['Capacity Processing Hours', 'Capacity reviewing hours',
                            'Closed tickets with Proc time', 'Closed tickets with rev time',
                            '>>> FINAL Capacity Proc AHT', '>>> FINAL Capacity Rev AHT']:
                    if _nc in df_vol.columns:
                        df_vol[_nc] = pd.to_numeric(df_vol[_nc], errors='coerce').fillna(0.0)
                    else:
                        df_vol[_nc] = 0.0
                # Build df_clients_unique
                _duc_agg = {'MRR': 'max',
                            'Go Live':            lambda x: x.dropna().iloc[0] if not x.dropna().empty else pd.NaT,
                            'Final Service Date': lambda x: x.dropna().iloc[0] if not x.dropna().empty else pd.NaT}
                if 'record_id' in df_vol.columns:
                    _duc_agg['record_id'] = lambda x: next((v for v in x if str(v).strip()), '')
                df_unique = df_vol.groupby('client_name', as_index=False).agg(_duc_agg)
                st.session_state.df_clean          = df_vol.copy()
                st.session_state.df_clients_unique = df_unique.copy()
                try:
                    _build_client_master_map()
                except Exception as _e_map:
                    _log_event('warn', f"client_master_map rebuild skipped: {_e_map}")
                results['Volume'] = {'ok': True, 'detail': f"{len(df_vol):,} rows"}
        except Exception as _e:
            _log_event('error', f"Volume processing failed: {_e}")
            results['Volume'] = {'ok': False, 'detail': str(_e)}

    # ── 3. HC_Weekly ──
    if selections.get('HC_Weekly') and 'HC_Weekly' in parsed and parsed['HC_Weekly']['has_data']:
        try:
            with _LogTimer("AIO — HC Weekly Report"):
                hc_df = parsed['HC_Weekly']['df']
                hc_bytes = _synthesize_hc_file(hc_df)
                st.session_state['_hc_file_bytes'] = hc_bytes
                st.session_state['_hc_raw_df']     = hc_df
                st.session_state.hc_data = _process_hc_report(hc_bytes)
                _hcl = st.session_state.hc_data
                _log_event('success',
                    f"HC parsed via AIO: total={_hcl.get('total',0)} "
                    f"AMs={len(_hcl.get('by_am_email', {}) or {})} "
                    f"GAs={len(_hcl.get('by_ga_email', {}) or {})}")
                results['HC_Weekly'] = {'ok': True, 'detail': f"{len(hc_df):,} rows"}
        except Exception as _e:
            _log_event('error', f"HC processing failed: {_e}")
            results['HC_Weekly'] = {'ok': False, 'detail': str(_e)}

    # ── 4. HubSpot (optional) ──
    if selections.get('HubSpot') and 'HubSpot' in parsed and parsed['HubSpot']['has_data']:
        try:
            with _LogTimer("AIO — HubSpot"):
                hs_df = parsed['HubSpot']['df']
                # Save raw bytes so _parse_hubspot_file can run via file path
                out = BytesIO()
                with pd.ExcelWriter(out, engine='xlsxwriter') as wr:
                    hs_df.to_excel(wr, index=False)
                hs_file = _BytesUploadedFile('AIO_hubspot.xlsx', out.getvalue())
                st.session_state['hs_parsed'] = _parse_hubspot_file(hs_file)
                results['HubSpot'] = {'ok': True, 'detail': f"{len(hs_df):,} rows"}
        except Exception as _e:
            _log_event('error', f"HubSpot processing failed: {_e}")
            results['HubSpot'] = {'ok': False, 'detail': str(_e)}

    return results


class _LogTimer:
    """Context manager: logs a 'start' event on enter, 'end' on exit with duration.
    Usage:  with _LogTimer('Loading volume file'): ... do work ...
    """
    def __init__(self, msg: str, level_end: str = 'success'):
        self.msg = msg
        self.level_end = level_end
        self._t0 = None
    def __enter__(self):
        import time
        self._t0 = time.time()
        _log_event('start', self.msg)
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        dur_ms = (time.time() - self._t0) * 1000
        if exc_type is not None:
            _log_event('error', f"{self.msg} — FAILED: {exc_val}", duration_ms=dur_ms)
        else:
            _log_event(self.level_end, f"{self.msg} — done", duration_ms=dur_ms)
        return False   # never swallow exceptions


AFFECTS_OPTIONS = [
    "Vol Proc",
    "Vol Rev",
    "AHT Proc",
    "AHT Rev",
    "Vol Proc + Vol Rev",
    "AHT Proc + AHT Rev",
    "All (Vol + AHT)",
]

# --- INITIALIZE SESSION STATE (INTERACTIVE TABLES) ---
if "automations_df" not in st.session_state:
    st.session_state.automations_df = pd.DataFrame(columns=[
        "Confirmed", "Initiative Name", "POD", "PMS", "Client", "Task (Type - Subtype)",
        "Affects",
        "M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"
    ])

meses_hrs_cols = [f"M{i+1} (Hrs)" for i in range(7)]
meses_fte_cols = [f"M{i+1} (FTEs)" for i in range(7)]

meses_pct_cols = [f"M{i+1} (%)" for i in range(7)]   # for door-count variation

if "historical_df" not in st.session_state:
    st.session_state.historical_df = pd.DataFrame(columns=["Confirmed", "POD", "Client", "Required Role"] + meses_hrs_cols)
elif "Confirmed" not in st.session_state.historical_df.columns:
    st.session_state.historical_df.insert(0, "Confirmed", False)
if "POD" not in st.session_state.historical_df.columns:
    st.session_state.historical_df.insert(1, "POD", "")

if "doorcount_df" not in st.session_state:
    st.session_state.doorcount_df = pd.DataFrame(
        columns=["Confirmed", "Client", "POD"] + meses_pct_cols
    )

if "reductions_df" not in st.session_state:
    st.session_state.reductions_df = pd.DataFrame(columns=["Confirmed", "POD", "Client", "Required Role"] + meses_hrs_cols)
else:
    if "Confirmed" not in st.session_state.reductions_df.columns:
        st.session_state.reductions_df.insert(0, "Confirmed", False)
    if "POD" not in st.session_state.reductions_df.columns:
        st.session_state.reductions_df.insert(1, "POD", "")

if "s4v2_hist_df" not in st.session_state:
    st.session_state.s4v2_hist_df = pd.DataFrame(
        columns=["Confirmed", "POD", "Client", "Required Role"] + meses_hrs_cols)
if "s4v2_red_df" not in st.session_state:
    st.session_state.s4v2_red_df = pd.DataFrame(
        columns=["Confirmed", "POD", "Client", "Required Role"] + meses_hrs_cols)
if "s4v2_doorcount_df" not in st.session_state:
    st.session_state.s4v2_doorcount_df = pd.DataFrame(
        columns=["Confirmed", "Client", "POD"] + meses_pct_cols)

if "hs_sync_choice" not in st.session_state:
    st.session_state.hs_sync_choice = None          # None | "yes" | "skip"
if "hs_parsed" not in st.session_state:
    st.session_state.hs_parsed = None               # parsed HubSpot DataFrame
if "hs_recon_df" not in st.session_state:
    st.session_state.hs_recon_df = None             # reconciliation editable df
if "hs_client_overrides" not in st.session_state:
    st.session_state.hs_client_overrides = {}       # {client_name: {mrr, start_date, fsd, is_terminating}}
if "hs_onboarding_clients" not in st.session_state:
    st.session_state.hs_onboarding_clients = None   # df of new onboarding clients for AI prediction
if "_ob_replace_set" not in st.session_state:
    st.session_state["_ob_replace_set"] = set()     # clients checked for AI-prediction replacement
if "s2_efficiency_choice" not in st.session_state:
    st.session_state.s2_efficiency_choice = None  # None | "yes" | "skip"

if "va_client_name" not in st.session_state:
    st.session_state["va_client_name"] = ""
if "va_mrr" not in st.session_state:
    st.session_state["va_mrr"] = 0.0
if "va_pms" not in st.session_state:
    st.session_state["va_pms"] = ""

if "ai_manual_clients" not in st.session_state:
    st.session_state.ai_manual_clients = pd.DataFrame(columns=[
        "Company Name", "POD", "Go Live Date", "MRR ($)", "PMS",
        "Res Doors", "Res Properties", "Comm Doors", "Comm Properties",
        "SQFT Commercial", "Corp Books"
    ])
elif "POD" not in st.session_state.ai_manual_clients.columns:
    st.session_state.ai_manual_clients.insert(1, "POD", "")

meses_mrr_cols = [f"M{i+1} ($)" for i in range(7)]

if "ramp_df" not in st.session_state:
    st.session_state.ramp_df = pd.DataFrame(
        columns=["Confirmed", "POD", "Client", "Required Role"] + meses_fte_cols
    )
else:
    if "Confirmed" not in st.session_state.ramp_df.columns:
        st.session_state.ramp_df.insert(0, "Confirmed", False)
    if "POD" not in st.session_state.ramp_df.columns:
        st.session_state.ramp_df.insert(1, "POD", "")
    # Migrate old Hrs columns to FTEs columns
    for _old, _new in zip(meses_hrs_cols, meses_fte_cols):
        if _old in st.session_state.ramp_df.columns and _new not in st.session_state.ramp_df.columns:
            st.session_state.ramp_df = st.session_state.ramp_df.rename(columns={_old: _new})

if "manual_mrr_df" not in st.session_state:
    st.session_state.manual_mrr_df = pd.DataFrame(
        columns=["Confirmed", "POD", "Client"] + meses_mrr_cols
    )
else:
    if "Confirmed" not in st.session_state.manual_mrr_df.columns:
        st.session_state.manual_mrr_df.insert(0, "Confirmed", False)
    if "POD" not in st.session_state.manual_mrr_df.columns:
        st.session_state.manual_mrr_df.insert(1, "POD", "")

_rev_hc_mrr_cols = [f"M{i+1} ($)" for i in range(7)]
_rev_hc_fte_cols = [f"M{i+1} (FTEs)" for i in range(7)]
if "rev_hc_mrr_df" not in st.session_state:
    st.session_state.rev_hc_mrr_df = pd.DataFrame([[0.0] * 7], columns=_rev_hc_mrr_cols)
if "rev_hc_hc_df" not in st.session_state:
    st.session_state.rev_hc_hc_df = pd.DataFrame(
        {"Role": roles_permitidos, **{c: [0.0] * len(roles_permitidos) for c in _rev_hc_fte_cols}}
    )

# ── MRR Growth Manual Adjustment (Step 2 tab) ─────────────────────────────
if "s2_mrr_growth_df" not in st.session_state:
    # M1 & M2 read-only (past/baseline); M3-M7 editable, pre-seeded with default 5%
    st.session_state.s2_mrr_growth_df = pd.DataFrame([{
        "M1 (%)": 0.0, "M2 (%)": 0.0,
        "M3 (%)": 5.0, "M4 (%)": 5.0, "M5 (%)": 5.0, "M6 (%)": 5.0, "M7 (%)": 5.0
    }])

# ── Step 4 v2 scenario adjuster session state ─────────────────────────────
_s4v2_mc = [f"M{i+1}" for i in range(7)]
if "s4v2_hc_adj_df" not in st.session_state:
    _hc_init = []
    for _rl in roles_permitidos:
        _hc_init.append({"Confirmed": False, "Direction": "↑ Ramp Up",   "Role": _rl, **{c: 0.0 for c in _s4v2_mc}})
        _hc_init.append({"Confirmed": False, "Direction": "↓ Ramp Down", "Role": _rl, **{c: 0.0 for c in _s4v2_mc}})
    st.session_state.s4v2_hc_adj_df = pd.DataFrame(_hc_init)
elif "Confirmed" not in st.session_state.s4v2_hc_adj_df.columns:
    st.session_state.s4v2_hc_adj_df.insert(0, "Confirmed", False)
if "s4v2_mrr_adj_df" not in st.session_state:
    st.session_state.s4v2_mrr_adj_df = pd.DataFrame([
        {"Confirmed": False, "Adjustment": "⊕ New MRR",   **{c: 0.0 for c in _s4v2_mc}},
        {"Confirmed": False, "Adjustment": "⊖ Churn MRR", **{c: 0.0 for c in _s4v2_mc}},
    ])
elif "Confirmed" not in st.session_state.s4v2_mrr_adj_df.columns:
    st.session_state.s4v2_mrr_adj_df.insert(0, "Confirmed", False)
if "s4v2_hrs_role_df" not in st.session_state:
    _hrs_init = [{"Confirmed": False, "Role": _rl, **{c: 0.0 for c in _s4v2_mc}} for _rl in roles_permitidos]
    st.session_state.s4v2_hrs_role_df = pd.DataFrame(_hrs_init)
elif "Confirmed" not in st.session_state.s4v2_hrs_role_df.columns:
    st.session_state.s4v2_hrs_role_df.insert(0, "Confirmed", False)
_s4v2_auto_cols = ["Confirmed", "Initiative Name", "POD", "PMS", "Client", "Task (Type - Subtype)", "Affects",
                   "M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"]
if "s4v2_auto_df" not in st.session_state:
    st.session_state.s4v2_auto_df = pd.DataFrame(columns=_s4v2_auto_cols)

if "s4v2_ai_hrs" not in st.session_state:
    # Stores AI-predicted productive hours per role for each projected month
    st.session_state.s4v2_ai_hrs = {_rl: [0.0]*7 for _rl in roles_permitidos}

# ── Defaults so variables are always defined (overwritten by widgets in tab1 ⚙️ expander) ──
mrr_growth_pct    = 0.05   # 5%  — overwritten by gp_mrr_growth widget
growth_budget_pct = 0.40   # 40% — overwritten by gp_growth_budget widget
cost_acc1 = 1140.0; cost_acc2 = 1369.0; cost_gen = 1900.0; cost_ga2 = 2350.0; cost_sr = 2536.0
cost_map  = {'Accountant I': cost_acc1, 'Accountant II': cost_acc2,
             'General Accountant': cost_gen, 'General Accountant II': cost_ga2, 'Sr. Accountant': cost_sr}
absenteeism = 0.10; attrition = 0.03
util_acc1 = 0.85;  util_gen  = 0.80;  util_sr = 0.50
utilization_map = {'Accountant I': util_acc1, 'Accountant II': util_acc1,
                   'General Accountant': util_gen, 'General Accountant II': util_gen, 'Sr. Accountant': util_sr}
calc_mode  = "Fixed days per month"; fixed_days = 22
holidays_per_month = {mes: 0 for mes in meses_proyeccion}

# ── START OVER ───────────────────────────────────────────────────────────────
_render_event_log(st.sidebar)
st.sidebar.divider()
if st.sidebar.button("🔄 Start Over", use_container_width=True, key="start_over_btn"):
    st.session_state.clear()
    st.rerun()

# ── HELP / GLOSSARY ──────────────────────────────────────────────────────────
st.sidebar.divider()
if st.sidebar.button("❓ Help & Glossary", use_container_width=True, key="_help_btn"):
    st.session_state['_show_glossary'] = not st.session_state.get('_show_glossary', False)

# ── SIDEBAR COLLAPSE HINT ────────────────────────────────────────────────────
st.sidebar.markdown(
    "<small>💡 Press **`<`** on the left edge to collapse, **`>`** to expand for navigation.</small>",
    unsafe_allow_html=True,
)

# ── SCENARIO MANAGER IN SIDEBAR ──────────────────────────────────────────────
st.sidebar.divider()
with st.sidebar.expander("📦 Scenario Manager", expanded=False):
    _scenarios = _list_scenarios()

    if _scenarios:
        _sc_options = {f"{s['name']}  ({s['saved_at'][:10]})  — {s['clients']} clients": s for s in _scenarios}
        _selected_sc_label = st.selectbox("Load scenario into app:", options=list(_sc_options.keys()), key="sc_select")
        if st.button("⬆️ Load Selected Scenario", key="sc_load_btn"):
            _sc = _load_scenario(_sc_options[_selected_sc_label]['path'])
            st.session_state.pipeline_vol_merged  = _sc['vol_merged']
            st.session_state.pipeline_new_clients = _sc['new_clients']
            st.session_state.active_scenario      = _sc
            # Clear downstream cache so Step 1 re-reads from scenario
            for _k in ['df_clean', 'df_clients_unique', 'calc_data', 'final_dashboards']:
                st.session_state.pop(_k, None)
            st.success(f"Loaded: {_sc['name']}")
            st.rerun()

        if st.button("🗑️ Delete Selected Scenario", key="sc_del_btn"):
            os.remove(_sc_options[_selected_sc_label]['path'])
            st.success("Deleted.")
            st.rerun()
    else:
        st.info("No saved scenarios yet.")

    if "active_scenario" in st.session_state:
        st.caption(f"Active: **{st.session_state.active_scenario['name']}**")

# ── Sidebar scroll forwarder (JS) ────────────────────────────────────────────
# CSS alone does not fix the "wheel gets trapped on buttons/dividers" issue —
# we attach a capture-phase wheel listener on the sidebar that manually scrolls
# the inner container, bypassing any child element that stops propagation.
import streamlit.components.v1 as _stc_sb_scroll
_stc_sb_scroll.html("""
<script>
(function(){
    var doc = window.parent.document;
    if (doc.__capSidebarScrollInit) return;

    function findScrollableAncestor(el, stopAt) {
        while (el && el !== stopAt) {
            var cs = window.getComputedStyle(el);
            if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll')
                && el.scrollHeight > el.clientHeight + 1) {
                return el;
            }
            el = el.parentElement;
        }
        return null;
    }

    function attach() {
        var sb = doc.querySelector('section[data-testid="stSidebar"]');
        if (!sb) { setTimeout(attach, 300); return; }
        doc.__capSidebarScrollInit = true;

        // Pick the inner scroll container
        var container = sb.querySelector('[data-testid="stSidebarContent"]')
                     || sb.querySelector('[data-testid="stSidebarUserContent"]')
                     || sb.firstElementChild;
        if (container) {
            container.style.overflowY = 'auto';
            container.style.overscrollBehavior = 'contain';
        }

        sb.addEventListener('wheel', function(ev){
            var c = doc.querySelector('section[data-testid="stSidebar"] [data-testid="stSidebarContent"]')
                 || doc.querySelector('section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]')
                 || (doc.querySelector('section[data-testid="stSidebar"]') || {}).firstElementChild;
            // If the wheel originated inside a nested scrollable (e.g. a table),
            // let the browser handle it normally.
            var nested = findScrollableAncestor(ev.target, c);
            if (nested && nested !== c) return;
            if (c && c.scrollHeight > c.clientHeight + 1) {
                c.scrollTop += ev.deltaY;
                ev.preventDefault();
                ev.stopPropagation();
            }
        }, { passive: false, capture: true });
    }
    attach();
})();
</script>
""", height=0)

# ── Scroll-position preservation + thin loading bar for all widget interactions ──
st.markdown("""<script>
(function(){
    var doc = window.parent.document;

    /* ── 1. Scroll preservation via MutationObserver ── */
    var _scrollKey = 'cov_scroll_pos';
    var _scrollLocked = false;
    /* stMain is the real scroll container in current Streamlit; section.main
       is the legacy fallback for older versions. */
    function getMain(){
        return doc.querySelector('section[data-testid="stMain"]')
            || doc.querySelector('section.main');
    }

    function saveScroll(){
        var m = getMain();
        if(m && m.scrollTop > 0) sessionStorage.setItem(_scrollKey, m.scrollTop);
    }
    function restoreScroll(){
        var saved = sessionStorage.getItem(_scrollKey);
        if(!saved) return;
        var m = getMain();
        if(m){ m.scrollTop = parseInt(saved, 10); }
    }

    /* ── 2. Thin top progress bar ── */
    var bar = doc.getElementById('cov-top-bar');
    if(!bar){
        bar = doc.createElement('div');
        bar.id = 'cov-top-bar';
        bar.style.cssText = [
            'position:fixed','top:0','left:0','height:3px','width:0',
            'background:linear-gradient(90deg,#3b82f6,#6366f1)',
            'z-index:999997','transition:width 0.4s ease,opacity 0.3s ease',
            'opacity:0','pointer-events:none'
        ].join(';');
        doc.body.appendChild(bar);
    }
    var _barTimer = null;
    function showBar(){
        clearTimeout(_barTimer);
        bar.style.opacity = '1';
        bar.style.width   = '65%';
    }
    function hideBar(){
        bar.style.width = '100%';
        _barTimer = setTimeout(function(){
            bar.style.opacity = '0';
            setTimeout(function(){ bar.style.width = '0'; }, 350);
        }, 250);
    }

    /* ── 3. Wire up widget clicks → show bar + save scroll ── */
    doc.addEventListener('click', function(e){
        var el = e.target.closest(
            '[data-testid="stButton"] button,' +
            '[data-testid="stTabs"] button[role="tab"],' +
            '[data-baseweb="radio"] label,' +
            '[data-baseweb="select"] [role="option"],' +
            'details summary'
        );
        if(el){ saveScroll(); showBar(); }
    }, true);
    doc.addEventListener('change', function(e){
        var el = e.target.closest('select,input[type="radio"],input[type="checkbox"]');
        if(el){ saveScroll(); showBar(); }
    }, true);

    /* ── 4. MutationObserver: detect Streamlit re-render → restore scroll + hide bar ── */
    var _mut = null;
    function attachObserver(){
        var main = getMain();
        if(!main){ setTimeout(attachObserver, 300); return; }
        if(_mut) _mut.disconnect();
        _mut = new MutationObserver(function(){
            clearTimeout(_barTimer);
            _barTimer = setTimeout(function(){
                restoreScroll();
                hideBar();
                /* Jiggle ±1px after content settles to unstick the browser's
                   scroll engine — fixes the "arrow keys work but wheel/drag don't" issue */
                setTimeout(function(){
                    var m = getMain();
                    if(m){ var t = m.scrollTop; m.scrollTop = t + 1; m.scrollTop = t; }
                }, 80);
            }, 250);
        });
        _mut.observe(main, { childList: true, subtree: true });
    }
    attachObserver();
})();
</script>""", unsafe_allow_html=True)

# ── Main content wheel forwarder (JS) ────────────────────────────────────────
# Streamlit's `st.dataframe` (and Plotly, AgGrid, etc.) trap wheel events so
# the mouse wheel only scrolls the inner table — not the page — when the
# cursor hovers over a waterfall. When the inner table has no more room to
# scroll in the wheel direction, OR when the table content fits without its
# own scrollbar (common for collapsed groups), we need to forward the wheel
# to the main page scroll container. This listener does exactly that.
import streamlit.components.v1 as _stc_main_scroll
_stc_main_scroll.html("""
<script>
(function(){
    var doc = window.parent.document;
    var win = window.parent;
    if (doc.__capMainScrollInit) return;
    doc.__capMainScrollInit = true;

    function isScrollable(el){
        if (!el || el === doc.body || el === doc.documentElement) return false;
        var cs = win.getComputedStyle(el);
        var oy = cs.overflowY;
        return (oy === 'auto' || oy === 'scroll') && el.scrollHeight > el.clientHeight + 1;
    }

    function findInnerScrollable(startEl, stopAt){
        var el = startEl;
        while (el && el !== stopAt && el !== doc.body){
            if (isScrollable(el)) return el;
            el = el.parentElement;
        }
        return null;
    }

    function pageScroller(){
        // Streamlit app main scroll container.
        // stMain first (current Streamlit), then legacy section.main.
        // NEVER fall back to '[data-testid="stAppViewContainer"] section' —
        // that matches the SIDEBAR (first <section> in the container) and
        // forwarding wheel deltas to it silently kills page scrolling.
        return doc.querySelector('section[data-testid="stMain"]')
            || doc.querySelector('section.main')
            || doc.scrollingElement
            || doc.documentElement;
    }

    doc.addEventListener('wheel', function(ev){
        // Ignore sidebar (handled by its own listener)
        var sb = doc.querySelector('section[data-testid="stSidebar"]');
        if (sb && sb.contains(ev.target)) return;

        var page = pageScroller();
        // Find innermost scrollable ancestor of the wheel target
        var inner = findInnerScrollable(ev.target, page);
        if (!inner){
            // No nested scroller — browser default handles page scroll
            return;
        }
        // If inner can still scroll in the wheel direction, let it.
        var dy = ev.deltaY;
        var atTop    = inner.scrollTop <= 0;
        var atBottom = (inner.scrollTop + inner.clientHeight) >= (inner.scrollHeight - 1);
        if ((dy < 0 && !atTop) || (dy > 0 && !atBottom)){
            return; // inner consumes it naturally
        }
        // Forward to page
        if (page){
            page.scrollTop += dy;
            ev.preventDefault();
            ev.stopPropagation();
        }
    }, { passive: false, capture: true });

    // ── MutationObserver: auto-refresh scroll whenever content changes ────
    function refreshScroll(){
        win.dispatchEvent(new Event('resize'));
        var p = pageScroller();
        if (p) { var t = p.scrollTop; p.scrollTop = t + 1; p.scrollTop = t; }
    }
    var _capObserver = new MutationObserver(function(){ refreshScroll(); });
    var _capTarget = doc.querySelector('[data-testid="stMainBlockContainer"]')
                  || doc.querySelector('[data-testid="stAppViewBlockContainer"]')
                  || doc.querySelector('.main .block-container')
                  || doc.querySelector('section[data-testid="stMain"]')
                  || doc.querySelector('section.main');
    if (_capTarget) _capObserver.observe(_capTarget, { childList: true, subtree: false });

    // ── Floating "Fix Scroll" hint pill ──────────────────────────────────
    if (!doc.getElementById('cap-fix-scroll-btn')) {
        var _btn = doc.createElement('button');
        _btn.id = 'cap-fix-scroll-btn';
        _btn.title = 'Click to unlock scroll — or press the ↓ arrow key on your keyboard';
        _btn.innerHTML = '⇕&nbsp;<span style="font-size:11px;font-weight:600;letter-spacing:0.02em">Scroll stuck? Press ↓ or click</span>';
        _btn.style.cssText = [
            'position:fixed',
            'bottom:18px',
            'right:18px',
            'z-index:99999',
            'padding:0 14px',
            'height:34px',
            'border-radius:17px',
            'border:1.5px solid rgba(255,255,255,0.18)',
            'background:rgba(30,33,48,0.92)',
            'color:#cdd3f0',
            'font-size:15px',
            'cursor:pointer',
            'box-shadow:0 2px 12px rgba(0,0,0,0.5)',
            'display:flex',
            'align-items:center',
            'gap:4px',
            'transition:background 0.2s',
            'white-space:nowrap',
            'line-height:1',
        ].join(';');
        _btn.onmouseover = function(){ _btn.style.background = 'rgba(59,130,246,0.85)'; };
        _btn.onmouseout  = function(){ _btn.style.background = 'rgba(30,33,48,0.92)'; };
        _btn.onclick = function(){
            refreshScroll();
            _btn.style.background = 'rgba(34,197,94,0.85)';
            setTimeout(function(){ _btn.style.background = 'rgba(30,33,48,0.92)'; }, 700);
        };
        doc.body.appendChild(_btn);
    }
})();
</script>
""", height=0)


# ==========================================
# INITIAL CONFIGURATION TABS
# ==========================================
_tab_names = [
    "📂 Data Load & Filters",
    "📊 New Client per Volume & AHT",
    "🧠 New Client Prediction",
    "🔄 Recon",
    "📊 Actual Hours Distribution",
]
_tabs              = st.tabs(_tab_names)
tab1               = _tabs[0]
tab_vol_aht        = _tabs[1]
tab_predict        = _tabs[2]
tab_recon          = _tabs[3]
tab_actual_hours   = _tabs[4]
tab_params   = None   # removed — parameters now live inside tab1
tab_pipe     = None
tab3         = None
_data_loaded = "df_clean" in st.session_state

# ── Programmatic tab navigation via JS ───────────────────────────────────────
if '_nav_tab_idx' in st.session_state:
    _nav_idx = st.session_state.pop('_nav_tab_idx')
    import streamlit.components.v1 as _stc
    _stc.html(f"""<script>
    setTimeout(function(){{
        var tabs=window.parent.document.querySelectorAll('[data-baseweb="tab"]');
        if(tabs.length>{_nav_idx})tabs[{_nav_idx}].click();
    }},250);
    </script>""", height=0)

lista_clientes = ["All"]
lista_tareas   = ["All"]
lista_pods     = []
lista_pms      = []
# Filter state — always initialised so module-level code that references these
# (e.g. cascade lines that run in the same render) never hits a NameError.
selected_pods          = []
selected_srs           = []
selected_clients_final = []

with tab1:
    # ── Apply pending params config load BEFORE any widgets are instantiated ──
    if '_pending_params_load' in st.session_state:
        for _pk, _pv in st.session_state.pop('_pending_params_load').items():
            st.session_state[_pk] = _pv

    # ── Restore filter state from session state (survives reruns & pipeline flow) ──
    # These globals may not be (re)assigned if uploaded_file is falsy, so always
    # pull the last-known values from session state as a safe fallback.
    selected_pods          = st.session_state.get('_filt_pods',    [])
    selected_srs           = st.session_state.get('_filt_srs',     [])
    selected_clients_final = st.session_state.get('_filt_clients', [])

    # ── Global Parameters (collapsed by default) ──────────────────────────────
    with st.expander("⚙️ Global Parameters", expanded=False):
        gp_col1, gp_col2 = st.columns(2)

        with gp_col1:
            st.subheader("💰 Monthly Cost per Role ($)")
            cost_acc1 = st.number_input("Accountant I",       value=1140.0, key="gp_cost_acc1")
            cost_acc2 = st.number_input("Accountant II",      value=1369.0, key="gp_cost_acc2")
            cost_gen  = st.number_input("General Accountant", value=1900.0, key="gp_cost_gen")
            cost_ga2  = st.number_input("General Accountant II", value=2350.0, key="gp_cost_ga2")
            cost_sr   = st.number_input("Sr. Accountant",     value=2536.0, key="gp_cost_sr")
            cost_map  = {
                'Accountant I':       cost_acc1,
                'Accountant II':      cost_acc2,
                'General Accountant': cost_gen,
                'General Accountant II': cost_ga2,
                'Sr. Accountant':     cost_sr,
            }

            st.subheader("📉 Shrinkage")
            absenteeism = st.number_input("Absenteeism (%) – Max 10%", min_value=0.0, max_value=10.0, value=10.0, key="gp_abs") / 100
            attrition   = st.number_input("Attrition (%)",             min_value=0.0, value=3.0,  key="gp_att") / 100

        with gp_col2:
            st.subheader("🎯 Utilization by Role (%)")
            util_acc1 = st.number_input("Accountant I & II",  value=85.0, key="gp_util_acc1") / 100
            util_gen  = st.number_input("General Accountant", value=80.0, key="gp_util_gen")  / 100
            util_sr   = st.number_input("Sr. Accountant",     value=50.0, key="gp_util_sr")   / 100
            utilization_map = {
                'Accountant I':       util_acc1,
                'Accountant II':      util_acc1,
                'General Accountant': util_gen,
                'General Accountant II': util_gen,
                'Sr. Accountant':     util_sr,
            }

            st.subheader("📈 Growth Forecast")
            mrr_growth_pct    = st.number_input(
                "MRR Projected Growth (%)",
                min_value=0.0, max_value=200.0, value=5.0, step=0.5,
                help="Default monthly MRR growth % applied to M3–M7 in the MRR Growth tab.",
                key="gp_mrr_growth"
            ) / 100
            growth_budget_pct = st.number_input(
                "Growth Budget (%)",
                min_value=0.0, max_value=100.0, value=40.0, step=1.0,
                help="% of Forecasted MRR Growth allocated to new-hire budget.",
                key="gp_growth_budget"
            ) / 100
            # Sync M3-M7 of the MRR growth table whenever the global % changes
            _mgdf = st.session_state.s2_mrr_growth_df.copy()
            _gp_pct = round(mrr_growth_pct * 100, 4)
            for _mc in ["M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"]:
                if _mc in _mgdf.columns:
                    _mgdf.at[0, _mc] = _gp_pct
            st.session_state.s2_mrr_growth_df = _mgdf

            st.subheader("📅 Calendar & Working Days")
            calc_mode = st.radio(
                "Calculation method:",
                ("Actual network days of the month", "Fixed days per month"),
                index=1,
                key="gp_calc_mode"
            )
            fixed_days = 22
            if calc_mode == "Fixed days per month":
                fixed_days = st.number_input("Fixed days per month", value=22, key="gp_fixed_days")

            with st.expander("🏖️ Configure Holidays per Month"):
                holidays_per_month = {}
                for i, mes in enumerate(meses_proyeccion):
                    holidays_per_month[mes] = st.number_input(
                        f"Holidays in {mes}", value=0, min_value=0, key=f"hol_{i}"
                    )

        # ── Config Save / Load ────────────────────────────────────────────────
        st.divider()
        _pc_col1, _pc_col2 = st.columns([2, 1])

        # ── Load saved config ──────────────────────────────────────────────
        with _pc_col1:
            _saved_pcs = _list_params_configs()
            if _saved_pcs:
                _pc_options = {
                    f"{c['name']}  ({c['saved_at'][:10]})": c
                    for c in _saved_pcs
                }
                _sel_pc_label = st.selectbox(
                    "📂 Load saved config:",
                    options=list(_pc_options.keys()),
                    key="pc_select"
                )
                _lc1, _lc2 = st.columns(2)
                with _lc1:
                    if st.button("⬆️ Load Config", key="pc_load_btn", use_container_width=True):
                        _pc_vals = _pc_options[_sel_pc_label]['params']
                        # Stage values in a pending key — applied BEFORE widgets instantiate on next rerun
                        _pending = {
                            'gp_cost_acc1':  _pc_vals.get('cost_acc1', 1140.0),
                            'gp_cost_acc2':  _pc_vals.get('cost_acc2', 1369.0),
                            'gp_cost_gen':   _pc_vals.get('cost_gen',  1900.0),
                            'gp_cost_ga2':   _pc_vals.get('cost_ga2',  2350.0),
                            'gp_cost_sr':    _pc_vals.get('cost_sr',   2536.0),
                            'gp_abs':        _pc_vals.get('absenteeism_pct', 10.0),
                            'gp_att':        _pc_vals.get('attrition_pct',   3.0),
                            'gp_util_acc1':  _pc_vals.get('util_acc1_pct', 85.0),
                            'gp_util_gen':   _pc_vals.get('util_gen_pct',  80.0),
                            'gp_util_sr':    _pc_vals.get('util_sr_pct',   50.0),
                            'gp_calc_mode':     _pc_vals.get('calc_mode', "Actual network days of the month"),
                            'gp_fixed_days':    _pc_vals.get('fixed_days', 22),
                            'gp_mrr_growth':    _pc_vals.get('mrr_growth_pct', 5.0),
                            'gp_growth_budget': _pc_vals.get('growth_budget_pct', 40.0),
                            **{f'hol_{i}': _pc_vals.get(f'hol_{i}', 0) for i in range(len(meses_proyeccion))},
                        }
                        st.session_state['_pending_params_load'] = _pending
                        st.rerun()
                with _lc2:
                    if st.button("🗑️ Delete Config", key="pc_del_btn", use_container_width=True):
                        os.remove(_pc_options[_sel_pc_label]['path'])
                        st.success("Deleted.")
                        st.rerun()
            else:
                st.caption("No saved configs yet — save one below.")

        # ── Save current config ────────────────────────────────────────────
        with _pc_col2:
            _pc_name = st.text_input("Config name:", placeholder="e.g. Conservative", key="pc_save_name")
            if st.button("💾 Save Current Config", type="primary", key="pc_save_btn", use_container_width=True):
                if _pc_name.strip():
                    _pc_payload = {
                        'cost_acc1':        cost_acc1,
                        'cost_acc2':        cost_acc2,
                        'cost_gen':         cost_gen,
                        'cost_ga2':         cost_ga2,
                        'cost_sr':          cost_sr,
                        'absenteeism_pct':  round(absenteeism * 100, 4),
                        'attrition_pct':    round(attrition   * 100, 4),
                        'util_acc1_pct':    round(util_acc1   * 100, 4),
                        'util_gen_pct':     round(util_gen    * 100, 4),
                        'util_sr_pct':      round(util_sr     * 100, 4),
                        'calc_mode':           calc_mode,
                        'fixed_days':          fixed_days,
                        'mrr_growth_pct':      round(mrr_growth_pct    * 100, 4),
                        'growth_budget_pct':   round(growth_budget_pct * 100, 4),
                        **{f'hol_{i}': holidays_per_month.get(mes, 0)
                           for i, mes in enumerate(meses_proyeccion)},
                    }
                    _saved_path = _save_params_config(_pc_name.strip(), _pc_payload)
                    st.success(f"✅ Saved **{_pc_name.strip()}**")
                    st.session_state.pop('pc_save_name', None)
                    st.rerun()
                else:
                    st.warning("Please enter a config name before saving.")

    with st.expander("📂 Master Database & Filters", expanded=(not st.session_state.get('_s0_collapsed', False) and "calc_data" not in st.session_state)):

        # ── Base month / year selector ─────────────────────────────────────────
        _month_names = ["January","February","March","April","May","June",
                        "July","August","September","October","November","December"]
        _cy = _actual_today.year
        _base_year_opts = sorted(set(
            [_cy - 1, _cy, _cy + 1] +
            st.session_state.get('base_extra_years', [])
        ))

        _bm_col, _by_col, _badd_col = st.columns([2, 2, 1])
        with _bm_col:
            _bm_idx = _sel_base_month - 1          # 0-based index
            _new_bm = st.selectbox(
                "📅 Base month",
                options=list(range(1, 13)),
                format_func=lambda m: _month_names[m - 1],
                index=_bm_idx,
                key="base_month_sel",
            )
        with _by_col:
            _by_idx = _base_year_opts.index(_sel_base_year) if _sel_base_year in _base_year_opts else 0
            _new_by = st.selectbox(
                "📅 Base year",
                options=_base_year_opts,
                index=_by_idx,
                key="base_year_sel",
            )
        with _badd_col:
            _extra_yr = st.number_input("➕ Add year", min_value=2000, max_value=2100,
                                        value=_cy, step=1, key="base_extra_yr_input",
                                        label_visibility="visible")
            if st.button("Add", key="base_add_yr_btn", use_container_width=True):
                _extras = st.session_state.get('base_extra_years', [])
                if _extra_yr not in _extras:
                    st.session_state['base_extra_years'] = _extras + [_extra_yr]
                    st.rerun()

        # Compute and display network days for the selected base month
        _bm_start = datetime(_new_by, _new_bm, 1)
        _bm_end   = _bm_start + relativedelta(months=1) - relativedelta(days=1)
        _bm_nd    = int(np.busday_count(_bm_start.strftime('%Y-%m-%d'),
                                        (_bm_end + relativedelta(days=1)).strftime('%Y-%m-%d')))
        st.info(f"📆 **{_month_names[_new_bm-1]} {_new_by}** — **{_bm_nd} network days** (Mon–Fri, no holidays)")

        st.divider()

        # Allow using data from the pipeline (no file upload needed)
        if "pipeline_vol_merged" in st.session_state:
            _pipe_active = st.session_state.pipeline_vol_merged
            st.success(
                f"✅ Pipeline data active — {len(_pipe_active)} rows, "
                f"{_pipe_active['client_name'].nunique()} clients. "
                "You can also upload a different Excel file below to override."
            )

        # ── 📦 AIO Loader (Phase 2): single-file ingest ────────────────────────
        with st.expander("📦 All-in-One Input (load every input from a single file)", expanded=False):
            st.caption(
                "Upload a pre-filled AIO Input file to populate Volume, HC, HubSpot and Global "
                "Parameters at once — no need to upload each file separately. "
                "Pick which sheets to apply; the cascade will run automatically."
            )
            _aio_dl_col, _aio_up_col = st.columns([1, 2])
            with _aio_dl_col:
                try:
                    _aio_tpl_bytes = _build_aio_template_bytes()
                    st.download_button(
                        "📥 Download AIO Template",
                        data=_aio_tpl_bytes,
                        file_name=f"Capacity_AIO_Input_template_v{_AIO_VERSION}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                except Exception as _e_tpl:
                    st.warning(f"Template generator failed: {_e_tpl}")
            with _aio_up_col:
                _aio_file = st.file_uploader(
                    "Upload AIO Input file",
                    type=["xlsx"],
                    key="aio_input_upload",
                )
            if _aio_file is not None:
                _aio_parsed = _parse_aio_file(_aio_file)
                _detected = [(sn, info) for sn, info in _aio_parsed.items()
                             if isinstance(info, dict) and 'rows' in info]
                if not _detected:
                    st.warning("⚠️ No recognized sheets detected in the AIO file.")
                else:
                    st.markdown("**Detected sheets — pick which to apply:**")
                    _aio_selections = {}
                    for sn, info in _detected:
                        rows  = info.get('rows', 0)
                        miss  = info.get('missing_cols', [])
                        has   = info.get('has_data', False)
                        _disp = f"**{sn}** — {rows:,} non-empty rows"
                        if miss:
                            _disp += f" · ⚠️ missing: {', '.join(miss)}"
                        elif not has:
                            _disp += " · (empty — will be skipped)"
                        _aio_selections[sn] = st.checkbox(
                            _disp,
                            value=has and not miss,
                            key=f"_aio_sel_{sn}",
                            disabled=(not has),
                        )
                    if st.button("🚀 Apply Selected & Auto-Run Cascade",
                                 type="primary", use_container_width=True,
                                 key="_aio_apply_btn"):
                        _log_event('step', f"AIO Apply clicked — selections: "
                                   f"{[k for k,v in _aio_selections.items() if v]}")
                        with _LogTimer("AIO — apply selections"):
                            _aio_results = _apply_aio_selections(_aio_parsed, _aio_selections)
                        # Summary
                        _ok_n = sum(1 for r in _aio_results.values() if r.get('ok'))
                        _fail = [k for k, r in _aio_results.items() if not r.get('ok')]
                        if _fail:
                            st.warning(f"⚠️ Applied {_ok_n} sheet(s). Skipped/failed: {', '.join(_fail)}")
                        else:
                            st.success(f"✅ Applied {_ok_n} sheet(s) successfully. Triggering cascade…")
                        # Auto-run chain: Step 1 baseline → Step 3 cascade
                        # Step 1's exit also sets _auto_run_cascade so Step 3 fires.
                        st.session_state['_show_step1']         = True
                        st.session_state['_auto_run_baseline']  = True
                        st.session_state['_auto_run_cascade']   = True
                        st.rerun()
        st.divider()

        _tab1_left, _tab1_right = st.columns(2)
        with _tab1_left:
            uploaded_file = st.file_uploader(
                "📂 Capacity data (Excel — vol_merged or vol sheet)",
                type=["xlsx", "xls"],
                key="main_data_upload"
            )
        with _tab1_right:
            st.markdown("**👥 HC Weekly Report**")
            _hc_upload = st.file_uploader(
                "Upload HC Weekly Report to show Actual HC in the Capacity Overview",
                type=["xlsx", "xls"],
                key="hc_file_upload"
            )
            if _hc_upload:
                try:
                    _log_event('start', f"HC upload: {_hc_upload.name} ({_hc_upload.size:,} bytes)")
                    _hc_bytes = _hc_upload.read()
                    st.session_state['_hc_file_bytes'] = _hc_bytes   # cache raw bytes for Org Chart
                    try:
                        st.session_state['_hc_raw_df'] = pd.read_excel(BytesIO(_hc_bytes), sheet_name='Weekly Report')
                    except Exception as _e_raw:
                        st.session_state['_hc_raw_df'] = pd.DataFrame()
                        _log_event('warn', f"HC raw DataFrame parse failed: {_e_raw}")
                    st.session_state.hc_data = _process_hc_report(_hc_bytes)
                    _hc_l = st.session_state.hc_data
                    _log_event('success',
                        f"HC parsed: total={_hc_l.get('total',0)} · "
                        f"by_role={_hc_l.get('by_role', {})} · "
                        f"AMs={len(_hc_l.get('by_am_email', {}) or {})} · "
                        f"GAs={len(_hc_l.get('by_ga_email', {}) or {})}")
                    st.session_state['_hc_version'] = st.session_state.get('_hc_version', 0) + 1
                    _hc_loaded = st.session_state.hc_data
                    _n_mgrs = (_hc_loaded.get('acct_managers', 0)
                               + _hc_loaded.get('principal_accountants', 0)
                               + _hc_loaded.get('sr_acct_managers', 0))
                    _hc_mix = _hc_loaded.get('mix_pct', {})
                    def _mpct(k): return f"{_hc_mix.get(k, 0)*100:.1f}%"
                    _hc_acc1 = _hc_loaded['by_role'].get('Accountant I',0)
                    _hc_acc2 = _hc_loaded['by_role'].get('Accountant II',0)
                    _hc_gen  = _hc_loaded['by_role'].get('General Accountant',0)
                    _hc_subtotal_staff = _hc_acc1 + _hc_acc2 + _hc_gen
                    st.success(
                        f"HC Loaded: **{_n_mgrs} Managers** (Principal Accountants, Accounting Managers "
                        f"& Sr. Accounting Managers)"
                        f" + **{_hc_loaded['total']}** Active accounting staff  \n"
                        f"AccI: {_hc_acc1} · "
                        f"AccII: {_hc_acc2} · "
                        f"GenAcc: {_hc_gen} · "
                        f"Sr.: {_hc_loaded['by_role'].get('Sr. Accountant',0)} · "
                        f"PA: {_hc_loaded.get('principal_accountants',0)} · "
                        f"AM: {_hc_loaded.get('acct_managers',0)} · "
                        f"SrAM: {_hc_loaded.get('sr_acct_managers',0)}  \n"
                        f"**Subtotal (Accountant I → General Accountant):** {_hc_subtotal_staff}  \n"
                        f"**HC Mix %** — AccI: {_mpct('Accountant I')} · "
                        f"AccII: {_mpct('Accountant II')} · "
                        f"GenAcc: {_mpct('General Accountant')} · "
                        f"Sr.: {_mpct('Sr. Accountant')} · "
                        f"PA: {_mpct('Principal Accountant')} · "
                        f"AM: {_mpct('Acct. Manager')} · "
                        f"SrAM: {_mpct('Sr. Acct. Manager')}"
                    )
                    # ── Temporary Sr. / Direct-Reports checker ────────────────────
                    with st.expander("🔍 [DEBUG] Sr. Accountant HC Checker", expanded=False):
                        _by_sr_dbg  = _hc_loaded.get('by_sr', {})
                        _sr_count   = len(_by_sr_dbg)
                        _dr_grand   = sum(v.get('dr_total', v.get('total', 1) - 1) for v in _by_sr_dbg.values())
                        _tot_grand  = sum(v.get('total', 0) for v in _by_sr_dbg.values())
                        st.markdown(
                            f"**Sr. Accountants found:** {_sr_count}  \n"
                            f"**Total direct reports (excl. Sr.):** {_dr_grand}  \n"
                            f"**Grand total (DRs + Srs):** {_tot_grand}"
                        )
                        if _by_sr_dbg:
                            _dbg_rows = [
                                {
                                    'Sr. Accountant': _sn,
                                    'Email': v.get('email', '—'),
                                    'DRs only': v.get('dr_total', v.get('total', 1) - 1),
                                    'Total (incl. Sr.)': v.get('total', 0),
                                    'AccI': v['by_role'].get('Accountant I', 0),
                                    'AccII': v['by_role'].get('Accountant II', 0),
                                    'GenAcc': v['by_role'].get('General Accountant', 0),
                                    'Sr. (self)': v['by_role'].get('Sr. Accountant', 0),
                                }
                                for _sn, v in sorted(_by_sr_dbg.items())
                            ]
                            st.dataframe(pd.DataFrame(_dbg_rows), use_container_width=True, hide_index=True)
                        else:
                            st.warning("by_sr is empty — no Sr. Accountants detected. Check if 'Work Email' / 'Manager email' columns exist in the HC file.")
                except Exception as _hc_err:
                    st.error(f"HC error: {_hc_err}")

            # ── Initial Expected (below HC Weekly Report) ─────────────────────
            st.markdown("**📑 Initial Expected**")
            _ie_upload = st.file_uploader(
                "Upload Initial Expected to compare against Historical and Projection",
                type=["xlsx", "xls"],
                key="ie_file_upload"
            )
            if _ie_upload:
                try:
                    _ie_parsed = _parse_initial_expected(_ie_upload.getvalue())
                    st.session_state['_ie_df'] = _ie_parsed
                    st.session_state['_ie_name'] = _ie_upload.name
                    st.success(
                        f"Initial Expected loaded: **{_ie_parsed['client_name'].nunique()}** clients · "
                        f"{len(_ie_parsed)} task rows"
                    )
                except Exception as _ie_err:
                    st.session_state.pop('_ie_df', None)
                    st.error(f"Initial Expected error: {_ie_err}")
            elif 'ie_file_upload' in st.session_state and st.session_state.get('ie_file_upload') is None:
                st.session_state.pop('_ie_df', None)   # uploader cleared → drop data

        # ── Cache the historical base for the Initial Expected comparison (shown after Step 1) ──
        _ie_hist_raw = None
        if uploaded_file is not None and st.session_state.get('_ie_df') is not None:
            _ie_key = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get('_ie_hist_key') != _ie_key:
                try:
                    _xl_ie = pd.ExcelFile(BytesIO(uploaded_file.getvalue()))
                    _sh_ie = 'vol_merged' if 'vol_merged' in _xl_ie.sheet_names else _xl_ie.sheet_names[0]
                    _h_df = _xl_ie.parse(_sh_ie)
                    _h_df.columns = _h_df.columns.astype(str).str.strip()
                    st.session_state['_ie_hist_raw'] = _h_df
                    st.session_state['_ie_hist_key'] = _ie_key
                except Exception:
                    st.session_state['_ie_hist_raw'] = None
            _ie_hist_raw = st.session_state.get('_ie_hist_raw')
        elif 'pipeline_vol_merged' in st.session_state:
            _ie_hist_raw = st.session_state.pipeline_vol_merged

        if uploaded_file:
            try:
                df_temp = pd.read_excel(uploaded_file, sheet_name="vol_merged")
            except:
                df_temp = pd.read_excel(uploaded_file)

            df_temp.columns = df_temp.columns.str.strip()
            st.success("File loaded into memory successfully!")
            st.info(
                "👇 **Select your filters below** — narrow down by POD, Sr. Accountant, or specific clients.  \n"
                "Leave everything empty to process the **full database**.  \n"
                "⚡ When done, hit **▶ Next → Step 1** to run the calculations."
            )

            all_clients = sorted(df_temp['client_name'].dropna().astype(str).unique().tolist()) if 'client_name' in df_temp.columns else []
            all_pods    = sorted(df_temp['POD'].dropna().astype(str).unique().tolist())          if 'POD'         in df_temp.columns else []
            all_pms     = sorted(
                v for v in df_temp['PMS'].dropna().astype(str).str.strip().unique().tolist()
                if v and v.lower() not in ('nan', 'none', '')
            ) if 'PMS' in df_temp.columns else []
            lista_pods  = all_pods
            lista_pms   = all_pms
            st.session_state['_lista_pms']  = all_pms   # persist for fragment access
            st.session_state['_lista_pods'] = all_pods  # persist for fragment access
            all_srs     = sorted(df_temp['Sr. Accountant'].dropna().astype(str).unique().tolist()) if 'Sr. Accountant' in df_temp.columns else []

            lista_clientes = ["All"] + all_clients

            if 'type' in df_temp.columns and 'subtype' in df_temp.columns:
                df_temp['task_name'] = df_temp['type'].astype(str) + " - " + df_temp['subtype'].astype(str)
                lista_tareas = ["All"] + sorted(df_temp['task_name'].dropna().unique().tolist())

            # Store a slim lookup table so on_change callbacks can access it
            _df_lookup = df_temp[
                [c for c in ['client_name', 'POD', 'Sr. Accountant'] if c in df_temp.columns]
            ].drop_duplicates()
            st.session_state['_s0_df_lookup'] = _df_lookup

            # on_change: when POD changes → auto-populate Sr. and Clients
            def _on_pod_change():
                _df = st.session_state.get('_s0_df_lookup', pd.DataFrame())
                _pods = st.session_state.get('_s0_pods_ms', [])
                if _pods and not _df.empty:
                    _m = _df['POD'].isin(_pods) if 'POD' in _df.columns else pd.Series(True, index=_df.index)
                    if 'Sr. Accountant' in _df.columns:
                        st.session_state['_s0_srs_ms'] = sorted(_df[_m]['Sr. Accountant'].dropna().astype(str).unique().tolist())
                    if 'client_name' in _df.columns:
                        st.session_state['_s0_clients_ms'] = sorted(_df[_m]['client_name'].dropna().astype(str).unique().tolist())
                else:
                    st.session_state['_s0_srs_ms']     = []
                    st.session_state['_s0_clients_ms'] = []
                st.session_state['_filt_pods'] = _pods
                st.session_state['_filt_srs']  = st.session_state.get('_s0_srs_ms', [])

            # on_change: when Sr. changes → auto-populate Clients
            def _on_sr_change():
                _df = st.session_state.get('_s0_df_lookup', pd.DataFrame())
                _pods = st.session_state.get('_s0_pods_ms', [])
                _srs  = st.session_state.get('_s0_srs_ms', [])
                if (_pods or _srs) and not _df.empty:
                    _m = pd.Series(True, index=_df.index)
                    if _pods and 'POD' in _df.columns:
                        _m &= _df['POD'].isin(_pods)
                    if _srs and 'Sr. Accountant' in _df.columns:
                        _m &= _df['Sr. Accountant'].isin(_srs)
                    if 'client_name' in _df.columns:
                        st.session_state['_s0_clients_ms'] = sorted(_df[_m]['client_name'].dropna().astype(str).unique().tolist())
                else:
                    st.session_state['_s0_clients_ms'] = []
                st.session_state['_filt_srs'] = _srs

            col1, col2, col3 = st.columns(3)
            with col1:
                selected_pods = st.multiselect(
                    "Filter by POD", options=all_pods,
                    key="_s0_pods_ms", on_change=_on_pod_change,
                )
            with col2:
                selected_srs = st.multiselect(
                    "Filter by Sr. Accountant", options=all_srs,
                    key="_s0_srs_ms", on_change=_on_sr_change,
                )
            with col3:
                selected_clients_final = st.multiselect(
                    "Clients to Process", options=all_clients,
                    key="_s0_clients_ms",
                )
                if not selected_clients_final:
                    st.info("ℹ️ If left empty, the entire database will be processed.")

            # Read current values (widgets already set these via on_change or key)
            selected_pods          = st.session_state.get('_s0_pods_ms', [])
            selected_srs           = st.session_state.get('_s0_srs_ms', [])
            selected_clients_final = st.session_state.get('_s0_clients_ms', [])
            # Keep _filt_* in sync for downstream steps
            st.session_state['_filt_pods']    = selected_pods
            st.session_state['_filt_srs']     = selected_srs
            st.session_state['_filt_clients'] = selected_clients_final

            # ── Confirmation of active filter — shown BEFORE onboarding list ─────
            st.divider()
            _cf_parts = []
            if selected_pods:
                _cf_parts.append(f"POD: **{', '.join(selected_pods)}**")
            if selected_srs:
                _cf_parts.append(f"Sr.: **{', '.join(selected_srs)}**")
            if selected_clients_final and not (selected_pods or selected_srs):
                _n_cl = len(selected_clients_final)
                _cf_parts.append(
                    f"Clients: **{selected_clients_final[0]}**"
                    if _n_cl == 1
                    else f"**{_n_cl} clients** selected"
                )
            if _cf_parts:
                st.success("📊 Will process: " + " · ".join(_cf_parts))
            else:
                st.info("📊 Will process: **Overall capacity** (no filters — full database)")

            # ── 🆕 New / Onboarding Clients Alert ────────────────────────────
            # Shown AFTER the filter confirmation so the user knows which scope
            # is active before deciding to add / replace these clients.
            _today_ts   = pd.Timestamp.today().normalize()
            _ci_m       = {str(c).strip().lower(): c for c in df_temp.columns if pd.notna(c)}
            # Resolve client_name column case-insensitively (may be 'client_name', 'Client Name', etc.)
            _cn_col_r   = (_ci_m.get('client_name')
                           or next((v for k, v in _ci_m.items() if k.replace(' ', '_') == 'client_name'), None))
            # Use substring match (like the pipeline) so columns like "Client Status" are found
            _st_col_r   = _ci_m.get('status') or next((v for k, v in _ci_m.items() if 'status' in k), None)
            _gl_col_r   = _ci_m.get('go live') or next((v for k, v in _ci_m.items() if 'go live' in k), None)
            _pod_col_r  = _ci_m.get('pod')     or next((v for k, v in _ci_m.items() if k.startswith('pod')), None)
            _pms_col_r  = _ci_m.get('pms')     or next((v for k, v in _ci_m.items() if 'pms' in k), None)
            _mrr_col_r  = _ci_m.get('mrr')     or next((v for k, v in _ci_m.items() if 'mrr' in k), None)

            _ob_grp_agg = {}
            for _oc in [_st_col_r, _gl_col_r, _pod_col_r, _pms_col_r, _mrr_col_r]:
                if _oc and _oc not in _ob_grp_agg:
                    _ob_grp_agg[_oc] = 'first'
            for _hc in ['Capacity Processing Hours', 'Capacity reviewing hours']:
                if _hc in df_temp.columns:
                    _ob_grp_agg[_hc] = 'sum'

            if _cn_col_r:
                _ob_grp = (
                    df_temp.groupby(_cn_col_r, as_index=False).agg(_ob_grp_agg)
                    if _ob_grp_agg else
                    df_temp[[_cn_col_r]].drop_duplicates()
                )
                # Normalise to 'client_name' so downstream code stays unchanged
                if _cn_col_r != 'client_name':
                    _ob_grp = _ob_grp.rename(columns={_cn_col_r: 'client_name'})
            else:
                _ob_grp = pd.DataFrame(columns=['client_name'])

            _ob_mask = pd.Series(False, index=_ob_grp.index)
            # Match: lifecycle/status = Onboarding (or similar)
            if _st_col_r:
                _ob_mask |= _ob_grp[_st_col_r].astype(str).str.lower().str.strip().isin(
                    ['onboarding', 'new client', 'subscriber']
                )
            # Match: Go Live within 20 days of today (includes recently started + upcoming)
            if _gl_col_r:
                _gl_ser  = pd.to_datetime(_ob_grp[_gl_col_r], errors='coerce')
                _gl_diff = (_gl_ser - _today_ts).dt.days   # positive = future, negative = past
                # Within 20 days of today in either direction (recently started or starting soon)
                _ob_mask |= _gl_ser.notna() & (_gl_diff >= -20) & (_gl_diff <= 20)

            # View always shows ALL onboarding clients — filters only affect the queue action
            _ob_sel = _ob_grp[_ob_mask].copy()

            if not _ob_sel.empty:
                _ob_rows = []
                for _, _r in _ob_sel.iterrows():
                    _cn   = _r['client_name']
                    _proc = float(_r['Capacity Processing Hours']) if 'Capacity Processing Hours' in _r.index and pd.notna(_r['Capacity Processing Hours']) else 0.0
                    _rev  = float(_r['Capacity reviewing hours'])  if 'Capacity reviewing hours'  in _r.index and pd.notna(_r['Capacity reviewing hours'])  else 0.0
                    _tot  = _proc + _rev
                    _st_v = str(_r[_st_col_r] or '') if _st_col_r and pd.notna(_r.get(_st_col_r)) else ''
                    # If still blank, try HubSpot lifecycle; fallback to 'Onboarding'
                    if not _st_v or _st_v.lower() in ('nan', 'none', '—'):
                        _hs_p = st.session_state.get('hs_parsed')
                        if _hs_p is not None and not _hs_p.empty and '_lifecycle' in _hs_p.columns:
                            _hs_m = _hs_p[_hs_p['client_name'].astype(str).str.lower().str.strip() == _cn.lower().strip()]
                            _st_v = str(_hs_m.iloc[0]['_lifecycle']) if not _hs_m.empty else 'Onboarding'
                        else:
                            _st_v = 'Onboarding'
                    _gl_v = _r[_gl_col_r] if _gl_col_r else pd.NaT
                    _gl_s = pd.to_datetime(_gl_v, errors='coerce')
                    _gl_str = _gl_s.strftime('%Y-%m-%d') if pd.notna(_gl_s) else '—'
                    _pod_v = str(_r[_pod_col_r] or '') if _pod_col_r and pd.notna(_r.get(_pod_col_r)) else ''
                    _pms_v = str(_r[_pms_col_r] or '') if _pms_col_r and pd.notna(_r.get(_pms_col_r)) else ''
                    _mrr_v = float(_r[_mrr_col_r] or 0) if _mrr_col_r and pd.notna(_r.get(_mrr_col_r)) else 0.0
                    _ob_rows.append({
                        'Client':    _cn,
                        'Status':    _st_v,
                        'Go Live':   _gl_str,
                        'POD':       _pod_v,
                        'PMS':       _pms_v,
                        'MRR ($)':   round(_mrr_v, 0),
                        'Proc Hrs':  round(_proc, 2),
                        'Rev Hrs':   round(_rev, 2),
                        'Total Hrs': round(_tot, 2),
                        '_gl_raw':   _gl_v,
                        '_pod':      _pod_v,
                        '_pms':      _pms_v,
                        '_mrr':      _mrr_v,
                    })

                _ob_disp_df  = pd.DataFrame(_ob_rows)
                _has_data_m  = _ob_disp_df['Total Hrs'] > 0
                _n_ob_total  = len(_ob_disp_df)
                _n_ob_w_data = int(_has_data_m.sum())

                st.markdown(f"#### 🆕 New / Onboarding Clients — {_n_ob_total} found")
                with st.container():
                    _disp_cols = ['Client', 'Status', 'Go Live', 'POD', 'PMS', 'MRR ($)',
                                  'Proc Hrs', 'Rev Hrs', 'Total Hrs']
                    st.dataframe(_ob_disp_df[_disp_cols], use_container_width=True, hide_index=True)

                    if _n_ob_w_data > 0:
                        st.warning(
                            f"⚠️ **{_n_ob_w_data} of these client(s)** already have hours in the input file. "
                            "Click below to queue them for AI prediction — their existing hours will be replaced."
                        )

                    # Determine which clients fall within the active POD/Sr. filter (for queue only)
                    _queue_df = _ob_disp_df.copy()
                    if selected_clients_final:
                        _queue_df = _queue_df[_queue_df['Client'].isin(selected_clients_final)]
                    else:
                        if selected_pods:
                            _queue_df = _queue_df[_queue_df['POD'].astype(str).str.strip().isin(selected_pods)]
                        if selected_srs:
                            _sr_col_r = _ci_m.get('sr. accountant') or _ci_m.get('sr accountant') or next(
                                (v for k, v in _ci_m.items() if 'sr' in k and 'accountant' in k), None)
                            if _sr_col_r and _sr_col_r in _ob_sel.columns:
                                _sr_vals = _ob_sel.set_index('client_name')[_sr_col_r].to_dict()
                                _queue_df = _queue_df[_queue_df['Client'].map(
                                    lambda c: str(_sr_vals.get(c, '')).strip()).isin(selected_srs)]

                    _n_queue = len(_queue_df)
                    _queue_label = (
                        f"🤖 Queue {_n_queue} Client(s) for POD {', '.join(selected_pods)}"
                        if selected_pods and not selected_clients_final else
                        f"🤖 Queue All {_n_ob_total} Client(s) for AI Prediction"
                    )

                    if st.button(_queue_label, key="btn_ob_queue_all", type="primary"):
                        st.session_state['_ob_replace_set'] = set(_queue_df[_queue_df['Total Hrs'] > 0]['Client'].tolist())
                        _existing_ai2 = st.session_state.get('ai_manual_clients', pd.DataFrame())
                        _new_ai_rows2 = []
                        for _, _ob_r in _queue_df.iterrows():
                            _gl_ai_s = pd.to_datetime(_ob_r['_gl_raw'], errors='coerce')
                            _new_ai_rows2.append({
                                'Company Name':    _ob_r['Client'],
                                'POD':             _ob_r['_pod'],
                                'Go Live Date':    _gl_ai_s.strftime('%Y-%m-%d') if pd.notna(_gl_ai_s) else '',
                                'MRR ($)':         float(_ob_r['_mrr'] or 0),
                                'PMS':             _ob_r['_pms'],
                                'Res Doors':       0,
                                'Res Properties':  0,
                                'Comm Doors':      0,
                                'Comm Properties': 0,
                                'SQFT Commercial': 0,
                                'Corp Books':      '',
                            })
                        _new_ai_df2 = pd.DataFrame(_new_ai_rows2)
                        _new_ai_df2 = _enrich_ai_from_hs(_new_ai_df2, st.session_state.get('hs_parsed'))
                        if not _existing_ai2.empty and 'Company Name' in _existing_ai2.columns:
                            _ex2_keys = set(_existing_ai2['Company Name'].astype(str).str.lower().str.strip())
                            _truly_new2 = [r for _, r in _new_ai_df2.iterrows()
                                           if str(r['Company Name']).lower().strip() not in _ex2_keys]
                            if _truly_new2:
                                st.session_state.ai_manual_clients = pd.concat(
                                    [_existing_ai2, pd.DataFrame(_truly_new2)], ignore_index=True)
                            _q_count = len(_truly_new2)
                        else:
                            st.session_state.ai_manual_clients = _new_ai_df2
                            _q_count = len(_new_ai_df2)
                        st.success(
                            f"✅ {_q_count} client(s) queued for AI Prediction.  \n"
                            "👇 Run AI Prediction below, then click **Add to Baseline** to apply."
                        )
                        st.rerun()

                    # Clients WITHOUT hours — informational note
                    _no_data_list = _ob_disp_df[~_has_data_m]['Client'].tolist()
                    if _no_data_list:
                        st.info(
                            f"💡 **{len(_no_data_list)} client(s) have no hours yet** — AI prediction recommended:  \n"
                            + ", ".join(f"**{c}**" for c in _no_data_list[:8])
                            + (f", and {len(_no_data_list) - 8} more" if len(_no_data_list) > 8 else "")
                        )

            # ── Next → Step 1 ────────────────────────────────────────────────
            st.divider()
            if st.button("▶ Next → Step 1", type="primary", use_container_width=True, key="btn_next_step1"):
                st.session_state['_auto_run_baseline'] = True
                st.session_state['_show_step1'] = True
                st.session_state['_s0_collapsed'] = True
                st.session_state['_s1_collapsed'] = True
                st.rerun()


with tab1:
    # ==========================================
    # STEP 1: BASE MATH ENGINE
    # ==========================================
    if st.session_state.get('_show_step1') or 'calc_data' in st.session_state:
      with st.expander("🚀 Step 1: Calculate Baseline", expanded=(not st.session_state.get('_s1_collapsed', False) and "calc_data" not in st.session_state)):
        st.markdown(
            "Calculates base operational hours and shrinkage without any adjustments.  \n"
            "**Learning curve** (+17% / −14% / −1% AHT) applies **only to new clients** "
            "— specifically clients whose Go Live falls within the 3-month window of each projected month. "
            "Existing clients (Go Live ≥ 3 months ago) are unaffected (multiplier = 1.0×)."
        )

        _auto_baseline = st.session_state.pop('_auto_run_baseline', False)
        _s1_ov = st.empty()
        if st.button("⚙️ Generate Baseline", type="primary", use_container_width=True) or _auto_baseline:
            _has_pipeline = "pipeline_vol_merged" in st.session_state
            if not uploaded_file and not _has_pipeline:
                st.error("⚠️ Please upload an Excel file or run the Data Pipeline first.")
            else:
                _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 0, 5, "Initializing…")
                try:
                    if uploaded_file:
                        _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 1, 5, "Reading volume file…")
                        try:
                            df = pd.read_excel(uploaded_file, sheet_name="vol_merged")
                        except:
                            df = pd.read_excel(uploaded_file)
                        df.columns = df.columns.str.strip()
                    else:
                        _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 1, 5, "Loading pipeline data…")
                        # Use pipeline / scenario data
                        df = st.session_state.pipeline_vol_merged.copy()
                        df.columns = df.columns.str.strip()

                    # ── Capture Record ID (PK) — same extraction as _load_volume_aht() ──
                    # This direct-read path bypasses _load_volume_aht(), so record_id
                    # must be normalized here too or HubSpot/Client Reconciliation
                    # matching (which keys on record_id) silently breaks.
                    if 'record_id' not in df.columns:
                        _s1_rid_candidates = [c for c in df.columns
                                              if 'record' in str(c).lower() and 'id' in str(c).lower()]
                        df['record_id'] = _clean_record_id(df[_s1_rid_candidates[0]]) if _s1_rid_candidates else ''

                    # ── Apply active filters to df ────────────────────────────────
                    # Priority: client list > Sr. Accountant > POD.
                    # All three are applied so that selecting only a POD (without
                    # explicit clients) still restricts the baseline to that POD.
                    _s1_filt_clients = st.session_state.get('_filt_clients', selected_clients_final)
                    _s1_filt_srs     = st.session_state.get('_filt_srs',     selected_srs)
                    _s1_filt_pods    = st.session_state.get('_filt_pods',     selected_pods)

                    _s1_mask = pd.Series(True, index=df.index)
                    if _s1_filt_clients and 'client_name' in df.columns:
                        _s1_mask &= df['client_name'].isin(_s1_filt_clients)
                    else:
                        # No explicit client list — apply POD / Sr. directly
                        if _s1_filt_pods and 'POD' in df.columns:
                            _s1_mask &= df['POD'].isin(_s1_filt_pods)
                        if _s1_filt_srs and 'Sr. Accountant' in df.columns:
                            _s1_mask &= df['Sr. Accountant'].isin(_s1_filt_srs)

                    if not _s1_mask.all():
                        df = df[_s1_mask].copy()

                    # DATE CLEANING
                    _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 2, 5, "Cleaning dates & numeric columns…")
                    def clean_date_column(col_name):
                        if col_name not in df.columns:
                            return pd.Series(pd.NaT, index=df.index)
                        s = df[col_name].astype(str).str.strip().str.lower()
                        garbage = ['0', '0.0', 'nan', 'nat', 'none', 'null', '', ' ', '00:00:00', '00:00:00.000000']
                        s = s.replace(garbage, np.nan)
                        s = pd.to_datetime(s, errors='coerce').dt.normalize()
                        s = s.where(s.dt.year >= 2000, pd.NaT)
                        return s

                    df['Go Live']            = clean_date_column('Go Live')
                    df['Final Service Date'] = clean_date_column('Final Service Date')

                    if 'MRR' in df.columns:
                        df['MRR'] = df['MRR'].astype(str).str.replace(r'[$, ]', '', regex=True)
                        df['MRR'] = pd.to_numeric(df['MRR'], errors='coerce').fillna(0.0)
                    else:
                        df['MRR'] = 0.0

                    cols_to_clean = [
                        'Capacity Processing Hours', 'Capacity reviewing hours',
                        'Closed tickets with Proc time', 'Closed tickets with rev time',
                        '>>> FINAL Capacity Proc AHT', '>>> FINAL Capacity Rev AHT'
                    ]
                    for col in cols_to_clean:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                        else:
                            df[col] = 0

                    # MRR BASE VALIDATION
                    _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 3, 5, "Computing client metrics…")
                    _duc_agg = {
                        'MRR':                'max',
                        'Go Live':            lambda x: x.dropna().iloc[0] if not x.dropna().empty else pd.NaT,
                        'Final Service Date': lambda x: x.dropna().iloc[0] if not x.dropna().empty else pd.NaT,
                    }
                    if 'record_id' in df.columns:
                        _duc_agg['record_id'] = lambda x: next((v for v in x if str(v).strip()), '')
                    df_clients_unique = df.groupby('client_name', as_index=False).agg(_duc_agg)

                    st.session_state.df_clean         = df.copy()
                    st.session_state.df_clients_unique = df_clients_unique.copy()
                    _build_client_master_map()   # build POD / Sr. / Vol maps from Step 1 data

                    dict_hrs_per_fte   = {}
                    dict_workable_days = {}

                    # ── Pre-compute month params + vectorised apct/lc (Step 1) ───
                    _b_gl  = df['Go Live'].values
                    _b_fsd = df['Final Service Date'].values
                    _b_ptix = pd.to_numeric(df['Closed tickets with Proc time'], errors='coerce').fillna(0).values
                    _b_rtix = pd.to_numeric(df['Closed tickets with rev time'],  errors='coerce').fillna(0).values
                    _b_paht = pd.to_numeric(df['>>> FINAL Capacity Proc AHT'],   errors='coerce').fillna(0).values
                    _b_raht = pd.to_numeric(df['>>> FINAL Capacity Rev AHT'],    errors='coerce').fillna(0).values

                    # ── IDEAL + REAL role arrays — vectorised (no iterrows) ──────────
                    _INVALID_ROLES = {'nan', 'None', ''}
                    _ip_pref = (df['Ideal Proc'].astype(str).str.strip()
                                if 'Ideal Proc' in df.columns
                                else pd.Series([''] * len(df), index=df.index))
                    _ip_fb   = (df['Proc Role'].astype(str).str.strip()
                                if 'Proc Role'  in df.columns
                                else pd.Series([''] * len(df), index=df.index))
                    _ir_pref = (df['Ideal Rev'].astype(str).str.strip()
                                if 'Ideal Rev'  in df.columns
                                else pd.Series([''] * len(df), index=df.index))
                    _ir_fb   = (df['Rev Role'].astype(str).str.strip()
                                if 'Rev Role'   in df.columns
                                else pd.Series([''] * len(df), index=df.index))

                    # Ideal: prefer Ideal Proc/Rev, fall back to Proc/Rev Role
                    _b_ip = np.where(
                        _ip_pref.isin(_INVALID_ROLES),
                        np.where(_ip_fb.isin(_INVALID_ROLES), 'Accountant I',   _ip_fb),
                        _ip_pref
                    )
                    _b_ir = np.where(
                        _ir_pref.isin(_INVALID_ROLES),
                        np.where(_ir_fb.isin(_INVALID_ROLES), 'Sr. Accountant', _ir_fb),
                        _ir_pref
                    )

                    # Ideal baseline only: Manager+ has no place in the
                    # required-role model — reassign its hours to the role
                    # that historically did that Process/Sub-process the most.
                    _hist_proc_map_b, _hist_rev_map_b = _build_historical_role_mode_maps(df)
                    _b_task_keys = list(zip(
                        df['type'].astype(str).str.strip().values if 'type' in df.columns else [''] * len(df),
                        df['subtype'].astype(str).str.strip().values if 'subtype' in df.columns else [''] * len(df),
                    ))
                    _b_ip = np.array([_reassign_manager_role(v, _hist_proc_map_b, k) for v, k in zip(_b_ip, _b_task_keys)])
                    _b_ir = np.array([_reassign_manager_role(v, _hist_rev_map_b, k) for v, k in zip(_b_ir, _b_task_keys)])

                    _b_up = np.array([utilization_map.get(ip, util_acc1) for ip in _b_ip])
                    _b_ur = np.array([utilization_map.get(ir, util_sr)   for ir in _b_ir])

                    # Real: use Proc/Rev Role directly (no ideal fallback)
                    _b_ip_real = np.where(_ip_fb.isin(_INVALID_ROLES), 'Accountant I',   _ip_fb)
                    _b_ir_real = np.where(_ir_fb.isin(_INVALID_ROLES), 'Sr. Accountant', _ir_fb)
                    # Above-Sr. roles load as Sr. Accountant; any other unlisted role loads as its ideal role (Sr. if none)
                    _b_ip_real = np.array([_reassign_manager_role(v, None, k, ideal=i) for v, k, i in zip(_b_ip_real, _b_task_keys, _ip_pref.values)])
                    _b_ir_real = np.array([_reassign_manager_role(v, None, k, ideal=i) for v, k, i in zip(_b_ir_real, _b_task_keys, _ir_pref.values)])
                    _b_up_real = np.array([utilization_map.get(ip, util_acc1) for ip in _b_ip_real])
                    _b_ur_real = np.array([utilization_map.get(ir, util_sr)   for ir in _b_ir_real])
                    _b_month_frames_real = []
                    _b_pod_s = df.get('POD', pd.Series(['No POD']*len(df))).fillna('No POD').astype(str).str.strip()
                    _b_pod   = _b_pod_s.where(~_b_pod_s.str.lower().isin({'nan','none',''}), 'No POD').values
                    _b_cli = df.get('client_name', pd.Series(['Unknown']*len(df))).fillna('Unknown').astype(str).values

                    _b_month_frames = []

                    # Base month = previous calendar month (e.g. Feb when today is Mar).
                    # Its network-day count is the reference for demand fluctuation.
                    _bm_start     = pd.Timestamp((today.replace(day=1) - relativedelta(months=1)).date())
                    _bm_end       = pd.Timestamp((_bm_start + relativedelta(months=1) - relativedelta(days=1)).date())
                    base_net_days = max(1, int(np.busday_count(
                        _bm_start.strftime('%Y-%m-%d'),
                        (_bm_end + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                    )))

                    _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 4, 5, "Building monthly projections…")
                    for i, mes_str in enumerate(meses_proyeccion):
                        mes_date = today + relativedelta(months=_month_offsets[i])
                        start_m  = pd.Timestamp(mes_date.replace(day=1).date())
                        end_m    = pd.Timestamp((start_m + relativedelta(months=1) - relativedelta(days=1)).date())
                        # Actual network days (Mon-Fri) for this month — always from
                        # busday_count regardless of the fixed-days setting.
                        # Used on the demand side: customer hours reflect real workload.
                        actual_net_days = int(np.busday_count(start_m.strftime('%Y-%m-%d'),
                                                              (end_m + pd.Timedelta(days=1)).strftime('%Y-%m-%d')))
                        # Capacity days: user-supplied fixed value OR actual network days.
                        # This drives FTE availability — fewer days = more FTEs needed.
                        net_days = fixed_days if calc_mode == "Fixed days per month" else actual_net_days
                        holidays      = holidays_per_month[mes_str]
                        workable_days = max(1, net_days - holidays)
                        dict_hrs_per_fte[i]   = workable_days * 7.5
                        dict_workable_days[i] = workable_days

                        # Vectorised active_pct (pd fillna/clip avoids NPY_ITER_REFS_OK with object arrays)
                        _gl_s  = pd.to_datetime(pd.Series(_b_gl),  errors='coerce').fillna(start_m).clip(lower=start_m, upper=end_m)
                        _fsd_s = pd.to_datetime(pd.Series(_b_fsd), errors='coerce').fillna(end_m).clip(lower=start_m, upper=end_m)
                        _dias  = np.busday_count(
                            _gl_s.values.astype('datetime64[D]'),
                            (_fsd_s + pd.Timedelta(days=1)).values.astype('datetime64[D]')
                        )
                        # active_pct: always relative to real network days of this month
                        _ap = np.clip(np.maximum(_dias.astype(float), 0) / actual_net_days, 0.0, 1.0) if actual_net_days > 0 else np.zeros(len(df))

                        # Day-scale: how this month's working days compare to the base month.
                        #   Fixed days  → scale = fixed_days / base_net_days
                        #     (base month untouched; every projection month normalized to fixed_days)
                        #   Network days → scale = actual / base
                        #     (hours flex with each month's real Mon-Fri count)
                        day_scale = (fixed_days / base_net_days) if calc_mode == "Fixed days per month" \
                                    else (actual_net_days / base_net_days)

                        # Vectorised learning_mult
                        _hgl   = pd.notna(pd.Series(_b_gl)).values
                        _gl_ts = pd.DatetimeIndex(pd.to_datetime(pd.Series(_b_gl), errors='coerce').fillna(start_m))
                        _md    = np.where(_hgl, (start_m.year-_gl_ts.year.values)*12+(start_m.month-_gl_ts.month.values), 999).astype(int)
                        _sm0   = _lc_short_m0(_b_gl)
                        _lc   = np.select(
                            [~_hgl|(_ap==0),
                             (_md==0)&_hgl&(_ap>0),
                             (_md==1)&_hgl&(_ap>0)&~_sm0,
                             (_md==1)&_hgl&(_ap>0)&_sm0,
                             (_md==2)&_hgl&(_ap>0)&~_sm0,
                             (_md==2)&_hgl&(_ap>0)&_sm0,
                             (_md==3)&_hgl&(_ap>0)&_sm0],
                            [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0
                        )

                        _bp = (_b_ptix * _ap * _b_paht * _lc * day_scale) / 60
                        _br = (_b_rtix * _ap * _b_raht * _lc * day_scale) / 60
                        _tp = _bp * (2 - _b_up + absenteeism + attrition)
                        _tr = _br * (2 - _b_ur + absenteeism + attrition)

                        col_name = f"M{i+1} ({mes_str}) - Base Hours"
                        col_prod = f"M{i+1} ({mes_str}) - Productive Hours"
                        _b_month_frames.append(pd.DataFrame({
                            'POD':           np.concatenate([_b_pod, _b_pod]),
                            'Client':        np.concatenate([_b_cli, _b_cli]),
                            'Required Role': np.concatenate([_b_ip,  _b_ir]),
                            col_name:        np.concatenate([_tp,    _tr]),
                            col_prod:        np.concatenate([_bp,    _br])
                        }))
                        # Real-role base: same productive hours, but shrinkage uses real role utilisation
                        _tp_real = _bp * (2 - _b_up_real + absenteeism + attrition)
                        _tr_real = _br * (2 - _b_ur_real + absenteeism + attrition)
                        _b_month_frames_real.append(pd.DataFrame({
                            'POD':           np.concatenate([_b_pod,    _b_pod]),
                            'Client':        np.concatenate([_b_cli,    _b_cli]),
                            'Required Role': np.concatenate([_b_ip_real, _b_ir_real]),
                            col_name:        np.concatenate([_tp_real,  _tr_real]),
                            col_prod:        np.concatenate([_bp,       _br])
                        }))

                    df_sum_raw      = pd.concat(_b_month_frames, ignore_index=True)
                    cols_meses      = [c for c in df_sum_raw.columns if " - Base Hours" in c or " - Productive Hours" in c]
                    df_resumen_base = df_sum_raw.groupby(['POD', 'Client', 'Required Role'])[cols_meses].sum().reset_index()

                    # Real-role base
                    df_sum_raw_real      = pd.concat(_b_month_frames_real, ignore_index=True)
                    cols_meses_real      = [c for c in df_sum_raw_real.columns if " - Base Hours" in c or " - Productive Hours" in c]
                    df_resumen_base_real = df_sum_raw_real.groupby(['POD', 'Client', 'Required Role'])[cols_meses_real].sum().reset_index()

                    st.session_state.calc_data = {
                        'df_resumen_base':       df_resumen_base,        # backward-compat alias (ideal)
                        'df_resumen_base_ideal': df_resumen_base,
                        'df_resumen_base_real':  df_resumen_base_real,
                        'dict_hrs_per_fte':      dict_hrs_per_fte,
                        'dict_workable_days':    dict_workable_days,
                        'clientes_validos':      sorted(df_resumen_base['Client'].unique().tolist())
                    }

                    if "final_dashboards" in st.session_state:
                        del st.session_state.final_dashboards

                    # Reset sync state that depends on the client list (recon + choices).
                    # NOTE: hs_parsed is intentionally kept — the raw HubSpot file is an
                    # independent data source and does NOT change when filters or the
                    # baseline are regenerated. Clearing it forced users to re-upload the
                    # HubSpot file on every baseline run, which broke "Sync from HubSpot".
                    st.session_state.hs_sync_choice = None
                    st.session_state.hs_recon_df = None
                    st.session_state.hs_client_overrides = {}
                    st.session_state.hs_onboarding_clients = None
                    st.session_state.s2_efficiency_choice = None

                    _loading_overlay(_s1_ov, "Step 1 · Building Baseline", "⚙️", 5, 5, "Done!")
                    st.session_state['_s1_calc_done'] = True

                except Exception as e:
                    _s1_ov.empty()
                    st.error(f"❌ Error in baseline calculation: {e}")
                    import traceback
                    st.write(traceback.format_exc())

        # ── Post-calculation: show Continue button when Step 1 just finished ──────
        if st.session_state.pop('_s1_calc_done', False):
            _s1_ov.empty()
            _inject_scroll_reset()
            st.success("✅ Baseline calculated successfully!")
            st.button("▶ Continue →", type="primary", key="s1_continue_btn",
                      use_container_width=True,
                      help="Click to proceed after baseline is ready")

# ==========================================
# HUBSPOT SYNC (optional, after Step 1)
# ==========================================
# ── Re-enter the Data Load & Filters tab for all remaining sections
# (HubSpot sync, Step 2 Efficiency, Step 3 Dashboards, Step 4 Scenario).
# Without this, these blocks render at the page level and leak into the
# other sibling tabs (Vol & AHT, Prediction, Recon, Actual Hours).
# We use manual __enter__ to keep zero-indent code unchanged, and close
# the context right before the next sibling `with tab_predict:` block.
tab1.__enter__()

if "calc_data" in st.session_state:

    @st.fragment
    def _hs_sync_fragment():
        if st.session_state.hs_sync_choice == "skip":
            return   # collapsed — nothing rendered

        st.divider()
        st.subheader("🔄 HubSpot Sync")

        # ── Choice gate ──────────────────────────────────────────────────
        if st.session_state.hs_sync_choice is None:
            st.info(
                "**Would you like to sync with a HubSpot export?**\n\n"
                "Upload a HubSpot CRM export to review client statuses, flag terminations, "
                "reconcile data, and queue new onboarding clients for AI prediction."
            )
            _hsc1, _hsc2, _ = st.columns([1.5, 2, 4])
            with _hsc1:
                if st.button("🔄 Sync HubSpot", type="primary", use_container_width=True, key="hs_yes_btn"):
                    st.session_state.hs_sync_choice = "yes"
                    st.rerun(scope="fragment")
            with _hsc2:
                if st.button("⏭️ Skip HubSpot Sync", use_container_width=True, key="hs_skip_btn"):
                    st.session_state.hs_sync_choice = "skip"
                    st.rerun(scope="fragment")
            return

        # ── "yes" branch ─────────────────────────────────────────────────
        _hs_file = st.file_uploader(
            "📂 Upload HubSpot CRM export (.xlsx / .xls)",
            type=["xlsx", "xls"], key="hs_upload"
        )

        if _hs_file is not None and st.session_state.hs_parsed is None:
            try:
                _df_hs = _parse_hubspot_file(_hs_file)
                st.session_state.hs_parsed = _df_hs
                st.session_state.hs_recon_df = None   # force rebuild
                # Invalidate cascade results — HubSpot data changed, Step 3 must re-run
                st.session_state.pop('final_dashboards', None)
                st.session_state.pop('_s2_proceed', None)
                _build_client_master_map()   # re-sync POD/Sr./Vol maps with HubSpot data
                st.rerun(scope="fragment")
            except Exception as _e:
                st.error(f"Could not parse HubSpot file: {_e}")
                return

        if st.session_state.hs_parsed is None:
            st.info("Upload a HubSpot export above to continue.")
            if st.button("⏭️ Skip for now", key="hs_skip2_btn"):
                st.session_state.hs_sync_choice = "skip"
                st.rerun(scope="fragment")
            return

        _df_hs = st.session_state.hs_parsed

        # ── POD Column Mapping ───────────────────────────────────────────────
        # Auto-detect; let user confirm / override in case the column has an unusual name
        _hs_raw_cols = [c for c in _df_hs.columns if not c.startswith('_')]
        _pod_auto = next(
            (c for c in _hs_raw_cols
             if ('pod' in c.lower() or 'team' in c.lower() or 'squad' in c.lower())
             and not any(x in c.lower() for x in (
                 'upload', 'episode', 'period', 'template',
                 'update', 'report', 'export', 'import'))),
            None
        )
        _pod_override = st.session_state.get('hs_pod_col_override')
        _pod_col_options = ['— None (no POD column) —'] + _hs_raw_cols
        _pod_col_default = (
            _pod_override if _pod_override in _hs_raw_cols
            else (_pod_auto if _pod_auto in _hs_raw_cols else '— None (no POD column) —')
        )
        _pod_sel = st.selectbox(
            "🏷️ Which column in the HubSpot file contains the **POD / Team** assignment?",
            options=_pod_col_options,
            index=_pod_col_options.index(_pod_col_default),
            key="hs_pod_col_sel",
            help="Select the column that holds the POD or team name for each client. "
                 "This fills the POD field in AI Prediction and all sync sections."
        )
        if _pod_sel and _pod_sel != '— None (no POD column) —':
            if st.session_state.get('hs_pod_col_override') != _pod_sel:
                st.session_state['hs_pod_col_override'] = _pod_sel
                # Re-map _pod in the stored parsed frame
                _df_hs = _df_hs.copy()
                _df_hs['_pod'] = _df_hs[_pod_sel].astype(str).str.strip().replace({'nan': '', 'None': ''})
                st.session_state.hs_parsed = _df_hs
                # Re-enrich the AI prediction tables so POD values appear immediately
                for _ai_tbl_key in ['ai_manual_clients', 'hs_pre_ai_manual_clients']:
                    _tbl = st.session_state.get(_ai_tbl_key, pd.DataFrame())
                    if not _tbl.empty:
                        st.session_state[_ai_tbl_key] = _enrich_ai_from_hs(_tbl, _df_hs)
                # Clear all data_editor caches so tables re-initialise with new data
                for _pfx_k in list(st.session_state.keys()):
                    if _pfx_k.endswith('_ai_manual_editor'):
                        st.session_state.pop(_pfx_k, None)
                st.session_state.pop('hs_recon_df', None)  # force recon rebuild with new POD
                st.rerun(scope="fragment")
            else:
                # Ensure _pod is always mapped even without re-run
                if _df_hs['_pod'].eq('').all() or _df_hs['_pod'].isna().all():
                    _df_hs = _df_hs.copy()
                    _df_hs['_pod'] = _df_hs[_pod_sel].astype(str).str.strip().replace({'nan': '', 'None': ''})
                    st.session_state.hs_parsed = _df_hs
                    # Re-enrich AI tables too
                    for _ai_tbl_key in ['ai_manual_clients', 'hs_pre_ai_manual_clients']:
                        _tbl = st.session_state.get(_ai_tbl_key, pd.DataFrame())
                        if not _tbl.empty:
                            st.session_state[_ai_tbl_key] = _enrich_ai_from_hs(_tbl, _df_hs)
                    for _pfx_k in list(st.session_state.keys()):
                        if _pfx_k.endswith('_ai_manual_editor'):
                            st.session_state.pop(_pfx_k, None)
        else:
            st.session_state['hs_pod_col_override'] = None

        _pod_filled = _df_hs['_pod'].ne('').sum()
        if _pod_filled > 0:
            st.caption(f"✅ POD mapped from **'{_pod_sel}'** — {_pod_filled} clients have a POD assigned.")
        elif _pod_sel != '— None (no POD column) —':
            st.warning(f"⚠️ Column **'{_pod_sel}'** found but all POD values are empty. "
                       "Check that this is the right column.")

        # ── POD filter for summary / onboarding sections ─────────────────
        # The reconciliation table always shows all clients; the three summary
        # sections (Lifecycle Stage, At-Risk, New Onboarding) respect the POD
        # filter chosen in the sidebar (Data Load & Filters).
        _hs_filt_pods = st.session_state.get('_filt_pods', [])
        if _hs_filt_pods and _pod_filled > 0:
            _df_hs_view = _df_hs[
                _df_hs['_pod'].astype(str).str.strip().isin(_hs_filt_pods)
            ].copy()
            st.caption(f"🔍 Filtered to POD: **{', '.join(_hs_filt_pods)}** — {len(_df_hs_view)} client(s) shown.")
        else:
            _df_hs_view = _df_hs

        # ── A. Lifecycle Stage Summary ────────────────────────────────────
        with st.expander("📊 Lifecycle Stage Summary", expanded=True):
            _lc_summary = (
                _df_hs_view.groupby('_lifecycle')
                .agg(Clients=('client_name', 'count'))
                .reset_index()
                .rename(columns={'_lifecycle': 'Lifecycle Stage'})
                .sort_values('Clients', ascending=False)
            )
            _lc_cols = st.columns(min(len(_lc_summary), 5))
            for _ci, (_lc_col_w, (_lc_ri, _lc_row)) in enumerate(zip(_lc_cols, _lc_summary.iterrows())):
                with _lc_col_w:
                    st.metric(_lc_row['Lifecycle Stage'], int(_lc_row['Clients']))
            if len(_lc_summary) > 5:
                st.dataframe(_lc_summary, use_container_width=True, hide_index=True)

        # ── B. Termination / At-Risk Clients ─────────────────────────────
        _df_term = _df_hs_view[_df_hs_view['_is_terminating']].copy()
        if not _df_term.empty:
            with st.expander(f"⚠️ Terminating / At-Risk Clients ({len(_df_term)})", expanded=True):
                st.warning(
                    f"**{len(_df_term)} client(s)** flagged as terminating "
                    "(Lifecycle: Pending Termination / On Notice **AND** "
                    "Retention: Declined Retention / Pending Termination)."
                )
                _term_cols_sel = ['client_name', '_pod', '_lifecycle', '_retention', '_fsd']
                _term_disp = _df_term[[c for c in _term_cols_sel if c in _df_term.columns]].copy()
                _rename_map = {
                    'client_name': 'Client', '_pod': 'POD',
                    '_lifecycle': 'Lifecycle Stage',
                    '_retention': 'Retention Status', '_fsd': 'Final Service Date'
                }
                _term_disp = _term_disp.rename(columns={k: v for k, v in _rename_map.items() if k in _term_disp.columns})
                if 'Final Service Date' in _term_disp.columns:
                    _term_disp['Final Service Date'] = pd.to_datetime(
                        _term_disp['Final Service Date'], errors='coerce'
                    ).dt.strftime('%Y-%m-%d').fillna('—')
                if 'POD' in _term_disp.columns:
                    _term_disp['POD'] = _term_disp['POD'].replace({'nan': '—', '': '—', 'None': '—'})
                st.dataframe(_term_disp, use_container_width=True, hide_index=True)

        # ── C. Reconciliation Table ───────────────────────────────────────
        # Normalize helper: lower + collapse all internal whitespace
        def _norm_name(n):
            return ' '.join(str(n).lower().split())

        # Record ID normalizer — everything compares as clean integer-strings
        # (kills int64 vs "123.0" vs " 123 " mismatches between sources)
        def _rid_int(v):
            try:
                _s = str(v).strip().replace(',', '')
                if not _s or _s.lower() in ('nan', 'none'):
                    return ''
                return str(int(float(_s)))
            except Exception:
                return ''

        _baseline_clients_raw = st.session_state.calc_data.get('clientes_validos', [])
        # Build normalized → original name map for volume clients (used as fallback only)
        _vol_norm_map = {_norm_name(c): c for c in _baseline_clients_raw}
        _baseline_clients = set(_vol_norm_map.keys())   # normalized name keys (fallback)

        # ── Record ID indexes — record_id is the PRIMARY key for reconciliation ──
        # Name is only used as a fallback when a side is missing a rid.
        # Source of truth for the volume side: df_clean (always carries record_id
        # from _load_volume_aht); df_clients_unique used for current values.
        _df_curr  = st.session_state.get('df_clients_unique', pd.DataFrame())
        _df_clean_r = st.session_state.get('df_clean', pd.DataFrame())
        _vol_rid_set     = set()      # normalized rids present in the volume side
        _vol_rid_to_name = {}         # rid → volume client name (for display)
        _vol_name_to_rid = {}         # normalized volume name → rid
        if not _df_clean_r.empty and 'record_id' in _df_clean_r.columns and 'client_name' in _df_clean_r.columns:
            _rid_pairs = _df_clean_r[['record_id', 'client_name']].drop_duplicates()
            for _, _rp in _rid_pairs.iterrows():
                _rid = _rid_int(_rp['record_id'])
                if _rid:
                    _vol_rid_set.add(_rid)
                    _vol_rid_to_name[_rid] = str(_rp['client_name']).strip()
                    _vol_name_to_rid[_norm_name(_rp['client_name'])] = _rid

        # Current client data by name (df_clients_unique row: MRR / Go Live / FSD / POD)
        _curr_map = {}
        if not _df_curr.empty and 'client_name' in _df_curr.columns:
            for _, _cr in _df_curr.iterrows():
                _curr_map[_norm_name(_cr['client_name'])] = _cr
        # rid → current row (resolved through the volume name so it works even if
        # df_clients_unique lacks a record_id column)
        _curr_by_rid = {}
        for _rid, _vnm in _vol_rid_to_name.items():
            _cr = _curr_map.get(_norm_name(_vnm))
            if _cr is not None:
                _curr_by_rid[_rid] = _cr

        # ── FULL HubSpot lookup by rid (including churned rows) ──────────────
        # Used to resolve the true lifecycle of volume clients that no longer
        # pass the "active" filter (churn / no POD).
        _hs_all_by_rid = {}
        if 'record_id' in _df_hs.columns:
            for _, _hall in _df_hs.iterrows():
                _hr_rid = _rid_int(_hall.get('record_id'))
                if _hr_rid and _hr_rid not in _hs_all_by_rid:
                    _hs_all_by_rid[_hr_rid] = {
                        'name':      str(_hall.get('client_name', '')).strip(),
                        'lifecycle': str(_hall.get('_lifecycle', '') or '').strip(),
                    }

        # Filter HubSpot to active clients only:
        # - lifecycle must not start with 'churn'
        # - lifecycle must not be blank / none / nan / —
        # - must have a POD assigned
        _hs_lc_norm = _df_hs['_lifecycle'].astype(str).str.lower().str.strip()
        _hs_active_mask = (
            ~_hs_lc_norm.str.startswith('churn') &
            ~_hs_lc_norm.isin({'', 'none', 'nan', '—'}) &
            _df_hs['_pod'].astype(str).str.strip().ne('') &
            ~_df_hs['_pod'].astype(str).str.strip().isin({'nan', 'None', '—'})
        )
        _df_hs_active = _df_hs[_hs_active_mask].copy()
        _df_hs_active['_name_norm'] = _df_hs_active['client_name'].apply(_norm_name)

        # Build normalized name set for active HubSpot clients (fallback only)
        _hs_norm_set = set(_df_hs_active['_name_norm'].values)

        # Build reconciliation rows
        # Statuses (record_id is the match key):
        #   In Both        — rid in Volume + active in HubSpot. Apply pre-checked only when
        #                    name / POD / MRR / lifecycle(terminating) actually changed.
        #   Name Changed   — same rid on both sides, different name. Apply pre-checked.
        #   Churn          — rid in Volume but HubSpot lifecycle is churn*. Info only, unchecked.
        #   Not in HubSpot — rid in Volume, absent from the HubSpot file entirely. Pre-checked.
        #   New Client     — rid active in HubSpot but not in Volume → goes to AI projection.
        if st.session_state.get('hs_recon_df') is None:
            _recon_rows = []
            _recon_seen_rids  = set()   # rids already emitted (primary de-dup key)
            _recon_seen_names = set()   # names already emitted (fallback de-dup when no rid)

            # ── Pass 1: all active HubSpot clients — keyed by record_id ─
            for _, _hr in _df_hs_active.iterrows():
                _rid_now    = _rid_int(_hr.get('record_id'))
                _hname_norm = _hr['_name_norm']

                # Match Volume ↔ HubSpot on record_id first (stable), fall back to
                # name only when the HubSpot side has no record_id.
                if _rid_now:
                    _in_vol = _rid_now in _vol_rid_set
                    _recon_seen_rids.add(_rid_now)
                    if _hname_norm:
                        _recon_seen_names.add(_hname_norm)
                    # Current values looked up by rid → survives name changes
                    _vol_name_for_rid = _vol_rid_to_name.get(_rid_now)
                    _cur = _curr_by_rid.get(_rid_now, _curr_map.get(_hname_norm, {}))
                    _name_changed = bool(_in_vol and _vol_name_for_rid and
                                         _norm_name(_vol_name_for_rid) != _hname_norm)
                    # Guard the volume-side name so Pass 2 doesn't re-add it
                    if _vol_name_for_rid:
                        _recon_seen_names.add(_norm_name(_vol_name_for_rid))
                else:
                    _in_vol = _hname_norm in _baseline_clients
                    _cur = _curr_map.get(_hname_norm, {})
                    if _hname_norm:
                        _recon_seen_names.add(_hname_norm)
                    _name_changed = False

                _status = 'In Both' if _in_vol else 'New Client'
                if _name_changed:
                    _status = 'Name Changed'

                _cur_mrr = float(_cur.get('MRR', 0)) if hasattr(_cur, 'get') else 0.0
                _cur_gl  = _cur.get('Go Live', pd.NaT) if hasattr(_cur, 'get') else pd.NaT
                _cur_fsd = _cur.get('Final Service Date', pd.NaT) if hasattr(_cur, 'get') else pd.NaT

                # Resolve current POD — prefer master map keyed by rid, then by name
                _cmap_now = st.session_state.get('client_master_map', pd.DataFrame())
                _cur_pod  = ''
                if not _cmap_now.empty:
                    if _rid_now and 'record_id' in _cmap_now.columns:
                        _cm_rids = _cmap_now['record_id'].astype(str).map(_rid_int)
                        _pm_rid  = _cmap_now[_cm_rids == _rid_now]
                        if not _pm_rid.empty:
                            _cur_pod = str(_pm_rid['pod'].iloc[0]).strip()
                    if not _cur_pod:
                        _pm_name = _cmap_now[_cmap_now['client_key'] == _hname_norm]
                        _cur_pod = str(_pm_name['pod'].iloc[0]).strip() if not _pm_name.empty else ''
                if not _cur_pod or _cur_pod.lower() in ('nan', 'none', ''):
                    _cur_pod = str(_cur.get('POD', '') or '').strip() if hasattr(_cur, 'get') else ''

                _hs_pod  = str(_hr.get('_pod', '') or '').strip()
                _new_mrr = float(_hr['_mrr']) if pd.notna(_hr['_mrr']) else _cur_mrr
                _new_gl  = _hr['_start_date'].strftime('%Y-%m-%d') if pd.notna(_hr['_start_date']) else (
                               _cur_gl.strftime('%Y-%m-%d') if pd.notna(_cur_gl) else '')
                _new_fsd = _hr['_fsd'].strftime('%Y-%m-%d') if pd.notna(_hr['_fsd']) else ''
                # Apply pre-checked ONLY on real changes: name, POD, MRR,
                # lifecycle turning terminating — or when the client is new.
                _pod_diff = bool(_hs_pod) and bool(_cur_pod) and _hs_pod.lower() != _cur_pod.lower()
                _mrr_diff = abs(_new_mrr - _cur_mrr) > 0.01
                _lc_diff  = bool(_hr['_is_terminating'])
                _has_diff = (_status in ('New Client', 'Name Changed')) or _mrr_diff or _pod_diff or _lc_diff

                _recon_rows.append({
                    'Apply':              _has_diff,
                    'Record ID':          _rid_now,
                    'HS Name':            _hr['client_name'],
                    'Client':             _vol_rid_to_name.get(_rid_now, _hr['client_name']) if _rid_now else _hr['client_name'],
                    'Current POD':        _cur_pod or '—',
                    'New POD':            _hs_pod or _cur_pod or '',
                    'Status':             _status,
                    'Lifecycle':          _hr['_lifecycle'],
                    'Terminating':        bool(_hr['_is_terminating']),
                    'Current MRR ($)':    _cur_mrr,
                    'New MRR ($)':        _new_mrr,
                    'Current Start Date': str(_cur_gl.date()) if pd.notna(_cur_gl) else '',
                    'New Start Date':     _new_gl,
                    'Final Svc Date':     _new_fsd,
                })

            # ── Pass 2: volume clients not matched in Pass 1 ─────────────
            # For each, look the rid up in the FULL HubSpot file:
            #   found + lifecycle churn* → 'Churn' (info only, rid + lifecycle shown)
            #   found + other lifecycle  → 'In Both' (was filtered out of Pass 1 by POD rule)
            #   not found at all         → 'Not in HubSpot' (pre-checked for review)
            for _bc in _baseline_clients_raw:
                _bc_norm = _norm_name(_bc)
                _bc_rid  = _vol_name_to_rid.get(_bc_norm, '')
                if _bc_rid and _bc_rid in _recon_seen_rids:
                    continue
                if _bc_norm in _recon_seen_names:
                    continue
                _bc_cur = _curr_map.get(_bc_norm, {})
                _bc_pod = str(_bc_cur.get('POD', '') or '').strip() if hasattr(_bc_cur, 'get') else ''
                _bc_mrr = float(_bc_cur.get('MRR', 0)) if hasattr(_bc_cur, 'get') else 0.0
                _bc_gl  = _bc_cur.get('Go Live', pd.NaT) if hasattr(_bc_cur, 'get') else pd.NaT
                _bc_fsd = _bc_cur.get('Final Service Date', pd.NaT) if hasattr(_bc_cur, 'get') else pd.NaT

                _hs_info = _hs_all_by_rid.get(_bc_rid) if _bc_rid else None
                if _hs_info is not None:
                    _bc_lc = _hs_info.get('lifecycle', '') or '—'
                    if _bc_lc.lower().startswith('churn'):
                        _bc_status = 'Churn'
                    else:
                        _bc_status = 'In Both'
                else:
                    _bc_lc     = '—'
                    _bc_status = 'Not in HubSpot'

                _recon_rows.append({
                    'Apply':              _bc_status == 'Not in HubSpot',
                    'Record ID':          _bc_rid,
                    'HS Name':            _hs_info.get('name', _bc) if _hs_info else _bc,
                    'Client':             _bc,
                    'Current POD':        _bc_pod or '—',
                    'New POD':            _bc_pod or '',
                    'Status':             _bc_status,
                    'Lifecycle':          _bc_lc,
                    'Terminating':        False,
                    'Current MRR ($)':    _bc_mrr,
                    'New MRR ($)':        _bc_mrr,
                    'Current Start Date': str(_bc_gl.date()) if pd.notna(_bc_gl) else '',
                    'New Start Date':     '',
                    'Final Svc Date':     str(_bc_fsd.date()) if pd.notna(_bc_fsd) else '',
                })

            # Only surface rows that need a human decision: hide clean 'In Both'
            # matches (no name/POD/MRR/lifecycle diff) and 'Churn' rows — those
            # need no action, churn is already reflected via HubSpot's own status.
            _recon_rows = [
                r for r in _recon_rows
                if not (r['Status'] == 'In Both' and not r['Apply'])
                and r['Status'] != 'Churn'
            ]
            st.session_state.hs_recon_df = pd.DataFrame(_recon_rows) if _recon_rows else pd.DataFrame()

        with st.expander("📋 Client Reconciliation", expanded=True):
            _recon_df_now = st.session_state.get('hs_recon_df')
            if _recon_df_now is None or _recon_df_now.empty:
                st.success("✅ All clients matched cleanly between Volume and HubSpot — nothing to reconcile.")
            else:
                st.caption(
                    f"Showing **{len(_recon_df_now)}** client(s) with a discrepancy (new, name/POD/MRR change, "
                    "churned in HubSpot, or missing from HubSpot). Clients matching cleanly are hidden."
                )
                st.caption(
                    "☑️ Check **Apply** to apply the proposed change. "
                    "Edit **New MRR**, **New Start Date**, or **Final Svc Date** cells manually if needed. "
                    "Rows marked **Not in HubSpot** may indicate churned clients."
                )
                # Rebuild recon table if columns changed, it carries legacy statuses,
                # or every single row is "New Client" (signature of the old record_id
                # bug where df_clean lacked record_id and nothing matched by rid).
                _legacy_statuses = {'Only in HubSpot', 'Only in Volume'}
                _status_col_now  = _recon_df_now.get('Status', pd.Series(dtype=str))
                _all_new_client  = len(_recon_df_now) > 3 and (_status_col_now == 'New Client').all()
                if ('Current POD' not in _recon_df_now.columns
                        or 'New POD' not in _recon_df_now.columns
                        or 'Record ID' not in _recon_df_now.columns
                        or _status_col_now.isin(_legacy_statuses).any()
                        or _all_new_client):
                    st.session_state['hs_recon_df'] = None
                    st.rerun(scope="fragment")
                _recon_pod_opts = [''] + sorted(set(lista_pods) | set(
                    _recon_df_now['Current POD'].replace('—', '').dropna().astype(str).unique().tolist()
                ))
                _recon_clients_opts = st.session_state.hs_recon_df['Client'].tolist()
                st.session_state.hs_recon_df = st.data_editor(
                    st.session_state.hs_recon_df,
                    use_container_width=True,
                    hide_index=True,
                    disabled=['Record ID', 'HS Name', 'Client', 'Current POD', 'Status', 'Lifecycle', 'Terminating',
                               'Current MRR ($)', 'Current Start Date'],
                    column_config={
                        'Apply':           st.column_config.CheckboxColumn('Apply', default=False),
                        'Record ID':       st.column_config.TextColumn('Record ID'),
                        'HS Name':         st.column_config.TextColumn('HS Name (HubSpot)'),
                        'Client':          st.column_config.TextColumn('Client'),
                        'Current POD':     st.column_config.TextColumn('Current POD'),
                        'New POD':         st.column_config.SelectboxColumn('New POD', options=_recon_pod_opts, default=''),
                        'Status':          st.column_config.TextColumn('Status'),
                        'Lifecycle':       st.column_config.TextColumn('Lifecycle'),
                        'Terminating':     st.column_config.CheckboxColumn('Terminating', disabled=True),
                        'Current MRR ($)': st.column_config.NumberColumn('Current MRR ($)', format='$%.2f'),
                        'New MRR ($)':     st.column_config.NumberColumn('New MRR ($)', format='$%.2f'),
                        'Current Start Date': st.column_config.TextColumn('Current Start Date'),
                        'New Start Date':  st.column_config.TextColumn('New Start Date'),
                        'Final Svc Date':  st.column_config.TextColumn('Final Svc Date'),
                    },
                    key="hs_recon_editor",
                )

                _apply_rows = st.session_state.hs_recon_df[st.session_state.hs_recon_df['Apply'] == True]
                if st.button(
                    f"✅ Apply {len(_apply_rows)} Selected Changes",
                    type="primary", key="hs_apply_btn",
                    disabled=len(_apply_rows) == 0
                ):
                    # ── Split into two flows ─────────────────────────────────
                    #  1. Existing clients (in Volume, Go Live > 1 month ago):
                    #     field updates only (POD / MRR / lifecycle / dates).
                    #  2. New Clients OR young clients (Go Live < 1 month —
                    #     volume not yet stable): queue for AI re-projection.
                    _one_month_ago = pd.Timestamp.today().normalize() - relativedelta(months=1)
                    _upd_idx, _proj_idx = [], []
                    for _ix, _ar in _apply_rows.iterrows():
                        _row_status = str(_ar.get('Status', '') or '')
                        if _row_status == 'New Client':
                            _proj_idx.append(_ix)
                            continue
                        _gl_ts = pd.to_datetime(str(_ar.get('Current Start Date', '') or ''), errors='coerce')
                        if pd.notna(_gl_ts) and _gl_ts >= _one_month_ago:
                            _proj_idx.append(_ix)   # young client → re-project
                        else:
                            _upd_idx.append(_ix)
                    _proj_rows_df = _apply_rows.loc[_proj_idx] if _proj_idx else pd.DataFrame()
                    _apply_rows   = _apply_rows.loc[_upd_idx]  if _upd_idx  else _apply_rows.iloc[0:0]

                    # ── Flow 2: queue projection candidates to AI Prediction ─
                    if not _proj_rows_df.empty:
                        _proj_ai_rows = []
                        for _, _pr in _proj_rows_df.iterrows():
                            _proj_ai_rows.append({
                                'Company Name':    str(_pr.get('HS Name', '') or _pr.get('Client', '')).strip(),
                                'POD':             str(_pr.get('New POD', '') or '').strip(),
                                'Go Live Date':    str(_pr.get('New Start Date', '') or '').strip(),
                                'MRR ($)':         float(_pr.get('New MRR ($)', 0) or 0),
                                'PMS':             '',
                                'Res Doors':       0,
                                'Res Properties':  0,
                                'Comm Doors':      0,
                                'Comm Properties': 0,
                                'SQFT Commercial': 0,
                                'Corp Books':      '',
                            })
                        _proj_ai_df = pd.DataFrame(_proj_ai_rows)
                        _proj_ai_df = _enrich_ai_from_hs(_proj_ai_df, st.session_state.get('hs_parsed'))
                        # Upsert into the AI manual queue (match on Company Name)
                        _ai_q = st.session_state.get('ai_manual_clients', pd.DataFrame())
                        if not _ai_q.empty and 'Company Name' in _ai_q.columns:
                            _q_keys = _ai_q['Company Name'].astype(str).str.lower().str.strip()
                            _fresh = _proj_ai_df[~_proj_ai_df['Company Name'].astype(str).str.lower().str.strip().isin(set(_q_keys))]
                            st.session_state.ai_manual_clients = pd.concat([_ai_q, _fresh], ignore_index=True)
                        else:
                            st.session_state.ai_manual_clients = _proj_ai_df.copy()
                        # Keep the early-access AI panel in sync
                        _pre_q = st.session_state.get('hs_pre_ai_manual_clients', pd.DataFrame())
                        if _pre_q.empty:
                            st.session_state['hs_pre_ai_manual_clients'] = _proj_ai_df.copy()
                        else:
                            _pre_keys = _pre_q['Company Name'].astype(str).str.lower().str.strip()
                            _fresh_p  = _proj_ai_df[~_proj_ai_df['Company Name'].astype(str).str.lower().str.strip().isin(set(_pre_keys))]
                            if not _fresh_p.empty:
                                st.session_state['hs_pre_ai_manual_clients'] = pd.concat([_pre_q, _fresh_p], ignore_index=True)
                        st.info(
                            f"🤖 {len(_proj_ai_df)} client(s) queued for AI Prediction "
                            "(new clients or Go Live under 1 month — volume not stable yet). "
                            "Run the AI Prediction panel and Add to Baseline to project them."
                        )

                    # ── Flow 1: field updates for stable existing clients ────
                    _overrides = {}
                    for _, _ar in _apply_rows.iterrows():
                        _new_pod_val = str(_ar.get('New POD', '') or '').strip()
                        _cur_pod_val = str(_ar.get('Current POD', '') or '').replace('—', '').strip()
                        _overrides[_ar['Client']] = {
                            'mrr':            _ar['New MRR ($)'],
                            'start_date':     _ar['New Start Date'],
                            'fsd':            _ar['Final Svc Date'],
                            'is_terminating': bool(_ar['Terminating']),
                            'lifecycle':      _ar['Lifecycle'],
                            'pod':            _new_pod_val if _new_pod_val else _cur_pod_val,
                        }
                    st.session_state.hs_client_overrides = _overrides
                    # Also update df_clients_unique so it reflects in downstream calculations
                    if 'df_clients_unique' in st.session_state:
                        _dcu = st.session_state.df_clients_unique.copy()
                        for _cname, _ov in _overrides.items():
                            _mask = _dcu['client_name'].str.lower().str.strip() == _cname.lower().strip()
                            if _mask.any():
                                # Existing client — update in place
                                if _ov['mrr'] is not None:
                                    _dcu.loc[_mask, 'MRR'] = _ov['mrr']
                                if _ov['start_date']:
                                    try:
                                        _dcu.loc[_mask, 'Go Live'] = pd.to_datetime(_ov['start_date'])
                                    except Exception:
                                        pass
                                if _ov['fsd']:
                                    try:
                                        _dcu.loc[_mask, 'Final Service Date'] = pd.to_datetime(_ov['fsd'])
                                    except Exception:
                                        pass
                                if _ov.get('pod'):
                                    _dcu.loc[_mask, 'POD'] = str(_ov['pod']).strip()
                            else:
                                # "New in HubSpot" client — add a new row to baseline
                                _new_row = {c: None for c in _dcu.columns}
                                _new_row['client_name'] = _cname
                                _new_row['MRR']         = _ov.get('mrr', 0.0)
                                _new_row['POD']         = str(_ov.get('pod', '') or '').strip()
                                try:
                                    _new_row['Go Live'] = pd.to_datetime(_ov.get('start_date')) if _ov.get('start_date') else pd.NaT
                                except Exception:
                                    _new_row['Go Live'] = pd.NaT
                                try:
                                    _new_row['Final Service Date'] = pd.to_datetime(_ov.get('fsd')) if _ov.get('fsd') else pd.NaT
                                except Exception:
                                    _new_row['Final Service Date'] = pd.NaT
                                _dcu = pd.concat([_dcu, pd.DataFrame([_new_row])], ignore_index=True)
                        st.session_state.df_clients_unique = _dcu
                    _build_client_master_map()   # re-sync maps with reconciliation overrides
                    # ── Patch df_vol_export immediately so the download reflects
                    # the reconciled values without needing a cascade re-run ──────
                    _vol_exp_now = st.session_state.get('df_vol_export', pd.DataFrame())
                    if not _vol_exp_now.empty and 'client_name' in _vol_exp_now.columns:
                        _ve = _vol_exp_now.copy()
                        _ve_key = _ve['client_name'].astype(str).str.lower().str.strip()
                        for _ov_cn, _ov_v in _overrides.items():
                            _ov_k = _ov_cn.lower().strip()
                            _ve_m = _ve_key == _ov_k
                            if not _ve_m.any():
                                continue
                            if _ov_v.get('mrr') and 'MRR' in _ve.columns:
                                _ve.loc[_ve_m, 'MRR'] = float(_ov_v['mrr'])
                            if _ov_v.get('start_date') and 'Go Live' in _ve.columns:
                                try: _ve.loc[_ve_m, 'Go Live'] = pd.to_datetime(_ov_v['start_date'])
                                except Exception: pass
                            if _ov_v.get('fsd') and 'Final Service Date' in _ve.columns:
                                try: _ve.loc[_ve_m, 'Final Service Date'] = pd.to_datetime(_ov_v['fsd'])
                                except Exception: pass
                            if _ov_v.get('pod') and 'POD' in _ve.columns:
                                _ve.loc[_ve_m, 'POD'] = str(_ov_v['pod']).strip()
                        st.session_state['df_vol_export'] = _ve
                    # Also force reconciliation rebuild so it reflects the applied values
                    st.session_state['hs_recon_df'] = None
                    st.success(
                        f"✅ Applied changes for {len(_overrides)} client(s). "
                        "Volume export updated — download reflects the latest reconciliation."
                    )
                    if _overrides:
                        _term_count = sum(1 for v in _overrides.values() if v['is_terminating'])
                        if _term_count:
                            st.warning(
                                f"⚠️ {_term_count} terminating client(s) flagged — "
                                "their capacity will be marked at-risk in the results."
                            )

        # ── D. Onboarding New Clients ─────────────────────────────────────
        # Any HubSpot client not in baseline — matched by record_id (name as
        # fallback when the row has no rid). Excludes Churn and blank lifecycle.
        _ob_lc_blank = {'—', '', 'none', 'nan'}
        _ob_lc_norm  = _df_hs_view['_lifecycle'].astype(str).str.lower().str.strip()
        if 'record_id' in _df_hs_view.columns:
            _ob_rids = _df_hs_view['record_id'].map(_rid_int)
        else:
            _ob_rids = pd.Series('', index=_df_hs_view.index)
        _ob_name_in_vol = _df_hs_view['client_name'].astype(str).apply(_norm_name).isin(_baseline_clients)
        _ob_in_vol = _ob_rids.isin(_vol_rid_set) | ((_ob_rids == '') & _ob_name_in_vol)
        _df_onboard = _df_hs_view[
            ~_ob_in_vol &
            ~_ob_lc_norm.str.startswith('churn') &
            ~_ob_lc_norm.isin(_ob_lc_blank) &
            _df_hs_view['_lifecycle'].astype(str).str.strip().ne('')
        ].copy()

        if not _df_onboard.empty:
            with st.expander(f"🆕 New Clients — Not in Baseline ({len(_df_onboard)})", expanded=True):
                st.info(
                    f"**{len(_df_onboard)} client(s)** found in HubSpot but not present in the current baseline. "
                    "You can run the AI Prediction for them in Step 4."
                )
                _ob_disp = _df_onboard[[
                    'client_name', '_pod', '_lifecycle', '_pms', '_mrr', '_start_date'
                ]].copy()
                _ob_disp.columns = ['Client', 'POD', 'Lifecycle', 'PMS', 'MRR ($)', 'Start Date']
                _ob_disp['Start Date'] = pd.to_datetime(_ob_disp['Start Date'], errors='coerce').dt.strftime('%Y-%m-%d').fillna('—')
                _ob_disp['POD'] = _ob_disp['POD'].replace({'nan': '—', '': '—', 'None': '—'}).fillna('—')
                # Display as read-only table — avoids data_editor React #185 crash
                # inside fragments when data shape changes between renders
                st.dataframe(
                    _ob_disp,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        'MRR ($)': st.column_config.NumberColumn('MRR ($)', format='$%.0f'),
                    },
                )
                _ob_all_clients = _ob_disp['Client'].tolist()
                _hs_ob_ms_key = f"hs_ob_ms_{abs(hash(tuple(sorted(_ob_all_clients))))}"
                _sel_clients = st.multiselect(
                    "Select clients to queue:",
                    options=_ob_all_clients,
                    default=_ob_all_clients,
                    key=_hs_ob_ms_key,
                )
                _sel_ob = _ob_disp[_ob_disp['Client'].isin(_sel_clients)]
                if st.button(
                    f"🤖 Queue {len(_sel_ob)} Clients for AI Prediction",
                    type="primary", key="hs_queue_ai_btn",
                    disabled=len(_sel_ob) == 0
                ):
                    # Pre-populate ai_manual_clients with these new clients
                    _new_ai_rows = []
                    for _, _nr in _sel_ob.iterrows():
                        _new_ai_rows.append({
                            'Company Name':      _nr['Client'],
                            'POD':               _nr['POD'] if _nr['POD'] not in ('', 'nan', 'None', '—', None) else '',
                            'Go Live Date':      _nr['Start Date'] if _nr['Start Date'] != '—' else '',
                            'MRR ($)':           float(_nr['MRR ($)']) if pd.notna(_nr['MRR ($)']) else 0.0,
                            'PMS':               _nr['PMS'] if _nr['PMS'] not in ('nan', 'Unknown', None) else '',
                            'Res Doors':         0,
                            'Res Properties':    0,
                            'Comm Doors':        0,
                            'Comm Properties':   0,
                            'SQFT Commercial':   0,
                            'Corp Books':        '',
                        })
                    _new_ai_df = pd.DataFrame(_new_ai_rows)
                    # Enrich from HubSpot before queuing (fills POD, Go Live, MRR, PMS, Res Doors, SQFT)
                    _new_ai_df = _enrich_ai_from_hs(_new_ai_df, st.session_state.get('hs_parsed'))
                    # Upsert: match on Company Name + POD; update existing rows, append truly new ones
                    _existing_ai = st.session_state.get('ai_manual_clients', pd.DataFrame())
                    _added   = 0
                    _updated = 0
                    if not _existing_ai.empty and 'Company Name' in _existing_ai.columns:
                        _ex = _existing_ai.copy()
                        _ex['_key'] = (
                            _ex['Company Name'].astype(str).str.lower().str.strip() + '||' +
                            _ex.get('POD', pd.Series([''] * len(_ex))).astype(str).str.lower().str.strip()
                        )
                        _truly_new = []
                        for _, _nr in _new_ai_df.iterrows():
                            _k = (str(_nr['Company Name']).lower().strip() + '||' +
                                  str(_nr.get('POD', '')).lower().strip())
                            if _k in _ex['_key'].values:
                                # Update existing row in place
                                _ex.loc[_ex['_key'] == _k, list(_nr.index)] = _nr.values
                                _updated += 1
                            else:
                                _truly_new.append(_nr)
                                _added += 1
                        _ex = _ex.drop(columns=['_key'])
                        if _truly_new:
                            _ex = pd.concat([_ex, pd.DataFrame(_truly_new)], ignore_index=True)
                        st.session_state.ai_manual_clients = _ex
                    else:
                        st.session_state.ai_manual_clients = _new_ai_df.copy()
                        _added = len(_new_ai_df)
                    st.session_state.hs_onboarding_clients = _new_ai_df
                    # ── Also sync hs_pre_ai_manual_clients so the early AI section refreshes ──
                    # (top-level page code only runs on full rerun; fragment fires don't trigger it)
                    _hs_pre_key_q = 'hs_pre_ai_manual_clients'
                    _hs_pre_ex_q  = st.session_state.get(_hs_pre_key_q, pd.DataFrame())
                    _hs_snap_q    = st.session_state.get('hs_parsed')
                    if _hs_pre_ex_q.empty:
                        _seeded_q = _new_ai_df.copy()
                        _seeded_q = _enrich_ai_from_hs(_seeded_q, _hs_snap_q)
                        st.session_state[_hs_pre_key_q] = _seeded_q
                    else:
                        _pre_keys_q = set(
                            _hs_pre_ex_q['Company Name'].astype(str).str.lower().str.strip() + '||' +
                            _hs_pre_ex_q.get('POD', pd.Series(['']*len(_hs_pre_ex_q))).astype(str).str.lower().str.strip()
                        )
                        _new_pre_rows_q = []
                        _update_rows_q  = []
                        for _, _qr_q in _new_ai_df.iterrows():
                            _qk_q = (str(_qr_q['Company Name']).lower().strip() + '||' +
                                     str(_qr_q.get('POD', '')).lower().strip())
                            if _qk_q in _pre_keys_q:
                                _update_rows_q.append((_qk_q, _qr_q))
                            else:
                                _new_pre_rows_q.append(_qr_q)
                        # Apply updates in-place
                        if _update_rows_q:
                            _pre_key_ser = (
                                _hs_pre_ex_q['Company Name'].astype(str).str.lower().str.strip() + '||' +
                                _hs_pre_ex_q.get('POD', pd.Series(['']*len(_hs_pre_ex_q))).astype(str).str.lower().str.strip()
                            )
                            for _uk_q, _urow_q in _update_rows_q:
                                _umask_q = _pre_key_ser == _uk_q
                                _hs_pre_ex_q.loc[_umask_q, list(_urow_q.index)] = _urow_q.values
                        # Append truly new rows
                        if _new_pre_rows_q:
                            _new_pre_df_q = _enrich_ai_from_hs(pd.DataFrame(_new_pre_rows_q), _hs_snap_q)
                            _hs_pre_ex_q = pd.concat([_hs_pre_ex_q, _new_pre_df_q], ignore_index=True)
                        st.session_state[_hs_pre_key_q] = _hs_pre_ex_q
                    # Clear the editor key so data_editor re-initialises with the new data
                    st.session_state.pop('hs_pre_ai_manual_editor', None)
                    if _added > 0 and _updated == 0:
                        st.success(
                            f"✅ {_added} client(s) queued. Opening AI Prediction panel..."
                        )
                    elif _updated > 0 and _added == 0:
                        st.success(
                            f"✅ {_updated} client(s) updated. Opening AI Prediction panel..."
                        )
                    elif _added > 0 or _updated > 0:
                        st.success(
                            f"✅ {_added} added, {_updated} updated. Opening AI Prediction panel..."
                        )
                    else:
                        st.warning(
                            "⚠️ No clients were queued — all selected clients are already in the AI Prediction table "
                            "with the same name and POD."
                        )
                    # Full page rerun so the page-level AI Prediction section
                    # (rendered before Step 2) becomes visible immediately.
                    st.rerun()

        if st.button("🔄 Re-upload HubSpot file", key="hs_reupload_btn"):
            st.session_state.hs_parsed = None
            st.session_state.hs_recon_df = None
            st.rerun(scope="fragment")

    with st.expander("🔄 HubSpot Sync", expanded=(st.session_state.get("hs_sync_choice") is None and "calc_data" in st.session_state)):
        _hs_sync_fragment()

    # ── Client Master Map viewer ──────────────────────────────────────────────
    _cmap_view = st.session_state.get('client_master_map', pd.DataFrame())
    if not _cmap_view.empty:
        with st.expander(f"🗺️ Client Master Map ({len(_cmap_view)} clients)", expanded=False):
            st.caption(
                "Single source of truth: **Client → POD → Sr. Accountant → MRR → Go Live → FSD**. "
                "Built from Master DB (Layer 1) → HubSpot (Layer 2) → Reconciliation (Layer 3). "
                "This map is applied automatically before every cascade run."
            )
            _mv_tab_pod, _mv_tab_sr, _mv_tab_vol, _mv_tab_all = st.tabs(
                ["🏷️ POD Map", "👤 Sr. Map", "📊 Volume Map", "📋 Full Table"]
            )

            with _mv_tab_pod:
                _pod_grp = (
                    _cmap_view.groupby('pod')['client_name']
                    .apply(lambda x: ', '.join(sorted(str(v) for v in x if pd.notna(v) and str(v).strip())))
                    .reset_index()
                    .rename(columns={'pod': 'POD', 'client_name': 'Clients'})
                    .sort_values('POD')
                )
                st.caption(f"**{_cmap_view['pod'].nunique()}** PODs · **{len(_cmap_view)}** clients")
                st.dataframe(_pod_grp, use_container_width=True, hide_index=True,
                             column_config={"POD": st.column_config.TextColumn("POD", width="small"),
                                            "Clients": st.column_config.TextColumn("Clients")})

            with _mv_tab_sr:
                _sr_view = _cmap_view[['client_name', 'sr_accountant', 'pod']].copy()
                _sr_view.columns = ['Client', 'Sr. Accountant', 'POD']
                _sr_view = _sr_view.sort_values(['Sr. Accountant', 'POD', 'Client'])
                _sr_no   = _sr_view['Sr. Accountant'].eq('')
                st.caption(
                    f"**{_sr_view['Sr. Accountant'].replace('', pd.NA).notna().sum()}** clients have a Sr. Accountant · "
                    f"**{_sr_no.sum()}** unassigned"
                )
                if _sr_no.any():
                    st.warning(f"⚠️ {_sr_no.sum()} client(s) have no Sr. Accountant assigned.")
                st.dataframe(_sr_view, use_container_width=True, hide_index=True)

            with _mv_tab_vol:
                _vol_view = _cmap_view[['client_name', 'pod', 'mrr', 'go_live', 'fsd', 'source']].copy()
                _vol_view.columns = ['Client', 'POD', 'MRR ($)', 'Go Live', 'FSD', 'Source']
                _vol_view['Go Live'] = pd.to_datetime(_vol_view['Go Live'], errors='coerce').dt.strftime('%Y-%m-%d').fillna('—')
                _vol_view['FSD']     = pd.to_datetime(_vol_view['FSD'],     errors='coerce').dt.strftime('%Y-%m-%d').fillna('—')
                _vol_view = _vol_view.sort_values(['POD', 'Client'])
                _no_gl  = (_vol_view['Go Live'] == '—').sum()
                _has_fsd = (_vol_view['FSD'] != '—').sum()
                st.caption(f"**{_no_gl}** clients missing Go Live · **{_has_fsd}** clients with a Final Service Date")
                st.dataframe(_vol_view, use_container_width=True, hide_index=True,
                             column_config={"MRR ($)": st.column_config.NumberColumn("MRR ($)", format="$%.0f")})

            with _mv_tab_all:
                _all_view = _cmap_view[['client_name', 'pod', 'sr_accountant', 'mrr', 'go_live', 'fsd', 'source']].copy()
                _all_view.columns = ['Client', 'POD', 'Sr. Accountant', 'MRR ($)', 'Go Live', 'FSD', 'Source']
                _all_view['Go Live'] = pd.to_datetime(_all_view['Go Live'], errors='coerce').dt.strftime('%Y-%m-%d').fillna('—')
                _all_view['FSD']     = pd.to_datetime(_all_view['FSD'],     errors='coerce').dt.strftime('%Y-%m-%d').fillna('—')
                _all_view = _all_view.sort_values(['POD', 'Sr. Accountant', 'Client'])
                st.dataframe(_all_view, use_container_width=True, hide_index=True,
                             column_config={"MRR ($)": st.column_config.NumberColumn("MRR ($)", format="$%.0f")})

# ── AI Prediction for queued onboarding clients (early access, before Step 2) ──
_hs_queued = st.session_state.get('ai_manual_clients', pd.DataFrame())
if "calc_data" in st.session_state and not _hs_queued.empty:
    # Keep hs_pre manual table in sync with the HubSpot queue (upsert, don't overwrite user edits)
    _hs_pre_key = 'hs_pre_ai_manual_clients'
    _hs_pre_existing = st.session_state.get(_hs_pre_key, pd.DataFrame())
    _hs_parsed_snap = st.session_state.get('hs_parsed')
    if _hs_pre_existing.empty:
        # First time — seed from HubSpot queue, then enrich with HubSpot data
        _seeded = _hs_queued.copy()
        _seeded = _enrich_ai_from_hs(_seeded, _hs_parsed_snap)
        st.session_state[_hs_pre_key] = _seeded
    else:
        # Upsert: add any newly queued clients not yet in the pre-table
        _pre_keys = set(
            (_hs_pre_existing['Company Name'].astype(str).str.lower().str.strip() + '||' +
             _hs_pre_existing.get('POD', pd.Series(['']*len(_hs_pre_existing))).astype(str).str.lower().str.strip())
        )
        _new_pre_rows = []
        for _, _qr in _hs_queued.iterrows():
            _qk = str(_qr['Company Name']).lower().strip() + '||' + str(_qr.get('POD', '')).lower().strip()
            if _qk not in _pre_keys:
                _new_pre_rows.append(_qr)
        if _new_pre_rows:
            _new_pre_df = _enrich_ai_from_hs(pd.DataFrame(_new_pre_rows), _hs_parsed_snap)
            st.session_state[_hs_pre_key] = pd.concat(
                [_hs_pre_existing, _new_pre_df], ignore_index=True
            )
    # Default widget states for first render
    if 'hs_pre_ai_input_mode' not in st.session_state:
        st.session_state['hs_pre_ai_input_mode'] = "✏️ Manual Entry"

    _n_queued = len(_hs_queued)
    _ai_already_run = 'hs_pre_ai_results' in st.session_state
    with st.expander(
        f"🤖 AI Prediction — {_n_queued} New Onboarding Client(s)",
        expanded=(not _ai_already_run)
    ):
        _make_ai_prediction_fragment(pfx="hs_pre", add_to_scenario=False, add_to_baseline=True)()

# ==========================================
# STEP 2: SIMULATOR (AUTOMATIONS & ADJUSTMENTS)
# ==========================================
if "calc_data" in st.session_state:
    with st.expander("✍️ Step 2: Efficiency Initiatives", expanded=(not st.session_state.get('_s2_collapsed', False) and "final_dashboards" not in st.session_state)):

        # ── Prompt: ask the user before showing the efficiency tables ────────────
        if st.session_state.s2_efficiency_choice is None:
            st.info(
                "**Would you like to configure efficiency initiatives?**\n\n"
                "You can add Automations, extra hours, or reductions — or skip directly to Step 3 & 4."
            )
            _eff_col1, _eff_col2, _ = st.columns([1.5, 2, 4])
            with _eff_col1:
                if st.button("⚙️ Add Efficiency", type="primary", use_container_width=True):
                    st.session_state.s2_efficiency_choice = "yes"
                    st.session_state['_s2_proceed'] = False   # reset gate
                    st.rerun()
            with _eff_col2:
                if st.button("⏭️ Skip to Step 3 & 4", use_container_width=True):
                    st.session_state.s2_efficiency_choice = "skip"
                    st.session_state['_s2_collapsed'] = True
                    st.rerun()
            st.stop()

        # ── Allow the user to change their mind ─────────────────────────────────
        if st.session_state.s2_efficiency_choice == "skip":
            st.success("Efficiency step skipped — no automations or adjustments will be applied.")
            if st.button("⚙️ Go back and add efficiency initiatives", key="s2_back_btn"):
                st.session_state.s2_efficiency_choice = "yes"
                st.session_state['_s2_proceed'] = False   # reset gate
                st.rerun()
        else:
            # Show the full efficiency tables
            st.markdown("1️⃣ Apply Automations **$\\rightarrow$** 2️⃣ Add Historical Hours **$\\rightarrow$** 3️⃣ Apply Reductions.")
            if st.button("⏭️ Skip efficiency / remove all adjustments", key="s2_skip_btn"):
                st.session_state.s2_efficiency_choice = "skip"
                st.rerun()

        # ── Fragment functions — each editor reruns independently, no full-page flash ──

        @st.fragment
        def _auto_tab_fragment():
            st.markdown(
                "**Choose Client, Task, and the metric(s) this automation reduces (%).** "
                "Use the **Affects** dropdown to select which factors are impacted."
            )
            _auto_tmpl = pd.DataFrame([
                {"Initiative Name": "AP Automation", "Client": "All",
                 "Task (Type - Subtype)": "AP - Invoice Processing",
                 "Affects": "Vol Proc + Vol Rev",
                 "M1 (%)": 10, "M2 (%)": 15, "M3 (%)": 20, "M4 (%)": 20, "M5 (%)": 20, "M6 (%)": 20, "M7 (%)": 20},
                {"Initiative Name": "AI Coding", "Client": "Acme Corp",
                 "Task (Type - Subtype)": "All",
                 "Affects": "AHT Proc",
                 "M1 (%)": 5, "M2 (%)": 5, "M3 (%)": 10, "M4 (%)": 10, "M5 (%)": 10, "M6 (%)": 10, "M7 (%)": 10},
            ])
            _tmpl_buf = BytesIO()
            _auto_tmpl.to_excel(_tmpl_buf, index=False)
            st.download_button("📄 Download Automations Template", _tmpl_buf.getvalue(),
                               file_name="Automations_Template.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="dl_auto_tmpl")
            _auto_upload = st.file_uploader("📂 Load automations from Excel (optional)",
                                            type=["xlsx","xls"], key="auto_file_load")
            if _auto_upload:
                try:
                    _auto_loaded = pd.read_excel(_auto_upload)
                    _need_cols   = ["Initiative Name","Client","Task (Type - Subtype)","Affects",
                                    "M1 (%)","M2 (%)","M3 (%)","M4 (%)","M5 (%)","M6 (%)","M7 (%)"]
                    for _nc in _need_cols:
                        if _nc not in _auto_loaded.columns: _auto_loaded[_nc] = None
                    st.session_state.automations_df = _auto_loaded[_need_cols].copy()
                    st.success(f"Loaded {len(_auto_loaded)} automation rows.")
                except Exception as _e:
                    st.error(f"Could not load file: {_e}")
            if "Confirmed" not in st.session_state.automations_df.columns:
                st.session_state.automations_df.insert(0, "Confirmed", False)
            if "POD" not in st.session_state.automations_df.columns:
                st.session_state.automations_df.insert(2, "POD", "")
            if "PMS" not in st.session_state.automations_df.columns:
                st.session_state.automations_df.insert(3, "PMS", "")
            _auto_pods_opts = ["", "All"] + lista_pods
            _auto_pms_opts  = _get_pms_opts(include_all=True)
            st.caption("☑️ Check **Confirmed** to include a row. Leave **POD / PMS / Client / Task** blank or 'All' to apply broadly.")
            st.session_state.automations_df = st.data_editor(
                st.session_state.automations_df,
                num_rows="dynamic",
                use_container_width=True,
                key="auto_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows are applied in Step 3"),
                    "POD": st.column_config.SelectboxColumn("POD", options=_auto_pods_opts, default="", help="Leave blank or 'All' to apply to every POD"),
                    "PMS": st.column_config.SelectboxColumn("PMS", options=_auto_pms_opts, default="", help="Leave blank or 'All' to apply to every PMS"),
                    "Client": st.column_config.SelectboxColumn("Client", options=lista_clientes, default="All"),
                    "Task (Type - Subtype)": st.column_config.SelectboxColumn("Task", options=lista_tareas, default="All"),
                    "Affects": st.column_config.SelectboxColumn("Affects", options=AFFECTS_OPTIONS, default="All (Vol + AHT)",
                        help="Vol Proc = Processing Volume | Vol Rev = Review Volume | AHT Proc = Processing Handle Time | AHT Rev = Review Handle Time"),
                    "M1 (%)": st.column_config.NumberColumn("M1 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M2 (%)": st.column_config.NumberColumn("M2 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M3 (%)": st.column_config.NumberColumn("M3 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M4 (%)": st.column_config.NumberColumn("M4 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M5 (%)": st.column_config.NumberColumn("M5 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M6 (%)": st.column_config.NumberColumn("M6 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M7 (%)": st.column_config.NumberColumn("M7 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                }
            )

            # ── Enforce cumulative roll-over: each month ≥ previous month ────────
            _pct_cols = ["M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"]
            if not st.session_state.automations_df.empty:
                _existing = [c for c in _pct_cols if c in st.session_state.automations_df.columns]
                if _existing:
                    _num_before = st.session_state.automations_df[_existing].apply(pd.to_numeric, errors='coerce').fillna(0.0)
                    _num_after  = _num_before.cummax(axis=1)
                    if not _num_before.equals(_num_after):
                        st.session_state.automations_df[_existing] = _num_after
                        st.rerun(scope="fragment")

        # ── Helper: detect client name mismatches against the cascade ──────────
        def _find_name_mismatches(df, avail_clients):
            """Return list of unrecognized non-empty Client values not in avail_clients."""
            if df.empty or 'Client' not in df.columns or not avail_clients:
                return []
            _avail_set   = set(avail_clients)
            _avail_lower = {c.lower().strip(): c for c in avail_clients}
            _bad = []
            for _, _row in df.iterrows():
                _name = str(_row.get('Client', '') or '').strip()
                if not _name or _name in _avail_set or _name.lower() in _avail_lower:
                    continue
                _bad.append(_name)
            return list(dict.fromkeys(_bad))   # unique, order preserved

        def _show_name_mismatch_ui(bad_names, label=""):
            """Warn about client names not in the cascade."""
            if not bad_names:
                return
            st.warning(
                f"⚠️ **{len(bad_names)} nombre(s) no encontrado(s)** en la cascada "
                f"— estas filas serán ignoradas: "
                + ", ".join(f"`{n}`" for n in bad_names[:8])
                + (" ..." if len(bad_names) > 8 else "")
                + "\n\n💡 Si el nombre cambió en HubSpot, vuelve a subir el archivo HubSpot "
                "y re-corre la cascada — los nombres se unifican automáticamente por Record ID."
            )

        @st.fragment
        def _hist_tab_fragment():
            st.markdown("**Pure extra hours to add per month (e.g. Historical Accounting). Include the POD for new clients.**")
            _avail_pods_h = [""] + lista_pods
            _avail_cli_h  = st.session_state.calc_data.get('clientes_validos', [])
            _hist_tmpl = pd.DataFrame([
                {"POD": "POD A", "Client": "Acme Corp", "Required Role": "Accountant I",
                 "M1 (Hrs)": 20, "M2 (Hrs)": 20, "M3 (Hrs)": 20,
                 "M4 (Hrs)": 0,  "M5 (Hrs)": 0,  "M6 (Hrs)": 0,  "M7 (Hrs)": 0},
            ])
            _ht_buf = BytesIO()
            _hist_tmpl.to_excel(_ht_buf, index=False)
            _ht_dl_col, _ht_ul_col = st.columns([1, 1])
            with _ht_dl_col:
                st.download_button("📄 Download Add Hours Template", _ht_buf.getvalue(),
                                   file_name="Add_Hours_Template.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="dl_hist_tmpl")
            with _ht_ul_col:
                _hist_upload = st.file_uploader("📂 Upload Add Hours file", type=["xlsx"],
                                                key="fu_hist_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Add Hours file (.xlsx)")
                if _hist_upload is not None:
                    try:
                        _hist_up_df = pd.read_excel(_hist_upload)
                        if 'Role' in _hist_up_df.columns and 'Required Role' not in _hist_up_df.columns:
                            _hist_up_df = _hist_up_df.rename(columns={'Role': 'Required Role'})
                        _hist_expected = ['Confirmed', 'POD', 'Client', 'Required Role',
                                          'M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']
                        for _hc2 in _hist_expected:
                            if _hc2 not in _hist_up_df.columns:
                                _hist_up_df[_hc2] = True if _hc2 == 'Confirmed' else (0.0 if '(Hrs)' in _hc2 else '')
                        _hist_up_df = _hist_up_df[_hist_expected]
                        # All rows from upload are confirmed by default
                        _hist_up_df['Confirmed'] = True
                        for _hc2 in ['M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']:
                            _hist_up_df[_hc2] = pd.to_numeric(_hist_up_df[_hc2], errors='coerce').fillna(0.0)
                        # Normalize client names case-insensitively
                        _cli_norm_h = {c.lower().strip(): c for c in _avail_cli_h if c}
                        _hist_up_df['Client'] = _hist_up_df['Client'].fillna('').astype(str).str.strip().apply(
                            lambda v: _cli_norm_h.get(v.lower(), v) if v else ''
                        )
                        # Normalize POD
                        _pod_norm_h = {p.lower().strip(): p for p in lista_pods if p}
                        _hist_up_df['POD'] = _hist_up_df['POD'].fillna('').astype(str).str.strip().apply(
                            lambda v: _pod_norm_h.get(v.lower(), v) if v else ''
                        )
                        st.session_state.historical_df = _hist_up_df
                        _up_mm = _find_name_mismatches(_hist_up_df, _avail_cli_h)
                        if _up_mm:
                            st.success(f"✅ Loaded {len(_hist_up_df)} row(s) — {len(_up_mm)} nombre(s) requieren revisión (ver abajo).")
                        else:
                            st.success(f"✅ Loaded {len(_hist_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _he:
                        st.error(f"❌ Could not read file: {_he}")
            if "Confirmed" not in st.session_state.historical_df.columns:
                st.session_state.historical_df.insert(0, "Confirmed", False)
            if "POD" not in st.session_state.historical_df.columns:
                st.session_state.historical_df.insert(1, "POD", "")
            # Validate client names in current table
            _hist_mm = _find_name_mismatches(st.session_state.historical_df, _avail_cli_h)
            _show_name_mismatch_ui(_hist_mm)
            st.caption("☑️ **Confirmed** rows are included in the cascade. All uploaded rows are confirmed by default.")
            st.session_state.historical_df = st.data_editor(
                st.session_state.historical_df,
                num_rows="dynamic",
                use_container_width=True,
                key="hist_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=True, help="Only confirmed rows are applied in Step 3"),
                    "POD": st.column_config.SelectboxColumn("POD", options=_avail_pods_h, default="", help="Required for new clients not yet in the cascade"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_avail_cli_h, required=True),
                    "Required Role": st.column_config.SelectboxColumn("Required Role", options=roles_permitidos, required=True),
                }
            )

        @st.fragment
        def _red_tab_fragment():
            st.markdown(
                "**Manual hours to subtract.** Targeting is hierarchical — specify as much or as little as needed:\n\n"
                "- **POD only** → prorates across all clients & roles in that POD\n"
                "- **POD + Role** → prorates across all clients in that POD for that role\n"
                "- **POD + Client** → prorates across all roles for that client\n"
                "- **POD + Client + Role** → applies to that exact combination\n"
                "- **Client + Role** → applies to that client/role (no POD filter)"
            )
            _red_tmpl = pd.DataFrame([
                {"Confirmed": True, "POD": "POD A", "Client": "", "Required Role": "",
                 "M1 (Hrs)": 10, "M2 (Hrs)": 10, "M3 (Hrs)": 0, "M4 (Hrs)": 0, "M5 (Hrs)": 0, "M6 (Hrs)": 0, "M7 (Hrs)": 0},
                {"Confirmed": True, "POD": "POD A", "Client": "", "Required Role": "Accountant I",
                 "M1 (Hrs)": 5,  "M2 (Hrs)": 5,  "M3 (Hrs)": 0, "M4 (Hrs)": 0, "M5 (Hrs)": 0, "M6 (Hrs)": 0, "M7 (Hrs)": 0},
                {"Confirmed": True, "POD": "",      "Client": "Acme Corp", "Required Role": "Accountant I",
                 "M1 (Hrs)": 8,  "M2 (Hrs)": 0,  "M3 (Hrs)": 0, "M4 (Hrs)": 0, "M5 (Hrs)": 0, "M6 (Hrs)": 0, "M7 (Hrs)": 0},
            ])
            _rt_buf = BytesIO()
            _red_tmpl.to_excel(_rt_buf, index=False)
            _rt_dl_col, _rt_ul_col = st.columns([1, 1])
            with _rt_dl_col:
                st.download_button("📄 Download Remove Hours Template", _rt_buf.getvalue(),
                                   file_name="Remove_Hours_Template.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="dl_red_tmpl")
            with _rt_ul_col:
                _red_upload = st.file_uploader("📂 Upload Remove Hours file", type=["xlsx"],
                                               key="fu_red_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Remove Hours file (.xlsx)")
                if _red_upload is not None:
                    try:
                        _red_up_df = pd.read_excel(_red_upload)
                        # Normalise column names — accept "Role" as alias for "Required Role"
                        if 'Role' in _red_up_df.columns and 'Required Role' not in _red_up_df.columns:
                            _red_up_df = _red_up_df.rename(columns={'Role': 'Required Role'})
                        _red_expected = ['Confirmed', 'POD', 'Client', 'Required Role',
                                         'M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']
                        for _rc in _red_expected:
                            if _rc not in _red_up_df.columns:
                                _red_up_df[_rc] = False if _rc == 'Confirmed' else (0.0 if '(Hrs)' in _rc else '')
                        _red_up_df = _red_up_df[_red_expected]
                        # All rows from upload are confirmed by default
                        _red_up_df['Confirmed'] = True
                        for _hc in ['M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']:
                            _red_up_df[_hc] = pd.to_numeric(_red_up_df[_hc], errors='coerce').fillna(0.0)
                        # Normalize POD/Client values to match exact dropdown options (case-insensitive)
                        _avail_pods = st.session_state.get('_lista_pods', lista_pods)
                        _pod_norm_map = {p.lower().strip(): p for p in _avail_pods if p}
                        _red_up_df['POD'] = _red_up_df['POD'].fillna('').astype(str).str.strip().apply(
                            lambda v: _pod_norm_map.get(v.lower(), v) if v else ''
                        )
                        _avail_clients = st.session_state.calc_data.get('clientes_validos', [])
                        _cli_norm_map = {c.lower().strip(): c for c in _avail_clients if c}
                        _red_up_df['Client'] = _red_up_df['Client'].fillna('').astype(str).str.strip().apply(
                            lambda v: _cli_norm_map.get(v.lower(), v) if v else ''
                        )
                        st.session_state.reductions_df = _red_up_df
                        _avail_cli_r = st.session_state.calc_data.get('clientes_validos', [])
                        _up_mm_r = _find_name_mismatches(_red_up_df, _avail_cli_r)
                        if _up_mm_r:
                            st.success(f"✅ Loaded {len(_red_up_df)} row(s) — {len(_up_mm_r)} nombre(s) requieren revisión (ver abajo).")
                        else:
                            st.success(f"✅ Loaded {len(_red_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _re:
                        st.error(f"❌ Could not read file: {_re}")
            if "Confirmed" not in st.session_state.reductions_df.columns:
                st.session_state.reductions_df.insert(0, "Confirmed", False)
            if "POD" not in st.session_state.reductions_df.columns:
                st.session_state.reductions_df.insert(1, "POD", "")
            _red_clients_opts = [""] + st.session_state.calc_data.get('clientes_validos', [])
            _red_pods_opts    = [""] + lista_pods
            # Validate client names in current table
            _red_avail = st.session_state.calc_data.get('clientes_validos', [])
            _red_mm = _find_name_mismatches(st.session_state.reductions_df, _red_avail)
            _show_name_mismatch_ui(_red_mm)
            st.caption("☑️ Check **Confirmed** on each row to include it in the cascade. Unconfirmed rows are ignored.")
            st.session_state.reductions_df = st.data_editor(
                st.session_state.reductions_df,
                num_rows="dynamic",
                use_container_width=True,
                key="red_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows are applied in Step 3"),
                    "POD": st.column_config.SelectboxColumn("POD", options=_red_pods_opts, default="", help="Leave blank to target by Client only"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_red_clients_opts, default="", help="Leave blank to target entire POD"),
                    "Required Role": st.column_config.SelectboxColumn("Role", options=[""] + roles_permitidos, default="", help="Leave blank to prorate across all roles"),
                    "M1 (Hrs)": st.column_config.NumberColumn("M1 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M2 (Hrs)": st.column_config.NumberColumn("M2 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M3 (Hrs)": st.column_config.NumberColumn("M3 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M4 (Hrs)": st.column_config.NumberColumn("M4 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M5 (Hrs)": st.column_config.NumberColumn("M5 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M6 (Hrs)": st.column_config.NumberColumn("M6 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M7 (Hrs)": st.column_config.NumberColumn("M7 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                }
            )

        @st.fragment
        def _doorcount_tab_fragment():
            st.markdown(
                "**Door / property count variation per client.** "
                "Applies a percentage change to that client's capacity hours for the selected months — "
                "positive % = increase (more doors), negative % = decrease. "
                "Only ✅ Confirmed rows are applied in the cascade."
            )
            _dc_avail_cli  = [""] + st.session_state.calc_data.get('clientes_validos', [])
            _dc_avail_pods = [""] + lista_pods

            # ── Template download ─────────────────────────────────────────────
            _dc_tmpl = pd.DataFrame([
                {"Client": "Acme Corp", "POD": "POD A",
                 "M1 (%)": 5.0, "M2 (%)": 5.0, "M3 (%)": 0.0,
                 "M4 (%)": 0.0, "M5 (%)": 0.0, "M6 (%)": 0.0, "M7 (%)": 0.0},
                {"Client": "Beta LLC",  "POD": "",
                 "M1 (%)": -10.0, "M2 (%)": -10.0, "M3 (%)": 0.0,
                 "M4 (%)": 0.0,  "M5 (%)": 0.0,    "M6 (%)": 0.0, "M7 (%)": 0.0},
            ])
            _dc_buf = BytesIO()
            _dc_tmpl.to_excel(_dc_buf, index=False)
            _dc_dl_col, _dc_ul_col = st.columns([1, 1])
            with _dc_dl_col:
                st.download_button(
                    "📄 Download Door Count Template",
                    _dc_buf.getvalue(),
                    file_name="DoorCount_Variation_Template.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_dc_tmpl",
                )
            with _dc_ul_col:
                _dc_upload = st.file_uploader("📂 Upload Door Count file", type=["xlsx"],
                                              key="fu_dc_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Door Count file (.xlsx)")
                if _dc_upload is not None:
                    try:
                        _dc_up_df = pd.read_excel(_dc_upload)
                        _dc_expected = ['Confirmed', 'Client', 'POD'] + meses_pct_cols
                        for _dcc in _dc_expected:
                            if _dcc not in _dc_up_df.columns:
                                _dc_up_df[_dcc] = True if _dcc == 'Confirmed' else (0.0 if '(%)' in _dcc else '')
                        _dc_up_df = _dc_up_df[_dc_expected]
                        _dc_up_df['Confirmed'] = True   # all uploaded rows confirmed
                        for _dcc in meses_pct_cols:
                            _dc_up_df[_dcc] = pd.to_numeric(_dc_up_df[_dcc], errors='coerce').fillna(0.0)
                        _dc_cli_norm = {c.lower().strip(): c for c in _dc_avail_cli if c}
                        _dc_up_df['Client'] = _dc_up_df['Client'].fillna('').astype(str).str.strip().apply(
                            lambda v: _dc_cli_norm.get(v.lower(), v) if v else ''
                        )
                        _dc_pod_norm = {p.lower().strip(): p for p in lista_pods if p}
                        _dc_up_df['POD'] = _dc_up_df['POD'].fillna('').astype(str).str.strip().apply(
                            lambda v: _dc_pod_norm.get(v.lower(), v) if v else ''
                        )
                        st.session_state.doorcount_df = _dc_up_df
                        st.success(f"✅ Loaded {len(_dc_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _dce:
                        st.error(f"❌ Could not read file: {_dce}")

            if "Confirmed" not in st.session_state.doorcount_df.columns:
                st.session_state.doorcount_df.insert(0, "Confirmed", True)
            if "POD" not in st.session_state.doorcount_df.columns:
                st.session_state.doorcount_df.insert(2, "POD", "")

            st.caption("☑️ **Confirmed** rows are applied in the cascade. Positive % = hours increase, negative % = decrease.")
            st.session_state.doorcount_df = st.data_editor(
                st.session_state.doorcount_df,
                num_rows="dynamic",
                use_container_width=True,
                key="dc_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=True, help="Only confirmed rows are applied in Step 3"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_dc_avail_cli, required=True),
                    "POD": st.column_config.SelectboxColumn("POD", options=_dc_avail_pods, default=""),
                    "M1 (%)": st.column_config.NumberColumn("M1 (%)", format="%.1f%%", help="% change for month 1"),
                    "M2 (%)": st.column_config.NumberColumn("M2 (%)", format="%.1f%%"),
                    "M3 (%)": st.column_config.NumberColumn("M3 (%)", format="%.1f%%"),
                    "M4 (%)": st.column_config.NumberColumn("M4 (%)", format="%.1f%%"),
                    "M5 (%)": st.column_config.NumberColumn("M5 (%)", format="%.1f%%"),
                    "M6 (%)": st.column_config.NumberColumn("M6 (%)", format="%.1f%%"),
                    "M7 (%)": st.column_config.NumberColumn("M7 (%)", format="%.1f%%"),
                },
            )

        if st.session_state.s2_efficiency_choice == "yes":
            t_auto, t_hist, t_red, t_door, t_mrr_growth = st.tabs([
                "⚙️ Automations", "➕ Add Hours", "➖ Reduce Hours",
                "🚪 Door Count Variation", "📈 MRR Growth Manual Adjustment"
            ])

            with t_auto:
                _auto_tab_fragment()

            with t_hist:
                _hist_tab_fragment()

            with t_red:
                _red_tab_fragment()

            with t_door:
                _doorcount_tab_fragment()

            with t_mrr_growth:
                @st.fragment
                def _mrr_growth_fragment():
                    st.markdown(
                        "**Monthly MRR Growth % per projected month.**  \n"
                        "M1 and M2 are locked (baseline / current period). "
                        "M3–M7 are pre-seeded from **MRR Projected Growth %** in Global Parameters "
                        "and can be overridden manually here for custom scenarios."
                    )
                    _mgdf = st.session_state.s2_mrr_growth_df.copy()
                    _edited_mg = st.data_editor(
                        _mgdf,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "M1 (%)": st.column_config.NumberColumn(
                                "M1 (%) — locked", format="%.2f%%", disabled=True),
                            "M2 (%)": st.column_config.NumberColumn(
                                "M2 (%) — locked", format="%.2f%%", disabled=True),
                            "M3 (%)": st.column_config.NumberColumn(
                                "M3 (%)", min_value=0.0, format="%.2f%%"),
                            "M4 (%)": st.column_config.NumberColumn(
                                "M4 (%)", min_value=0.0, format="%.2f%%"),
                            "M5 (%)": st.column_config.NumberColumn(
                                "M5 (%)", min_value=0.0, format="%.2f%%"),
                            "M6 (%)": st.column_config.NumberColumn(
                                "M6 (%)", min_value=0.0, format="%.2f%%"),
                            "M7 (%)": st.column_config.NumberColumn(
                                "M7 (%)", min_value=0.0, format="%.2f%%"),
                        },
                        key="mrr_growth_editor"
                    )
                    # Lock M1/M2 to 0 regardless of edits
                    _edited_mg.at[0, "M1 (%)"] = 0.0
                    _edited_mg.at[0, "M2 (%)"] = 0.0
                    st.session_state.s2_mrr_growth_df = _edited_mg
                    st.caption(
                        "💡 These percentages drive **Forecasted MRR Growth** in the Step 3 waterfall "
                        "and pre-populate the **⊕ New MRR** row in the Step 4 Scenario Planner."
                    )

                _mrr_growth_fragment()

            # ── Proceed gate: hide Step 3 & 4 while the user is actively
            # configuring Step 2. A "Proceed" button opens the gate; having
            # already-run cascade results also keeps the gate open.
            _s2_proc = st.session_state.get('_s2_proceed', False)
            if not _s2_proc and 'final_dashboards' not in st.session_state:
                st.divider()
                _s2p_c1, _s2p_c2 = st.columns([3, 1])
                with _s2p_c1:
                    st.info("👆 Configure efficiency initiatives above. Click **Proceed to Step 3** when ready.")
                with _s2p_c2:
                    if st.button("▶ Proceed to Step 3", type="primary", key="s2_proceed_btn", use_container_width=True):
                        st.session_state['_s2_proceed'] = True
                        st.rerun()
                st.stop()   # hides Step 3 & 4 until user clicks Proceed

        # ==========================================
    # STEP 3: RECALCULATION & DASHBOARDS
    # ==========================================
    # Expander state: open by default until cascade runs once, then collapsed.
    # We track the desired state in session state so reruns (e.g. from radio
    # change) don't force-close the expander while the user is still interacting
    # with the radio or cascade button.
    if 'final_dashboards' not in st.session_state:
        # Haven't run yet → always open
        st.session_state['_s3_exp_open'] = True
    # If session key missing (first ever load), default to open
    _s3_exp_open = st.session_state.get('_s3_exp_open', True)
    with st.expander("📊 Step 3: Generate Results", expanded=_s3_exp_open):

        # ── Pre-flight: show confirmed row counts ─────────────────────────────
        def _confirmed_count(df_s):
            if df_s.empty or "Confirmed" not in df_s.columns: return 0
            return int(df_s["Confirmed"].eq(True).sum())

        _n_auto = _confirmed_count(st.session_state.automations_df)
        _n_hist = _confirmed_count(st.session_state.historical_df)
        _n_red  = _confirmed_count(st.session_state.reductions_df)
        _total  = _n_auto + _n_hist + _n_red

        _unconf_total = (
            (len(st.session_state.automations_df) - _n_auto) +
            (len(st.session_state.historical_df)  - _n_hist) +
            (len(st.session_state.reductions_df)  - _n_red)
        )

        _parts = []
        if _n_auto: _parts.append(f"**{_n_auto}** automation(s)")
        if _n_hist: _parts.append(f"**{_n_hist}** add-hours row(s)")
        if _n_red:  _parts.append(f"**{_n_red}** reduction(s)")

        if not _parts:
            st.info("ℹ️ No confirmed inputs — cascade will run on baseline only.")
        else:
            st.success(f"✅ Will apply: {', '.join(_parts)}.")

        if _unconf_total > 0:
            st.warning(f"⚠️ {_unconf_total} unconfirmed row(s) will be **skipped**. Check ✅ on any row you want included.")

        # ── Role pair selector ────────────────────────────────────────────────────
        _s3_role_mode = st.radio(
            "📋 Role pair for calculations",
            ["🎯 Ideal (Ideal Proc / Ideal Rev)", "👥 Real (Proc Role / Rev Role)"],
            horizontal=True,
            key="s3_role_mode_radio",
            help=(
                "**Ideal** uses the standardised role assigned to each task type (Ideal Proc / Ideal Rev).\n\n"
                "**Real** uses the actual role of the employee who performed the work (Proc Role / Rev Role)."
            ),
        )
        _s3_use_real = _s3_role_mode.startswith("👥")

        if 'hs_pre_ai_results' not in st.session_state:
            _render_ie_comparison()
        _auto_cascade = st.session_state.pop('_auto_run_cascade', False)
        _s3_ov = st.empty()
        if st.button("🔄 Apply Cascade & Generate Dashboards", type="primary", use_container_width=True) or _auto_cascade:
            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 0, 5, "Initializing cascade…")
            _log_event('start', "Step 3 cascade — Apply Cascade clicked")
            import time as _time_casc
            _t_casc = _time_casc.time()

            df               = st.session_state.df_clean.copy()
            df_clients_unique = st.session_state.df_clients_unique.copy()
            # -- Initial Expected override: clients checked in the comparison use IE hours --
            df, _ie_applied = _apply_initial_expected_to_df(df, None)
            if _ie_applied:
                _ie_tot = _ie_client_totals(st.session_state.get('_ie_df'))
                _have = set(df_clients_unique['client_name'].astype(str)) if 'client_name' in df_clients_unique.columns else set()
                _add = _ie_tot[_ie_tot['client'].isin(_ie_applied) & ~_ie_tot['client'].isin(_have)]
                if not _add.empty:
                    df_clients_unique = pd.concat([df_clients_unique, pd.DataFrame({
                        'client_name': _add['client'].values, 'MRR': _add['ie_mrr'].values,
                        'Go Live': pd.NaT, 'Final Service Date': pd.NaT})], ignore_index=True)
                _log_event('info', f"Initial Expected applied to {len(_ie_applied)} client(s): {', '.join(_ie_applied)}")
            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 1, 5, "Applying data map & client assignments…")

            # ── Apply master map: overwrite POD / Sr. / Go Live / FSD from
            #    the unified lookup built across Master DB + HubSpot + reconciliation
            _build_client_master_map()   # ensure map is fresh before cascade
            _cmap_cas    = st.session_state.get('client_master_map', pd.DataFrame())
            _rid_map_cas = st.session_state.get('_rid_map', {})   # {record_id → {pod, sr, mrr, ...}}

            if not _cmap_cas.empty and 'client_name' in df.columns:
                # ── Name-keyed fallback dicts (used only when record_id is absent) ──
                _pod_lkp = dict(zip(_cmap_cas['client_key'], _cmap_cas['pod']))
                _sr_lkp  = dict(zip(_cmap_cas['client_key'], _cmap_cas['sr_accountant']))
                _gl_lkp  = dict(zip(_cmap_cas['client_key'], _cmap_cas['go_live']))
                _fsd_lkp = dict(zip(_cmap_cas['client_key'], _cmap_cas['fsd']))
                _mrr_lkp = dict(zip(_cmap_cas['client_key'], _cmap_cas['mrr']))

                # ── Record_id-keyed dicts (primary — HubSpot ID wins) ──
                _pod_rid_d  = {r: d['pod']           for r, d in _rid_map_cas.items()}
                _sr_rid_d   = {r: d['sr_accountant'] for r, d in _rid_map_cas.items()}
                _gl_rid_d   = {r: d['go_live']       for r, d in _rid_map_cas.items()}
                _fsd_rid_d  = {r: d['fsd']           for r, d in _rid_map_cas.items()}
                _mrr_rid_d  = {r: d['mrr']           for r, d in _rid_map_cas.items()}

                # ── Build resolved series: record_id first, name fallback ──────────
                _df_key = df['client_name'].astype(str).str.lower().str.strip()
                if 'record_id' in df.columns and _rid_map_cas:
                    _df_rid_cas   = _clean_record_id(df['record_id'])
                    _pod_from_map  = _df_rid_cas.map(_pod_rid_d).fillna(_df_key.map(_pod_lkp))
                    _sr_from_map   = _df_rid_cas.map(_sr_rid_d).fillna(_df_key.map(_sr_lkp))
                    _gl_from_map   = _df_rid_cas.map(_gl_rid_d).fillna(_df_key.map(_gl_lkp))
                    _fsd_from_map  = _df_rid_cas.map(_fsd_rid_d).fillna(_df_key.map(_fsd_lkp))
                    _mrr_from_map  = _df_rid_cas.map(_mrr_rid_d).fillna(_df_key.map(_mrr_lkp))
                else:
                    _pod_from_map  = _df_key.map(_pod_lkp)
                    _sr_from_map   = _df_key.map(_sr_lkp)
                    _gl_from_map   = _df_key.map(_gl_lkp)
                    _fsd_from_map  = _df_key.map(_fsd_lkp)
                    _mrr_from_map  = _df_key.map(_mrr_lkp)

                # ── Apply fields ──────────────────────────────────────────────────
                df['POD'] = _pod_from_map.fillna(df.get('POD', 'No POD'))
                df['POD'] = df['POD'].fillna('No POD').astype(str).str.strip()
                df['POD'] = df['POD'].where(~df['POD'].str.lower().isin({'nan','none',''}), 'No POD')
                df['POD'] = df['POD'].apply(_canon_pod)

                if 'Sr. Accountant' not in df.columns:
                    df['Sr. Accountant'] = ''
                _sr_empty = df['Sr. Accountant'].astype(str).str.strip().str.lower().isin({'','nan','none','pending'})
                df.loc[_sr_empty, 'Sr. Accountant'] = _sr_from_map[_sr_empty]

                _gl_has_map  = _gl_from_map.notna()
                _fsd_has_map = _fsd_from_map.notna()
                df.loc[_gl_has_map,  'Go Live']            = pd.to_datetime(_gl_from_map[_gl_has_map],   errors='coerce')
                df.loc[_fsd_has_map, 'Final Service Date'] = pd.to_datetime(_fsd_from_map[_fsd_has_map], errors='coerce')
                if 'MRR' in df.columns:
                    _mrr_has_map = _mrr_from_map.notna() & (_mrr_from_map > 0)
                    df.loc[_mrr_has_map, 'MRR'] = _mrr_from_map[_mrr_has_map]

                st.session_state['df_vol_export'] = df.copy()

                # ── Sync df_clients_unique (record_id first, name fallback) ───────
                if not df_clients_unique.empty and 'client_name' in df_clients_unique.columns:
                    _duc_key = df_clients_unique['client_name'].astype(str).str.lower().str.strip()
                    _duc_rid_cas = (_clean_record_id(df_clients_unique['record_id'])
                                   if 'record_id' in df_clients_unique.columns else
                                   pd.Series('', index=df_clients_unique.index))
                    for _col_tgt, _rid_d, _name_d in [
                        ('Go Live',            _gl_rid_d,  _gl_lkp),
                        ('Final Service Date',  _fsd_rid_d, _fsd_lkp),
                        ('MRR',                _mrr_rid_d, _mrr_lkp),
                    ]:
                        if _col_tgt not in df_clients_unique.columns:
                            continue
                        _mapped = _duc_rid_cas.map(_rid_d).fillna(_duc_key.map(_name_d))
                        _has    = _mapped.notna()
                        if _col_tgt == 'MRR':
                            _has = _has & (_mapped > 0)
                        df_clients_unique.loc[_has, _col_tgt] = _mapped[_has]
            dict_hrs_per_fte  = st.session_state.calc_data['dict_hrs_per_fte']
            dict_workable_days = st.session_state.calc_data['dict_workable_days']

            # Resolve role mode BEFORE the main loop.
            # Use _s3_use_real (set directly from the radio widget return value
            # at render time) — this is authoritative and avoids any session-state
            # read ambiguity inside the button callback.
            _s3_use_real_cas = _s3_use_real

            summary_data_auto = []
            monthly_prod_hrs  = {i: 0.0 for i in range(7)}
            monthly_util_hrs  = {i: 0.0 for i in range(7)}
            monthly_abs_hrs   = {i: 0.0 for i in range(7)}
            monthly_att_hrs   = {i: 0.0 for i in range(7)}
            # Per-POD productive hours: {pod_name: {month_idx: prod_hrs}}
            _pod_prod_hrs_m   = {}

            # 1. RECALCULATE WITH AUTOMATIONS
            # ── Base month for demand-side day scaling (same reference as baseline) ─
            _bm_s2      = pd.Timestamp((today.replace(day=1) - relativedelta(months=1)).date())
            _bm_e2      = pd.Timestamp((_bm_s2 + relativedelta(months=1) - relativedelta(days=1)).date())
            _base_nd_s2 = max(1, int(np.busday_count(
                _bm_s2.strftime('%Y-%m-%d'),
                (_bm_e2 + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            )))

            # ── Pre-compute month params ──────────────────────────────────────
            _month_params = []
            for _mi, _ms in enumerate(meses_proyeccion):
                _md  = today + relativedelta(months=_month_offsets[_mi])
                _sm  = pd.Timestamp(_md.replace(day=1).date())
                _em  = pd.Timestamp((_sm + relativedelta(months=1) - relativedelta(days=1)).date())
                # Actual network days (demand side — always real Mon-Fri count)
                _actual_nd = int(np.busday_count(_sm.strftime('%Y-%m-%d'),
                                                 (_em + pd.Timedelta(days=1)).strftime('%Y-%m-%d')))
                # Capacity days (FTE denominator — may be fixed by user)
                _nd  = fixed_days if calc_mode == "Fixed days per month" else _actual_nd
                # Day-scale: each projection month normalised against the base month.
                #   Fixed mode  → fixed_days / base    (projections all use fixed_days)
                #   Network mode → actual / base       (projections use real Mon-Fri count)
                _dscale = (fixed_days / _base_nd_s2) if calc_mode == "Fixed days per month" else (_actual_nd / _base_nd_s2)
                _month_params.append((_mi, _ms, _sm, _em, _nd, _actual_nd, _dscale))

            # ── Vectorised active_pct and learning_mult for all rows × months ─
            _gl_raw  = df['Go Live'].values
            _fsd_raw = df['Final Service Date'].values
            _n_rows  = len(df)
            _apct_m  = {}   # month_idx → np.array(n_rows)
            _lc_m    = {}   # month_idx → np.array(n_rows)

            for _mi, _ms, _sm, _em, _nd, _actual_nd, _dscale in _month_params:
                # pd fillna/clip avoids NPY_ITER_REFS_OK error with object datetime arrays
                _gl_s  = pd.to_datetime(pd.Series(_gl_raw),  errors='coerce').fillna(_sm).clip(lower=_sm, upper=_em)
                _fsd_s = pd.to_datetime(pd.Series(_fsd_raw), errors='coerce').fillna(_em).clip(lower=_sm, upper=_em)
                _dias  = np.busday_count(
                    _gl_s.values.astype('datetime64[D]'),
                    (_fsd_s + pd.Timedelta(days=1)).values.astype('datetime64[D]')
                )
                # Use actual network days (not fixed_days) so active_pct matches baseline
                _apct_m[_mi] = np.clip(np.maximum(_dias.astype(float), 0) / _actual_nd, 0.0, 1.0) if _actual_nd > 0 else np.zeros(_n_rows)
                # Explicitly zero out clients whose FSD fell BEFORE this month's start.
                # The clip(lower=_sm) above would otherwise assign ~1/21 of a month to churned clients.
                _fsd_raw_s = pd.to_datetime(pd.Series(_fsd_raw), errors='coerce')
                _fully_churned = _fsd_raw_s.notna() & (_fsd_raw_s < _sm)
                if _fully_churned.any():
                    _apct_m[_mi] = np.where(_fully_churned.values, 0.0, _apct_m[_mi])

                _has_gl = pd.notna(pd.Series(_gl_raw)).values
                _gl_ts  = pd.DatetimeIndex(pd.to_datetime(pd.Series(_gl_raw), errors='coerce').fillna(_sm))
                _mdiff  = np.where(_has_gl,
                                   (_sm.year  - _gl_ts.year.values)  * 12 +
                                   (_sm.month - _gl_ts.month.values),
                                   999).astype(int)
                _ap     = _apct_m[_mi]
                _sm0    = _lc_short_m0(_gl_raw)
                _lc_m[_mi] = np.select(
                    [~_has_gl | (_ap == 0),
                     (_mdiff == 0) & _has_gl & (_ap > 0),
                     (_mdiff == 1) & _has_gl & (_ap > 0) & ~_sm0,
                     (_mdiff == 1) & _has_gl & (_ap > 0) & _sm0,
                     (_mdiff == 2) & _has_gl & (_ap > 0) & ~_sm0,
                     (_mdiff == 2) & _has_gl & (_ap > 0) & _sm0,
                     (_mdiff == 3) & _has_gl & (_ap > 0) & _sm0],
                    [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02],
                    default=1.0
                )

            # ── Pre-compute automation efficiencies per (client, task, pod, pms) ─
            _autos_raw = st.session_state.automations_df
            _autos_src = _autos_raw[_autos_raw.get("Confirmed", pd.Series(True, index=_autos_raw.index)) == True].copy() if not _autos_raw.empty else _autos_raw
            _auto_cache = {}   # (client, task, pod, pms) → list[6] of (vp, vr, ap, ar)

            def _auto_matches_all(v):
                return pd.isna(v) or str(v).strip() in ('', 'All')

            if not _autos_src.empty:
                _uniq_pairs = (
                    df.assign(_task=df['type'].astype(str) + ' - ' + df['subtype'].astype(str))
                      .assign(_pod=df.get('POD', pd.Series('', index=df.index)).fillna('').astype(str).str.strip())
                      .assign(_pms=df.get('PMS', pd.Series('', index=df.index)).fillna('').astype(str).str.strip())
                      [['client_name', '_task', '_pod', '_pms']].drop_duplicates()
                )
                for _, _up in _uniq_pairs.iterrows():
                    _ck   = str(_up['client_name']).strip()
                    _tk   = str(_up['_task']).strip()
                    _pk   = str(_up['_pod']).strip()
                    _pmsk = str(_up['_pms']).strip()
                    _mc   = (_autos_src["Client"].apply(_auto_matches_all)) | (_autos_src["Client"] == _ck)
                    _mt   = (_autos_src["Task (Type - Subtype)"].apply(_auto_matches_all)) | (_autos_src["Task (Type - Subtype)"] == _tk)
                    _mpod = (_autos_src["POD"].apply(_auto_matches_all)) | (_autos_src["POD"] == _pk)   if "POD" in _autos_src.columns else pd.Series(True, index=_autos_src.index)
                    _mpms = (_autos_src["PMS"].apply(_auto_matches_all)) | (_autos_src["PMS"] == _pmsk) if "PMS" in _autos_src.columns else pd.Series(True, index=_autos_src.index)
                    _ap_rows = _autos_src[_mc & _mt & _mpod & _mpms]
                    _effs = []
                    for _mi2 in range(7):
                        _evp = _evr = _eap = _ear = 0.0
                        if not _ap_rows.empty:
                            _mc2 = f"M{_mi2+1} (%)"
                            for _, _au in _ap_rows.iterrows():
                                _v = pd.to_numeric(_au.get(_mc2, 0), errors='coerce')
                                if pd.isna(_v): _v = 0.0
                                _v /= 100.0
                                _af = str(_au.get("Affects", ""))
                                _ia = _af == "All (Vol + AHT)"
                                if "Vol Proc" in _af or _ia: _evp += _v
                                if "Vol Rev"  in _af or _ia: _evr += _v
                                if "AHT Proc" in _af or _ia: _eap += _v
                                if "AHT Rev"  in _af or _ia: _ear += _v
                        _effs.append((min(1.0,_evp), min(1.0,_evr), min(1.0,_eap), min(1.0,_ear)))
                    _auto_cache[(_ck, _tk, _pk, _pmsk)] = _effs

            # Historical role-mode maps: used to reassign Manager+ Ideal Proc/Rev
            # (no defined owner) to the base role that most often did that task.
            _hist_proc_map, _hist_rev_map = _build_historical_role_mode_maps(df)

            # ── Main loop: rows (outer) × months (inner) ─────────────────────
            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 2, 5, "Running cascade & computing FTEs…")
            for _ri, (index, row) in enumerate(df.iterrows()):
                _ck    = str(row.get('client_name', '')).strip()
                _tk    = str(row.get('type', '')) + ' - ' + str(row.get('subtype', ''))
                _pk    = str(row.get('POD', '')).strip()
                _pmsk  = str(row.get('PMS', '')).strip()
                _effs  = _auto_cache.get((_ck, _tk, _pk, _pmsk), [(0.0,0.0,0.0,0.0)]*7)

                if _s3_use_real_cas:
                    _ideal_p = str(row.get('Proc Role', '')).strip()
                    _ideal_r = str(row.get('Rev Role',  '')).strip()
                    # Fall back to Ideal Proc/Rev when real roles are blank/invalid
                    if _ideal_p in ['nan', 'None', '']:
                        _ideal_p = str(row.get('Ideal Proc', row.get('Proc Role', 'Accountant I'))).strip()
                    if _ideal_r in ['nan', 'None', '']:
                        _ideal_r = str(row.get('Ideal Rev', row.get('Rev Role', 'Sr. Accountant'))).strip()
                    if _ideal_p in ['nan', 'None', '']: _ideal_p = 'Accountant I'
                    if _ideal_r in ['nan', 'None', '']: _ideal_r = 'Sr. Accountant'
                    # Above-Sr. roles load as Sr. Accountant; any other unlisted role loads as its ideal role (Sr. if none)
                    _tk_real = (str(row.get('type', '')).strip(), str(row.get('subtype', '')).strip())
                    _ideal_p = _reassign_manager_role(_ideal_p, None, _tk_real, ideal=row.get('Ideal Proc'))
                    _ideal_r = _reassign_manager_role(_ideal_r, None, _tk_real, ideal=row.get('Ideal Rev'))
                else:
                    _ideal_p = str(row.get('Ideal Proc', row.get('Proc Role', 'Accountant I'))).strip()
                    _ideal_r = str(row.get('Ideal Rev',  row.get('Rev Role',  'Sr. Accountant'))).strip()
                    if _ideal_p in ['nan','None','']: _ideal_p = str(row.get('Proc Role','Accountant I')).strip()
                    if _ideal_r in ['nan','None','']: _ideal_r = str(row.get('Rev Role','Sr. Accountant')).strip()
                    # Ideal mode only: Manager+ has no place in the required-role
                    # model — reassign its hours to the role that should actually
                    # do the task (historically, for this Process/Sub-process).
                    _task_key = (str(row.get('type', '')).strip(), str(row.get('subtype', '')).strip())
                    _ideal_p = _reassign_manager_role(_ideal_p, _hist_proc_map, _task_key)
                    _ideal_r = _reassign_manager_role(_ideal_r, _hist_rev_map, _task_key)

                _util_p = utilization_map.get(_ideal_p, util_acc1)
                _util_r = utilization_map.get(_ideal_r, util_sr)
                _ptix   = float(row.get('Closed tickets with Proc time', 0) or 0)
                _rtix   = float(row.get('Closed tickets with rev time',  0) or 0)
                _paht   = float(row.get('>>> FINAL Capacity Proc AHT',   0) or 0)
                _raht   = float(row.get('>>> FINAL Capacity Rev AHT',    0) or 0)
                _pod_raw = row.get('POD', '')
                _pod    = str(_pod_raw if pd.notna(_pod_raw) else '').strip()
                if _pod.lower() in ('nan', 'none', ''): _pod = 'No POD'
                _cli    = str(row.get('client_name', 'Unknown')).strip()

                for _mi, _ms, _sm, _em, _nd, _actual_nd, _dscale in _month_params:
                    _apct = float(_apct_m[_mi][_ri])
                    _lc   = float(_lc_m[_mi][_ri])
                    _evp, _evr, _eap, _ear = _effs[_mi]

                    # Apply day_scale so post-auto hours match the baseline when no automations exist
                    _bp = (_ptix * _apct * (1 - _evp) * _paht * (1 - _eap) * _lc * _dscale) / 60
                    _br = (_rtix * _apct * (1 - _evr) * _raht * (1 - _ear) * _lc * _dscale) / 60

                    _tp = _bp + _bp*(1-_util_p) + _bp*absenteeism + _bp*attrition
                    _tr = _br + _br*(1-_util_r) + _br*absenteeism + _br*attrition

                    summary_data_auto.append({'POD': _pod, 'Client': _cli, 'Required Role': _ideal_p, f"M{_mi+1} ({_ms}) - Post-Auto Hours": _tp})
                    summary_data_auto.append({'POD': _pod, 'Client': _cli, 'Required Role': _ideal_r, f"M{_mi+1} ({_ms}) - Post-Auto Hours": _tr})

                    monthly_prod_hrs[_mi] += (_bp + _br)
                    monthly_util_hrs[_mi] += _bp*(1-_util_p) + _br*(1-_util_r)
                    monthly_abs_hrs[_mi]  += (_bp + _br) * absenteeism
                    monthly_att_hrs[_mi]  += (_bp + _br) * attrition
                    # Accumulate per-POD productive hours for POD-level waterfall
                    if _pod not in _pod_prod_hrs_m:
                        _pod_prod_hrs_m[_pod] = {j: 0.0 for j in range(7)}
                    _pod_prod_hrs_m[_pod][_mi] += (_bp + _br)

            df_sum_auto    = pd.DataFrame(summary_data_auto)
            cols_auto      = [c for c in df_sum_auto.columns if " - Post-Auto Hours" in c]
            df_resumen_auto = df_sum_auto.groupby(['POD', 'Client', 'Required Role'])[cols_auto].sum().reset_index()

            # Store per-POD productive hours so the POD waterfall can use them
            # (includes both baseline and AI clients; covers AI-only PODs where
            #  df_resumen_base has no 'Productive Hours' entries)
            st.session_state.calc_data['pod_prod_hrs'] = _pod_prod_hrs_m

            # 2. MERGE BASE AND AUTOMATED
            # Normalize POD in both frames before merging so NaN/'nan' → 'No POD' consistently
            def _norm_pod_col(df_arg):
                if 'POD' in df_arg.columns:
                    df_arg = df_arg.copy()
                    df_arg['POD'] = (
                        df_arg['POD'].fillna('No POD').astype(str).str.strip()
                        .where(lambda s: ~s.str.lower().isin({'nan','none',''}), 'No POD')
                        .apply(_canon_pod)
                    )
                return df_arg

            # Re-use the same flag (already set from radio widget at render time)
            _s3_use_real_cas = _s3_use_real
            _rb_base_key = 'df_resumen_base_real' if _s3_use_real_cas else 'df_resumen_base_ideal'
            _rb_normed  = _norm_pod_col(st.session_state.calc_data.get(_rb_base_key,
                                        st.session_state.calc_data['df_resumen_base']))
            _ra_normed  = _norm_pod_col(df_resumen_auto)

            # ── Re-assign POD in df_resumen_base using master map ──────────────
            # Step 1 builds df_resumen_base from Master DB which may have blank/No POD.
            # The cascade (Step 3) now enriches df with HubSpot PODs, so df_resumen_auto
            # has the correct PODs. Without this fix, the outer merge creates split rows:
            #   "No POD" row (base hours, c_final=0 → filtered) vs
            #   "POD 1"  row (auto hours, no base) — losing all baseline hours per POD.
            _pod_lkp_rb = st.session_state.get('_pod_map', {})
            if _pod_lkp_rb and 'Client' in _rb_normed.columns:
                _rb_cli_key  = _rb_normed['Client'].astype(str).str.lower().str.strip()
                _rb_map_pod  = _rb_cli_key.map(_pod_lkp_rb)
                # Only override where master map has a real POD assignment
                _rb_override = _rb_map_pod.notna() & (_rb_map_pod != 'No POD')
                if _rb_override.any():
                    _rb_normed = _rb_normed.copy()
                    _rb_normed.loc[_rb_override, 'POD'] = _rb_map_pod[_rb_override]
                    # Re-aggregate: rows that share (POD, Client, Role) after reassignment
                    # must be summed so hours aren't duplicated
                    _rb_num_cols = [c for c in _rb_normed.columns
                                    if c not in ('POD', 'Client', 'Required Role')]
                    _rb_normed = (_rb_normed
                                  .groupby(['POD', 'Client', 'Required Role'], as_index=False)
                                  [_rb_num_cols].sum())
                    # Persist updated POD assignments back so future cascade runs start clean
                    st.session_state.calc_data['df_resumen_base'] = _rb_normed.copy()
                    st.session_state.calc_data[_rb_base_key]      = _rb_normed.copy()

            df_resumen = pd.merge(
                _rb_normed,
                _ra_normed,
                on=['POD', 'Client', 'Required Role'],
                how='outer'
            ).fillna(0.0)

            df_resumen['Monthly_Cost'] = df_resumen['Required Role'].map(cost_map).fillna(0.0)

            # Map Record ID + Sr. Accountant — record_id is the SOLE key (HubSpot
            # ID is the source of truth, per business rule). `df` already carries
            # record_id-resolved Sr. Accountant values from the srs sheet (see
            # _load_volume_aht) — use those directly instead of re-deriving from
            # _rid_map/_sr_map (Master DB only, which can lag behind what the srs
            # sheet actually resolved for that HubSpot ID).
            _rid_to_sr   = {}
            _name_to_rid = {}
            if 'client_name' in df.columns and 'record_id' in df.columns:
                _sr_src = df.dropna(subset=['client_name']).copy()
                _sr_src['_key_lower'] = _sr_src['client_name'].astype(str).str.lower().str.strip()
                _sr_src['_rid_clean'] = _clean_record_id(_sr_src['record_id'])
                _sr_src = _sr_src[_sr_src['_rid_clean'] != '']
                if 'Sr. Accountant' in _sr_src.columns:
                    def _first_valid(s):
                        for v in s:
                            if str(v).strip() not in ('', 'nan', 'None'):
                                return v
                        return None
                    _rid_to_sr = (_sr_src.groupby('_rid_clean')['Sr. Accountant']
                                  .agg(_first_valid).dropna().to_dict())
                _name_to_rid = _sr_src.groupby('_key_lower')['_rid_clean'].first().to_dict()

            # Fallback for clients with NO volume rows at all (still Onboarding,
            # or newly added in HubSpot before any ticket data exists) — df has
            # nothing for them, but HubSpot already knows their record_id. Only
            # fills gaps; never overrides a record_id already resolved above.
            _hs_for_rid = st.session_state.get('hs_parsed')
            if (_hs_for_rid is not None and hasattr(_hs_for_rid, 'empty') and not _hs_for_rid.empty
                    and 'client_name' in _hs_for_rid.columns and 'record_id' in _hs_for_rid.columns):
                _hs_name_key = _hs_for_rid['client_name'].astype(str).str.lower().str.strip()
                _hs_rid_clean = _clean_record_id(_hs_for_rid['record_id'])
                for _k_hs, _r_hs in zip(_hs_name_key, _hs_rid_clean):
                    if _r_hs:
                        _name_to_rid.setdefault(_k_hs, _r_hs)

            # Fallback for record_ids not covered above — clients with no (or
            # only AI-synthesized) volume rows have no 'Sr. Accountant' value
            # to derive from, but the srs sheet still knows who owns them.
            # Only fills gaps; never overrides a value already resolved above.
            for _rid_k, _email_k in _get_srs_rid_email_map().items():
                _rid_to_sr.setdefault(_rid_k, _email_k)

            _cli_key_lower = df_resumen['Client'].astype(str).str.lower().str.strip()
            df_resumen['Record ID']      = _cli_key_lower.map(_name_to_rid).fillna('')
            df_resumen['Sr. Accountant'] = df_resumen['Record ID'].map(_rid_to_sr).fillna('Pending')

            _dbg_n_rows      = len(df_resumen)
            _dbg_n_rid_blank = int((df_resumen['Record ID'] == '').sum())
            _dbg_n_pending   = int((df_resumen['Sr. Accountant'] == 'Pending').sum())
            _dbg_pending_cli = sorted(df_resumen.loc[df_resumen['Sr. Accountant'] == 'Pending', 'Client'].unique().tolist())[:10]
            _log_event('info',
                f"df_resumen Record ID/Sr. Accountant resolved: {_dbg_n_rows} rows · "
                f"blank Record ID: {_dbg_n_rid_blank} · Pending Sr.: {_dbg_n_pending} "
                f"(srs map size: {len(_get_srs_rid_email_map())}) "
                f"· sample Pending clients: {_dbg_pending_cli}")

            for i, mes_str in enumerate(meses_proyeccion):
                df_resumen[f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"] = 0.0
                df_resumen[f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"] = 0.0

            # ── Validate Add/Reduce Hours client names before applying ──────────
            _cas_cli_valid = set(df_resumen['Client'].dropna().unique())
            def _warn_skipped(adj_df, label):
                if adj_df.empty or 'Client' not in adj_df.columns:
                    return
                _conf = adj_df[adj_df.get('Confirmed', pd.Series(True, index=adj_df.index)) == True] if 'Confirmed' in adj_df.columns else adj_df
                _bad  = [str(v) for v in _conf['Client'].dropna().unique()
                         if str(v).strip() and str(v).strip() not in _cas_cli_valid]
                if _bad:
                    st.warning(
                        f"⚠️ **{label}**: {len(_bad)} nombre(s) de cliente no coinciden con la cascada "
                        f"y serán ignorados: {', '.join(f'`{n}`' for n in _bad[:5])}"
                        + (" y más..." if len(_bad) > 5 else "") +
                        " — ve al tab correspondiente y usa **Auto-corregir** para resolverlo."
                    )
            _warn_skipped(st.session_state.historical_df, "Add Hours")
            _warn_skipped(st.session_state.reductions_df, "Reduce Hours")

            # 3. APPLY (+) HISTORICAL ADJUSTMENTS
            _hist_raw = st.session_state.historical_df
            _hist_confirmed = _hist_raw[_hist_raw.get("Confirmed", pd.Series(True, index=_hist_raw.index)) == True] if not _hist_raw.empty else _hist_raw
            for _, r in _hist_confirmed.iterrows():
                c_name, rol = r.get("Client"), r.get("Required Role")
                if pd.notna(c_name) and pd.notna(rol):
                    mask = (df_resumen["Client"] == c_name) & (df_resumen["Required Role"] == rol)
                    if not mask.any():
                        _h_pod = str(r.get("POD", "") or "").strip()
                        if not _h_pod or _h_pod.lower() in ('nan', 'none', ''):
                            _h_pod = "Manual/Historical"
                        new_row = {"POD": _h_pod, "Client": c_name, "Required Role": rol, "Monthly_Cost": cost_map.get(rol, 0)}
                        for col in df_resumen.columns:
                            if col not in new_row: new_row[col] = 0.0
                        df_resumen = pd.concat([df_resumen, pd.DataFrame([new_row])], ignore_index=True)
                        mask = (df_resumen["Client"] == c_name) & (df_resumen["Required Role"] == rol)

                    for i, mes_str in enumerate(meses_proyeccion):
                        val = pd.to_numeric(r.get(f"M{i+1} (Hrs)", 0), errors='coerce')
                        if pd.notna(val) and val > 0:
                            df_resumen.loc[mask, f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"] += val

            # 3b. APPLY DOOR COUNT VARIATION
            # Each confirmed row specifies a % change per month for a client.
            # The percentage scales that client's Post-Auto Hours for the chosen months,
            # AND scales that client's MRR by the same % (more doors = more billing).
            # Positive = more doors (more hours + more MRR), negative = fewer doors (less hours + less MRR).
            _dc_raw = st.session_state.get('doorcount_df', pd.DataFrame())
            _dc_mrr_mult = {}  # {(client_name_lower, month_idx): multiplier}  → also used by MRR aggregations downstream
            if not _dc_raw.empty:
                _dc_conf = _dc_raw[_dc_raw.get('Confirmed', pd.Series(True, index=_dc_raw.index)) == True]
                for _, _dcr in _dc_conf.iterrows():
                    _dc_cli = str(_dcr.get('Client', '') or '').strip()
                    if not _dc_cli or _dc_cli.lower() in ('nan', 'none', ''):
                        continue
                    _dc_mask = df_resumen['Client'] == _dc_cli
                    _dc_cli_key = _dc_cli.lower()
                    for _dci, _dcms in enumerate(meses_proyeccion):
                        _dc_pct = pd.to_numeric(_dcr.get(f"M{_dci+1} (%)", 0), errors='coerce') or 0.0
                        if _dc_pct == 0.0:
                            continue
                        _dc_post_col = f"M{_dci+1} ({_dcms}) - Post-Auto Hours"
                        _dc_adj_col  = (
                            f"M{_dci+1} ({_dcms}) - Adjustments (+) Hrs"
                            if _dc_pct > 0
                            else f"M{_dci+1} ({_dcms}) - Adjustments (-) Hrs"
                        )
                        if _dc_post_col in df_resumen.columns and _dc_mask.any():
                            _dc_delta = df_resumen.loc[_dc_mask, _dc_post_col] * (abs(_dc_pct) / 100.0)
                            df_resumen.loc[_dc_mask, _dc_adj_col] += _dc_delta.values
                        # Store MRR multiplier for this (client, month) — applied to MRR aggregations later
                        _dc_mrr_mult[(_dc_cli_key, _dci)] = 1.0 + (_dc_pct / 100.0)
            # Publish the multiplier map for use by MRR aggregation points (waterfall, df_client_mrr, etc.)
            st.session_state['_dc_mrr_mult'] = _dc_mrr_mult
            # _mrr_sum_with_dc() is defined at module level so all scopes (cascade,
            # dashboard rendering, export builders) can read the multiplier from session_state.

            # 4. APPLY (-) REDUCTION ADJUSTMENTS  (POD-hierarchy)
            _red_raw = st.session_state.reductions_df
            _red_confirmed = _red_raw[_red_raw.get("Confirmed", pd.Series(True, index=_red_raw.index)) == True] if not _red_raw.empty else _red_raw

            def _blank(v):
                return pd.isna(v) or str(v).strip() in ('', 'nan', 'None', 'All')

            for _, r in _red_confirmed.iterrows():
                _pod_v  = r.get("POD", "")
                _cli_v  = r.get("Client", "")
                _rol_v  = r.get("Required Role", "")
                has_pod = not _blank(_pod_v)
                has_cli = not _blank(_cli_v)
                has_rol = not _blank(_rol_v)

                for i, mes_str in enumerate(meses_proyeccion):
                    val = pd.to_numeric(r.get(f"M{i+1} (Hrs)", 0), errors='coerce')
                    if pd.isna(val) or val <= 0:
                        continue
                    col_post = f"M{i+1} ({mes_str}) - Post-Auto Hours"
                    col_minus = f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"

                    # Build base mask
                    _m_pod = (df_resumen['POD'].astype(str).str.strip() == str(_pod_v).strip()) if has_pod else pd.Series(True, index=df_resumen.index)
                    _m_cli = (df_resumen['Client'] == str(_cli_v).strip()) if has_cli else pd.Series(True, index=df_resumen.index)
                    _m_rol = (df_resumen['Required Role'] == str(_rol_v).strip()) if has_rol else pd.Series(True, index=df_resumen.index)
                    mask = _m_pod & _m_cli & _m_rol

                    if has_cli and has_rol:
                        # Exact match — apply directly
                        df_resumen.loc[mask, col_minus] += val
                    else:
                        # Prorate by each row's share of total hours in the target group
                        tot = df_resumen.loc[mask, col_post].sum()
                        if tot > 0:
                            df_resumen.loc[mask, col_minus] += val * (df_resumen.loc[mask, col_post] / tot)

            # 5. BUILD FINAL CASCADE & SAVINGS ($)
            columnas_ordenadas = ['POD', 'Sr. Accountant', 'Client', 'Required Role']

            # Automation savings are only real if the user actually configured automations.
            # Without automations, small differences between Step-1 Base Hours and cascade
            # Post-Auto Hours (caused by master-map date updates changing active_pct) would
            # produce phantom "savings". Gate on: efficiency was enabled AND the automations
            # table has at least one confirmed entry.
            _autos_df_check = st.session_state.get('s2_automations', pd.DataFrame())
            _has_real_autos = (
                st.session_state.get('s2_efficiency_choice') == 'yes'
                and not _autos_df_check.empty
                and (
                    _autos_df_check.get('Confirmed', pd.Series(dtype=bool)).any()
                    if 'Confirmed' in _autos_df_check.columns
                    else len(_autos_df_check) > 0
                )
            )

            for i, mes_str in enumerate(meses_proyeccion):
                c_base      = f"M{i+1} ({mes_str}) - Base Hours"
                c_post      = f"M{i+1} ({mes_str}) - Post-Auto Hours"
                c_save_hrs  = f"M{i+1} ({mes_str}) - Auto Saving (Hrs)"
                c_save_usd  = f"M{i+1} ({mes_str}) - Auto Saving ($)"
                c_plus      = f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"
                c_minus     = f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"
                c_final     = f"M{i+1} ({mes_str}) - Final Hours"
                c_fte       = f"M{i+1} ({mes_str}) - Final FTEs"

                # Only compute real automation savings when automations are actually configured;
                # otherwise keep it zero to avoid phantom values from date-update drift.
                if _has_real_autos:
                    df_resumen[c_save_hrs] = np.maximum(0, df_resumen[c_base] - df_resumen[c_post])
                else:
                    df_resumen[c_save_hrs] = 0.0

                hrs_fte = dict_hrs_per_fte[i]
                df_resumen[c_save_usd] = (
                    (df_resumen[c_save_hrs] / hrs_fte * df_resumen['Monthly_Cost']).round(2)
                    if hrs_fte > 0 else 0.0
                )

                df_resumen[c_minus] = np.minimum(df_resumen[c_minus], df_resumen[c_post] + df_resumen[c_plus])
                df_resumen[c_final] = df_resumen[c_post] + df_resumen[c_plus] - df_resumen[c_minus]
                # GA II work GA2_DAILY_HOURS h/day -> fewer hours per FTE than every other role
                _hrs_fte_role = np.where(df_resumen['Required Role'] == GA2_ROLE, hrs_fte * GA2_DAILY_HOURS / 7.5, hrs_fte)
                df_resumen[c_fte]   = (df_resumen[c_final] / _hrs_fte_role).round(4) if hrs_fte > 0 else 0.0

                for col in [c_base, c_save_hrs, c_post, c_plus, c_minus, c_final]:
                    df_resumen[col] = df_resumen[col].round(2)

                columnas_ordenadas.extend([c_base, c_save_hrs, c_save_usd, c_post, c_plus, c_minus, c_final, c_fte])

            df_resumen = df_resumen[columnas_ordenadas]
            cols_check  = [c for c in df_resumen.columns if "Final Hours" in c]
            df_resumen  = df_resumen.loc[(df_resumen[cols_check] > 0.01).any(axis=1)]

            # 5b. BASELINE AUDIT TABLE — all per-row calculated fields
            # Build bidirectional lookup from HC report:
            #   _n2email : full_name_lower → email
            #   _e2name  : email_lower     → full_name   (for display when processor IS an email)
            _hc_snap = st.session_state.get('hc_data')
            _n2email = {}
            _e2name  = {}
            if _hc_snap:
                _hc_det_snap = _hc_snap.get('detail', pd.DataFrame())
                if not _hc_det_snap.empty:
                    for _, _hr in _hc_det_snap.iterrows():
                        _fn = str(_hr.get('Full name', '')).strip()
                        _em = str(_hr.get('Work Email', '')).strip()
                        if _fn and _em and _em.lower() not in ('nan', 'none', ''):
                            _n2email[_fn.lower()]  = _em
                            _e2name[_em.lower()]   = _fn

            _audit_rows = []
            _hrs_fte_m1 = dict_hrs_per_fte.get(0, 1)
            _wdays_m1   = dict_workable_days.get(0, 21)
            _m1_start   = pd.Timestamp((today + relativedelta(months=0)).replace(day=1).date())
            _m1_end     = pd.Timestamp((_m1_start + relativedelta(months=1) - relativedelta(days=1)).date())

            # Case-insensitive column lookup — master DB may use any casing
            _ci_col = {c.strip().lower(): c for c in df.columns}

            def _get_ci(row, col_lower, default=''):
                actual = _ci_col.get(col_lower)
                if actual is None:
                    return default
                v = row.get(actual, default)
                return default if (v is None or (isinstance(v, float) and pd.isna(v))) else v

            for _idx, _row in df.iterrows():
                _cli   = str(_row.get('client_name', 'Unknown')).strip()
                _pod_r = _row.get('POD', '')
                _pod   = str(_pod_r if pd.notna(_pod_r) else '').strip()
                if _pod.lower() in ('nan', 'none', ''): _pod = 'No POD'
                _sr    = str(_row.get('Sr. Accountant', '')).strip()
                _mrr   = float(_row.get('MRR', 0) or 0)
                _gl    = _row['Go Live']
                _fsd   = _row['Final Service Date']

                if _s3_use_real_cas:
                    _ip = str(_row.get('Proc Role', 'Accountant I')).strip()
                    _ir = str(_row.get('Rev Role',  'Sr. Accountant')).strip()
                    if _ip in ['nan','None','']: _ip = 'Accountant I'
                    if _ir in ['nan','None','']: _ir = 'Sr. Accountant'
                else:
                    _ip = str(_row.get('Ideal Proc', _row.get('Proc Role', 'Accountant I'))).strip()
                    _ir = str(_row.get('Ideal Rev',  _row.get('Rev Role',  'Sr. Accountant'))).strip()
                    if _ip in ['nan','None','']: _ip = str(_row.get('Proc Role','Accountant I')).strip()
                    if _ir in ['nan','None','']: _ir = str(_row.get('Rev Role','Sr. Accountant')).strip()

                _ptix = float(_row.get('Closed tickets with Proc time', 0) or 0)
                _rtix = float(_row.get('Closed tickets with rev time',  0) or 0)
                _paht = float(_row.get('>>> FINAL Capacity Proc AHT', 0) or 0)
                _raht = float(_row.get('>>> FINAL Capacity Rev AHT',  0) or 0)

                _as = _m1_start if pd.isna(_gl) else max(_m1_start, _gl)
                _ae = _m1_end   if pd.isna(_fsd) else min(_m1_end, _fsd)
                if _as <= _ae:
                    _da = np.busday_count(_as.strftime('%Y-%m-%d'), (_ae + pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
                    _apct = max(0.0, min(1.0, _da / _wdays_m1)) if _wdays_m1 > 0 else 0.0
                else:
                    _apct = 0.0

                _lc = 1.0
                if pd.notna(_gl) and _apct > 0:
                    _md = (_m1_start.year - _gl.year) * 12 + (_m1_start.month - _gl.month)
                    _gl_eom_c = (_gl + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).date()
                    _wd_m0_c  = int(np.busday_count(str(_gl.date()), str(_gl_eom_c)))
                    _sm0_c    = _wd_m0_c < 15
                    if   _md == 0: _lc = 1.17
                    elif _md == 1: _lc = 1.17 if _sm0_c else 1.03
                    elif _md == 2: _lc = 1.03 if _sm0_c else 1.02
                    elif _md == 3: _lc = 1.02 if _sm0_c else 1.0

                _bp = (_ptix * _apct * _paht * _lc) / 60
                _br = (_rtix * _apct * _raht * _lc) / 60
                _up = utilization_map.get(_ip, util_acc1)
                _ur = utilization_map.get(_ir, util_sr)
                _tp = _bp + (_bp * (1 - _up)) + (_bp * absenteeism) + (_bp * attrition)
                _tr = _br + (_br * (1 - _ur)) + (_br * absenteeism) + (_br * attrition)

                # Resolve processor / reviewer names and emails.
                # The Master DB 'processor' / 'reviewer' columns may contain either:
                #   (a) an email address directly  → maria.tamayo@proper.ai
                #   (b) a full name                → Maria Tamayo
                # Detect by presence of '@' and handle both cases.
                _proc_raw  = str(_get_ci(_row, 'processor')).strip()
                _rev_raw   = str(_get_ci(_row, 'reviewer')).strip()
                if _proc_raw.lower() in ('nan', 'none'): _proc_raw = ''
                if _rev_raw.lower()  in ('nan', 'none'): _rev_raw  = ''

                if '@' in _proc_raw:                      # field already is an email
                    _proc_email = _proc_raw.lower()
                    _proc_name  = _e2name.get(_proc_email, _proc_raw)
                else:                                     # field is a name
                    _proc_name  = _proc_raw
                    _proc_email = str(_get_ci(_row, 'processor email')).strip()
                    if not _proc_email or _proc_email.lower() in ('nan', 'none'):
                        _proc_email = _n2email.get(_proc_name.lower(), '')

                if '@' in _rev_raw:
                    _rev_email = _rev_raw.lower()
                    _rev_name  = _e2name.get(_rev_email, _rev_raw)
                else:
                    _rev_name  = _rev_raw
                    _rev_email = str(_get_ci(_row, 'reviewer email')).strip()
                    if not _rev_email or _rev_email.lower() in ('nan', 'none'):
                        _rev_email = _n2email.get(_rev_name.lower(), '')

                _audit_rid = _clean_record_id(pd.Series([_row.get('record_id', '')])).iloc[0]
                _audit_rows.append({
                    'POD':                          _pod,
                    'Sr. Accountant':               _sr,
                    'Client':                       _cli,
                    'Record ID':                    _audit_rid,
                    'Process':                      str(_row.get('type',    '')).strip(),
                    'Sub-process':                  str(_row.get('subtype', '')).strip(),
                    'Processor':                    _proc_name,
                    'Processor Email':              _proc_email,
                    'Processor Role':               _ip,
                    'Reviewer':                     _rev_name,
                    'Reviewer Email':               _rev_email,
                    'Reviewer Role':                _ir,
                    'Closed Tix (Proc)':            round(_ptix, 0),
                    'AHT Proc (min)':               round(_paht, 2),
                    'Closed Tix (Rev)':             round(_rtix, 0),
                    'AHT Rev (min)':                round(_raht, 2),
                    'MRR ($)':                      round(_mrr, 2),
                    'Res Doors':                    _row.get('Res doors', ''),
                    'Res Prop':                     _row.get('Res Prop', ''),
                    'Comm Doors':                   _row.get('Commercial Doors', ''),
                    'Comm Properties':              _row.get('Commercial Properties', ''),
                    'SQFT':                         _row.get('SQFT Commercial', ''),
                    'Corp Books':                   _row.get('Corp Books', ''),
                    'Vol Variation %':              _get_ci(_row, 'volume variation %', ''),
                    'PMS':                          str(_row.get('PMS', '')).strip(),
                    'Go Live':                      str(_gl)[:10] if pd.notna(_gl) else '',
                    'Final Service Date':           str(_fsd)[:10] if pd.notna(_fsd) else '',
                    'Active % (M1)':                round(_apct * 100, 1),
                    'Learning Curve (M1)':          round(_lc, 2),
                    'Prod Hrs Proc (M1)':           round(_bp, 2),
                    'Prod Hrs Rev (M1)':            round(_br, 2),
                    'Total Hrs Proc w/ Shrinkage':  round(_tp, 2),
                    'Total Hrs Rev w/ Shrinkage':   round(_tr, 2),
                    'Total Hrs (M1)':               round(_tp + _tr, 2),
                    'FTEs (M1)':                    round((_tp + _tr) / _hrs_fte_m1, 4) if _hrs_fte_m1 > 0 else 0,
                    'Util Rate Proc':               round(_up * 100, 1),
                    'Util Rate Rev':                round(_ur * 100, 1),
                    'Absenteeism Rate':             round(absenteeism * 100, 1),
                    'Attrition Rate':               round(attrition * 100, 1),
                    'Working Days (M1)':            _wdays_m1,
                })

            df_baseline_audit = pd.DataFrame(_audit_rows)

            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 3, 5, "Building dashboards…")
            # 6. SUMMARY BY POD
            todas_cols     = [c for c in df_resumen.columns if "M" in c]
            df_pod_roles   = df_resumen.groupby(['POD', 'Required Role'])[todas_cols].sum().reset_index()
            df_pod_totales = df_resumen.groupby(['POD'])[todas_cols].sum().reset_index()
            df_pod_totales['Required Role'] = '>>> POD TOTAL'
            df_pod_final   = (
                pd.concat([df_pod_roles, df_pod_totales], ignore_index=True)
                .sort_values(by=['POD', 'Required Role'])
                .reset_index(drop=True)
            )

            # 7. EXECUTIVE GENERAL DASHBOARD
            resumen_ejecutivo        = []
            _pod_churn_store         = {}   # {mes_str: {pod_name: churn_hrs (required)}}
            _pod_churn_prod_store    = {}   # {mes_str: {pod_name: churn_hrs (productive)}}
            _pod_new_hrs_store       = {}   # {mes_str: {pod_name: new_client_hrs (required)}}
            _pod_new_prod_hrs_store  = {}   # {mes_str: {pod_name: new_client_hrs (productive)}}
            _pod_new_mrr_store       = {}   # {mes_str: {pod_name: new_mrr}}
            _pod_churn_mrr_store     = {}   # {mes_str: {pod_name: churn_mrr}}

            # Build client→POD mapping once (for per-POD MRR look-ups)
            _cli_pod_map = {}
            if 'Client' in df_resumen.columns and 'POD' in df_resumen.columns:
                _tmp_cpod = df_resumen.dropna(subset=['Client']).groupby('Client')['POD'].first()
                _cli_pod_map = {str(k).strip().lower(): str(v) for k, v in _tmp_cpod.items()}

            for i, mes_str in enumerate(meses_proyeccion):
                c_base      = f"M{i+1} ({mes_str}) - Base Hours"
                c_prod      = f"M{i+1} ({mes_str}) - Productive Hours"
                c_post      = f"M{i+1} ({mes_str}) - Post-Auto Hours"
                c_save_hrs  = f"M{i+1} ({mes_str}) - Auto Saving (Hrs)"
                c_save_usd  = f"M{i+1} ({mes_str}) - Auto Saving ($)"
                c_plus      = f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"
                c_minus     = f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"
                c_final     = f"M{i+1} ({mes_str}) - Final Hours"
                c_fte       = f"M{i+1} ({mes_str}) - Final FTEs"

                tot_base      = df_resumen[c_base].sum()     if c_base     in df_resumen.columns else 0
                tot_save_hrs  = df_resumen[c_save_hrs].sum() if c_save_hrs in df_resumen.columns else 0
                tot_save_usd  = df_resumen[c_save_usd].sum() if c_save_usd in df_resumen.columns else 0
                tot_plus      = df_resumen[c_plus].sum()     if c_plus     in df_resumen.columns else 0
                tot_minus     = df_resumen[c_minus].sum()    if c_minus    in df_resumen.columns else 0
                tot_final     = df_resumen[c_final].sum()    if c_final    in df_resumen.columns else 0
                tot_fte       = df_resumen[c_fte].sum()      if c_fte      in df_resumen.columns else 0

                fte_acc1 = df_resumen[df_resumen['Required Role'] == 'Accountant I'][c_fte].sum()
                fte_acc2 = df_resumen[df_resumen['Required Role'] == 'Accountant II'][c_fte].sum()
                fte_gen  = df_resumen[df_resumen['Required Role'] == 'General Accountant'][c_fte].sum()
                fte_ga2  = df_resumen[df_resumen['Required Role'] == GA2_ROLE][c_fte].sum()
                fte_sr   = df_resumen[df_resumen['Required Role'] == 'Sr. Accountant'][c_fte].sum()

                mes_date = today + relativedelta(months=_month_offsets[i])
                start_m  = pd.Timestamp(mes_date.replace(day=1).date())
                end_m    = pd.Timestamp((start_m + relativedelta(months=1) - relativedelta(days=1)).date())

                mask_active_mrr = (
                    (df_clients_unique['Go Live'] <= end_m)   | df_clients_unique['Go Live'].isna()
                ) & (
                    (df_clients_unique['Final Service Date'] >= start_m) | df_clients_unique['Final Service Date'].isna()
                )
                # Apply door count variation MRR multiplier (positive % => more MRR, negative % => less MRR)
                total_mrr = _mrr_sum_with_dc(df_clients_unique, mask_active_mrr, i)

                mask_churn  = (df_clients_unique['Final Service Date'] >= start_m) & (df_clients_unique['Final Service Date'] <= end_m)
                churn_count = mask_churn.sum()
                churn_mrr   = _mrr_sum_with_dc(df_clients_unique, mask_churn, i)

                # Hours from churning clients (base hours for clients leaving this month)
                _churn_names = set(
                    df_clients_unique.loc[mask_churn, 'client_name']
                    .astype(str).str.strip().str.lower()
                )
                _churn_row_mask = (
                    df_resumen['Client'].astype(str).str.strip().str.lower().isin(_churn_names)
                ) if _churn_names else pd.Series(False, index=df_resumen.index)
                # Use c_final so AI-predicted churning clients (c_base=0) are counted correctly
                churn_hrs_val = (
                    df_resumen.loc[_churn_row_mask, c_final].sum()
                    if c_final in df_resumen.columns and _churn_names else 0.0
                )
                churn_prod_hrs_val = (
                    df_resumen.loc[_churn_row_mask, c_post].sum()
                    if c_post in df_resumen.columns and _churn_names else 0.0
                )

                # Per-POD churn hours for the Capacity Overview POD tabs
                _pod_churn_mes      = {}
                _pod_churn_prod_mes = {}
                if _churn_names and 'POD' in df_resumen.columns:
                    for _pn in df_resumen['POD'].dropna().astype(str).unique():
                        _pmask = _churn_row_mask & (df_resumen['POD'].astype(str) == _pn)
                        _pod_churn_mes[_pn]      = float(df_resumen.loc[_pmask, c_final].sum()) if c_final in df_resumen.columns else 0.0
                        _pod_churn_prod_mes[_pn] = float(df_resumen.loc[_pmask, c_post].sum())  if c_post  in df_resumen.columns else 0.0
                _pod_churn_store[mes_str]      = _pod_churn_mes
                _pod_churn_prod_store[mes_str] = _pod_churn_prod_mes

                mask_new     = (df_clients_unique['Go Live'] >= start_m) & (df_clients_unique['Go Live'] <= end_m)
                new_count    = mask_new.sum()
                new_mrr      = _mrr_sum_with_dc(df_clients_unique, mask_new, i)

                # Hours from new clients going live this month
                # Use c_final (not c_base) so AI-predicted clients are included.
                # AI clients only exist in df_resumen_auto → c_base = 0 after outer merge,
                # but c_final = c_post + adjustments is correctly non-zero.
                _new_names = set(
                    df_clients_unique.loc[mask_new, 'client_name']
                    .astype(str).str.strip().str.lower()
                )
                _new_row_mask = (
                    df_resumen['Client'].astype(str).str.strip().str.lower().isin(_new_names)
                ) if _new_names else pd.Series(False, index=df_resumen.index)
                new_hrs_val = float(
                    df_resumen.loc[_new_row_mask, c_final].sum()
                ) if c_final in df_resumen.columns else 0.0
                new_prod_hrs_val = float(
                    df_resumen.loc[_new_row_mask, c_post].sum()
                ) if c_post in df_resumen.columns else 0.0

                # Per-POD new hours, new MRR, churn MRR
                _all_pods = (df_resumen['POD'].dropna().astype(str).unique().tolist()
                             if 'POD' in df_resumen.columns else [])
                _pod_new_mes, _pod_new_prod_mes, _pod_new_mrr_mes, _pod_churn_mrr_mes = {}, {}, {}, {}
                for _pn in _all_pods:
                    _pod_mask = df_resumen['POD'].astype(str) == _pn
                    _pod_new_mes[_pn] = float(
                        df_resumen.loc[_new_row_mask & _pod_mask, c_final].sum()
                    ) if c_final in df_resumen.columns else 0.0
                    _pod_new_prod_mes[_pn] = float(
                        df_resumen.loc[_new_row_mask & _pod_mask, c_post].sum()
                    ) if c_post in df_resumen.columns else 0.0
                    _pn_new_cli   = {k for k, v in _cli_pod_map.items() if v == _pn} & _new_names
                    _pn_churn_cli = {k for k, v in _cli_pod_map.items() if v == _pn} & _churn_names
                    _pod_new_mrr_mes[_pn] = _mrr_sum_with_dc(
                        df_clients_unique,
                        mask_new & df_clients_unique['client_name']
                            .astype(str).str.strip().str.lower().isin(_pn_new_cli),
                        i,
                    )
                    _pod_churn_mrr_mes[_pn] = _mrr_sum_with_dc(
                        df_clients_unique,
                        mask_churn & df_clients_unique['client_name']
                            .astype(str).str.strip().str.lower().isin(_pn_churn_cli),
                        i,
                    )
                _pod_new_hrs_store[mes_str]      = _pod_new_mes
                _pod_new_prod_hrs_store[mes_str] = _pod_new_prod_mes
                _pod_new_mrr_store[mes_str]      = _pod_new_mrr_mes
                _pod_churn_mrr_store[mes_str]    = _pod_churn_mrr_mes

                prod_hrs        = monthly_prod_hrs[i]
                u_hrs, a_hrs, att_hrs = monthly_util_hrs[i], monthly_abs_hrs[i], monthly_att_hrs[i]
                shrinkage_total = u_hrs + a_hrs + att_hrs

                resumen_ejecutivo.append({
                    "Projected Month":                   mes_str,
                    "Total MRR ($)":                     round(total_mrr, 2),
                    "Working Days (Used)":               dict_workable_days[i],
                    "1. Productive Hours (Pure Base)":   round(prod_hrs, 2),
                    "2. Total Shrinkage (Hrs)":          round(shrinkage_total, 2),
                    "3. Total Hours (Pre-Auto)":         round(tot_base, 2),
                    "4. Automation Saving (Hrs)":        round(tot_save_hrs, 2),
                    "4.1 Cost Saving ($)":               round(tot_save_usd, 2),
                    "5. Manual Adjustments (+) Hrs":     round(tot_plus, 2),
                    "6. Manual Adjustments (-) Hrs":     round(tot_minus, 2),
                    "7. Total Required Hours (Final)":   round(tot_final, 2),
                    "Total FTEs":                        round(tot_fte, 2),
                    "FTEs Accountant I":                 round(fte_acc1, 2),
                    "FTEs Accountant II":                round(fte_acc2, 2),
                    "FTEs General Acc.":                 round(fte_gen, 2),
                    "FTEs General Accountant II":        round(fte_ga2, 2),
                    "FTEs Sr. Accountant":               round(fte_sr, 2),
                    "New MRR ($)":                       round(new_mrr, 2),
                    "New Clients (Go Live)":             new_count,
                    "New Clients Hours":                 round(new_hrs_val, 2),
                    "New Clients Prod Hours":            round(new_prod_hrs_val, 2),
                    "Lost MRR (Churn) ($)":              round(churn_mrr, 2),
                    "Clients Ending (#)":                churn_count,
                    "Confirmed Churn (Hrs)":             round(churn_hrs_val, 2),
                    "Confirmed Churn Prod Hrs":          round(churn_prod_hrs_val, 2),
                })

            df_resumen_general = pd.DataFrame(resumen_ejecutivo)

            st.session_state.final_dashboards = {
                'general':    df_resumen_general,
                'pod':        df_pod_final,
                'cliente':    df_resumen,
                'baseline':   df_baseline_audit,
                'pod_churn':          _pod_churn_store,         # {mes_str: {pod_name: churn_hrs (required)}}
                'pod_churn_prod':     _pod_churn_prod_store,    # {mes_str: {pod_name: churn_hrs (productive)}}
                'pod_new_hrs':        _pod_new_hrs_store,       # {mes_str: {pod_name: new_client_hrs (required)}}
                'pod_new_prod_hrs':   _pod_new_prod_hrs_store,  # {mes_str: {pod_name: new_client_hrs (productive)}}
                'pod_new_mrr':        _pod_new_mrr_store,       # {mes_str: {pod_name: new_mrr}}
                'pod_churn_mrr': _pod_churn_mrr_store, # {mes_str: {pod_name: churn_mrr}}
            }
            # ── Tag the role mode used for this cascade run ───────────────────────
            _mode_tag = 'real' if _s3_use_real_cas else 'ideal'
            st.session_state['_cascade_role_mode'] = _mode_tag
            st.session_state[f'final_dashboards_{_mode_tag}'] = st.session_state.final_dashboards
            # Stamp the app version that computed this cascade — dashboards/exports
            # warn if the running code has since changed but Step 3 wasn't re-run
            # (session_state persists across script reruns, so stale results can
            # silently survive a code update otherwise).
            st.session_state['_cascade_app_version'] = APP_VERSION

            # ── Build Client MRR per month table ──────────────────────────────────
            _duc_mrr = st.session_state.get('df_clients_unique', pd.DataFrame()).copy()
            if not _duc_mrr.empty and 'client_name' in _duc_mrr.columns:
                # Join POD from df_resumen (POD→Client map, deduplicated).
                # Drop any existing POD column first to avoid pandas creating
                # POD_x / POD_y conflicts that make _crow.get('POD') return ''.
                # Build POD map: prefer df (same client_name key, no rename needed),
                # fall back to df_resumen. Use normalized join key to avoid
                # case/whitespace mismatches causing NaN PODs.
                _duc_mrr = _duc_mrr.drop(columns=[c for c in ['POD'] if c in _duc_mrr.columns])
                if 'POD' in df.columns and 'client_name' in df.columns:
                    _cli_pod_map_mrr = df[['client_name', 'POD']].drop_duplicates('client_name')
                elif 'POD' in df_resumen.columns and 'Client' in df_resumen.columns:
                    _cli_pod_map_mrr = (df_resumen[['POD', 'Client']].drop_duplicates()
                                        .rename(columns={'Client': 'client_name'}))
                else:
                    _cli_pod_map_mrr = pd.DataFrame(columns=['client_name', 'POD'])
                if not _cli_pod_map_mrr.empty:
                    _cli_pod_map_mrr = _cli_pod_map_mrr.copy()
                    _cli_pod_map_mrr['_jk'] = _cli_pod_map_mrr['client_name'].astype(str).str.strip().str.lower()
                    _duc_mrr['_jk'] = _duc_mrr['client_name'].astype(str).str.strip().str.lower()
                    _duc_mrr = _duc_mrr.merge(_cli_pod_map_mrr[['_jk', 'POD']], on='_jk', how='left').drop(columns=['_jk'])
                # Record ID (HubSpot ID), keyed by client_name — record_id is the
                # sole source of truth. Sourced from the row-level volume data
                # first; HubSpot (hs_parsed) fills the gap for clients with no
                # volume rows yet (still Onboarding, or newly added in HubSpot).
                _cli_rid_map_mrr = {}
                if 'client_name' in df.columns and 'record_id' in df.columns:
                    _rid_src_mrr = df.dropna(subset=['client_name']).copy()
                    _rid_src_mrr['_key_lower'] = _rid_src_mrr['client_name'].astype(str).str.lower().str.strip()
                    _rid_src_mrr['_rid_clean'] = _clean_record_id(_rid_src_mrr['record_id'])
                    _rid_src_mrr = _rid_src_mrr[_rid_src_mrr['_rid_clean'] != '']
                    _cli_rid_map_mrr = _rid_src_mrr.groupby('_key_lower')['_rid_clean'].first().to_dict()
                _hs_for_mrr_rid = st.session_state.get('hs_parsed')
                if (_hs_for_mrr_rid is not None and hasattr(_hs_for_mrr_rid, 'empty') and not _hs_for_mrr_rid.empty
                        and 'client_name' in _hs_for_mrr_rid.columns and 'record_id' in _hs_for_mrr_rid.columns):
                    _hs_key_mrr = _hs_for_mrr_rid['client_name'].astype(str).str.lower().str.strip()
                    _hs_rid_mrr = _clean_record_id(_hs_for_mrr_rid['record_id'])
                    for _k_hm, _r_hm in zip(_hs_key_mrr, _hs_rid_mrr):
                        if _r_hm:
                            _cli_rid_map_mrr.setdefault(_k_hm, _r_hm)

                _cli_mrr_rows = []
                for _, _crow in _duc_mrr.iterrows():
                    _cm_name = str(_crow.get('client_name', '')).strip()
                    _cm_mrr  = float(_crow.get('MRR', 0) or 0)
                    _cm_gl   = pd.to_datetime(_crow.get('Go Live'), errors='coerce')
                    _cm_fsd  = pd.to_datetime(_crow.get('Final Service Date'), errors='coerce')
                    _cm_pod  = str(_crow.get('POD', '')).strip()
                    _cm_key  = _cm_name.lower()
                    _cm_rid  = _cli_rid_map_mrr.get(_cm_key, '')
                    _mrr_row = {'Client': _cm_name, 'Record ID': _cm_rid, 'POD': _cm_pod, 'MRR (Base)': _cm_mrr}
                    for _moi, _msi in enumerate(meses_proyeccion):
                        _mdi  = today + relativedelta(months=_month_offsets[_moi])
                        _smi  = pd.Timestamp(_mdi.replace(day=1).date())
                        _emi  = pd.Timestamp((_smi + relativedelta(months=1) - relativedelta(days=1)).date())
                        _active = (
                            (pd.isna(_cm_gl)  or _cm_gl  <= _emi) and
                            (pd.isna(_cm_fsd) or _cm_fsd >= _smi)
                        )
                        # Apply door count variation multiplier to MRR per month (defaults to 1.0)
                        _cm_mult = _dc_mrr_mult.get((_cm_key, _moi), 1.0) if _dc_mrr_mult else 1.0
                        _mrr_row[_msi] = round(_cm_mrr * _cm_mult, 2) if _active else 0.0
                    _cli_mrr_rows.append(_mrr_row)
                df_client_mrr = pd.DataFrame(_cli_mrr_rows)
                _cmrr_sort = [c for c in ['POD', 'Client'] if c in df_client_mrr.columns]
                df_client_mrr = df_client_mrr.sort_values(_cmrr_sort).reset_index(drop=True)
            else:
                df_client_mrr = pd.DataFrame()
            st.session_state.final_dashboards['client_mrr'] = df_client_mrr

            # ── Save filter context for view-level rendering ──────────────────────
            # Always read from session state so this works even in pipeline flow
            # where the uploaded-file block (and its local variables) never ran.
            _cas_pods    = st.session_state.get('_filt_pods',    selected_pods)
            _cas_srs     = st.session_state.get('_filt_srs',     selected_srs)
            _cas_clients = st.session_state.get('_filt_clients', selected_clients_final)

            st.session_state['_dash_sel_pods']    = list(_cas_pods)
            st.session_state['_dash_sel_srs']     = list(_cas_srs)
            st.session_state['_dash_sel_clients'] = list(_cas_clients)

            # Compute dashboard view level from applied filters
            _n_sc = len(_cas_clients)
            # Sr. filter takes priority — client list auto-populates from Sr. selection
            if _cas_srs and not _cas_pods:
                _dlvl = 'sr'
            elif len(_cas_pods) == 1 and not _cas_srs:
                _dlvl = 'pod'
            elif len(_cas_pods) > 1 and not _cas_srs:
                _dlvl = 'multi_pod'
            elif _n_sc == 1 and not _cas_srs and not _cas_pods:
                _dlvl = 'client'
            elif _n_sc > 1 and not _cas_srs and not _cas_pods:
                _aff_pods = df[df['client_name'].isin(_cas_clients)]['POD'].dropna().unique().tolist() if 'POD' in df.columns else []
                _dlvl = 'multi_pod' if len(_aff_pods) > 1 else ('pod' if len(_aff_pods) == 1 else 'overall')
            else:
                _dlvl = 'overall'
            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 4, 5, "Adjusting display sizes…")
            st.session_state['_dash_level'] = _dlvl
            # ── Size adjustment: compute optimal heights for key tables ──────────
            _fd_cli_sz   = st.session_state.get('final_dashboards', {}).get('cliente', pd.DataFrame())
            _fd_pod_sz   = st.session_state.get('final_dashboards', {}).get('pod',     pd.DataFrame())
            _fd_sr_sz    = st.session_state.get('final_dashboards', {}).get('pod_sr',  pd.DataFrame())
            _fd_gral_sz  = st.session_state.get('final_dashboards', {}).get('general', pd.DataFrame())
            st.session_state['_df_heights'] = {
                'cliente':  _df_height(len(_fd_cli_sz)),
                'pod':      _df_height(len(_fd_pod_sz)),
                'pod_sr':   _df_height(len(_fd_sr_sz)),
                'general':  _df_height(len(_fd_gral_sz)),
            }
            _loading_overlay(_s3_ov, "Step 3 · Generating Dashboards", "🔄", 5, 5, "Done!")
            st.session_state['_s3_calc_done'] = True
            # Bump version so waterfall cache knows to rebuild
            st.session_state['_fd_version'] = st.session_state.get('_fd_version', 0) + 1
            # Collapse Step 3 after cascade completes so dashboards come into view
            st.session_state['_s3_exp_open'] = False

        # ── Post-calculation: show Continue button when Step 3 just finished ──────
        if st.session_state.pop('_s3_calc_done', False):
            _s3_ov.empty()
            _inject_scroll_reset()

    # ==========================================
    # RENDER DASHBOARDS IF AVAILABLE
    # ==========================================
    if "final_dashboards" in st.session_state:
        # ── Warn if these dashboards were computed by an OLDER app version ──────
        # session_state persists across script reruns, so a code update alone
        # does NOT refresh already-computed results — Step 3 must be re-run.
        _cascade_ver = st.session_state.get('_cascade_app_version')
        if _cascade_ver and _cascade_ver != APP_VERSION:
            st.warning(
                f"⚠️ These dashboards were computed with app **{_cascade_ver}**, but the "
                f"app is now **{APP_VERSION}**. Click **Generate Baseline** (Step 1) then "
                f"re-run **Step 3** before exporting — otherwise you'll be exporting stale "
                f"results that don't include the latest fixes."
            )
        # ── Always recompute table heights from current data ──────────────────────
        _fd_now = st.session_state['final_dashboards']
        st.session_state['_df_heights'] = {
            'cliente':    _df_height(len(_fd_now.get('cliente',   pd.DataFrame()))),
            'pod':        _df_height(len(_fd_now.get('pod',        pd.DataFrame()))),
            'pod_sr':     _df_height(len(_fd_now.get('pod_sr',     pd.DataFrame()))),
            'general':    _df_height(len(_fd_now.get('general',    pd.DataFrame()))),
            'client_mrr': _df_height(len(_fd_now.get('client_mrr', pd.DataFrame()))),
        }

        # ── Auto-compute Sr. Ratios so export always has data (no tab visit needed) ──
        _sr_auto_hc   = _ensure_am_ga_maps(st.session_state.get('hc_data', None))
        _sr_auto_cd   = st.session_state.get('calc_data', {})
        _sr_auto_wday = _sr_auto_cd.get('dict_workable_days', {})
        if _sr_auto_hc and _sr_auto_wday:
            _SR_OPS_FIXED_MONTHLY_A = 35.0
            _SR_OPS_VAR_PER_DR_A    = 1.5
            _SR_HRS_PER_DAY_A       = 7.5   # 8h shift minus 30 min break
            _SR_OPS_BASE_DAYS_A     = 20
            _THRESHOLD_PCT_A        = 7.0
            _DR_MIN_A, _DR_MAX_A    = 7, 9
            _CLI_MIN_A, _CLI_MAX_A  = 3, 5
            # Use currently selected month in the Sr. Ratios tab (default M1)
            _sr_auto_mi      = st.session_state.get('_sr_ratios_month', None)
            _sr_auto_opts    = [f"M{i+1} — {m}" for i, m in enumerate(meses_proyeccion)]
            _sr_auto_mi_idx  = _sr_auto_opts.index(_sr_auto_mi) if _sr_auto_mi in _sr_auto_opts else 0
            _sr_auto_net_days = _sr_auto_wday.get(_sr_auto_mi_idx, 20)
            _df_ca    = st.session_state.get('df_clean', pd.DataFrame())
            _srs_rd_a = st.session_state.get('_srs_ratios_data', {})
            # ── Client count: srs sheet (authoritative) or df_clean FSD fallback ──
            if _srs_rd_a.get('cli_cnt_by_email'):
                _sr_auto_cli_cnt = dict(_srs_rd_a['cli_cnt_by_email'])
            else:
                _sr_auto_cli_cnt = {}
                if 'Sr. Accountant' in _df_ca.columns and 'client_name' in _df_ca.columns:
                    _n2e_a = {str(_n).lower().strip(): str(_d.get('email', '')).lower().strip()
                              for _n, _d in (_sr_auto_hc.get('by_sr', {}) or {}).items()
                              if str(_d.get('email', '')).strip()}
                    _today_sr  = pd.Timestamp.today().normalize()
                    _fsd_ca    = pd.to_datetime(_df_ca.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                    _active_ca = _df_ca[_fsd_ca.isna() | (_fsd_ca >= _today_sr)]
                    _active_ca = _active_ca[_active_ca['Sr. Accountant'].astype(str).str.strip().ne('')]
                    _sr_col_a  = _active_ca['Sr. Accountant'].astype(str).str.lower().str.strip()
                    _norm_a    = _sr_col_a.apply(lambda v: _n2e_a.get(v, v) if '@' not in v else v)
                    _sr_auto_cli_cnt = _active_ca.groupby(_norm_a)['client_name'].nunique().to_dict()
            # ── Apply share weights to hours (shared-client math, zero-div safe) ──
            _sw_rid_a  = _srs_rd_a.get('share_weight_rid',  {})
            _sw_name_a = _srs_rd_a.get('share_weight_name', {})
            _df_ca_w = _df_ca.copy()
            if (_sw_rid_a or _sw_name_a) and not _df_ca_w.empty:
                _rid_s_a  = (_df_ca_w['record_id'].astype(str).str.strip()
                             if 'record_id' in _df_ca_w.columns
                             else pd.Series('', index=_df_ca_w.index))
                _name_s_a = (_df_ca_w['client_name'].astype(str).str.lower().str.strip()
                             if 'client_name' in _df_ca_w.columns
                             else pd.Series('', index=_df_ca_w.index))
                _w_vals_a = [_sw_rid_a.get(r) or _sw_name_a.get(n) or 1.0
                             for r, n in zip(_rid_s_a, _name_s_a)]
                _df_ca_w['_w'] = _w_vals_a
                for _hcol_a in ['Capacity Processing Hours', 'Capacity reviewing hours']:
                    if _hcol_a in _df_ca_w.columns:
                        _df_ca_w[_hcol_a] = (
                            pd.to_numeric(_df_ca_w[_hcol_a], errors='coerce').fillna(0.0)
                            * _df_ca_w['_w']
                        )
            # Productive hrs per Sr. (weighted)
            _sr_auto_prod_hrs = {}
            if ('processor' in _df_ca_w.columns and 'Capacity Processing Hours' in _df_ca_w.columns
                    and 'reviewer' in _df_ca_w.columns and 'Capacity reviewing hours' in _df_ca_w.columns):
                _pm = _df_ca_w.groupby(_df_ca_w['processor'].astype(str).str.lower().str.strip())['Capacity Processing Hours'].sum().to_dict()
                _rm = _df_ca_w.groupby(_df_ca_w['reviewer'].astype(str).str.lower().str.strip())['Capacity reviewing hours'].sum().to_dict()
                for _ema in set(_pm) | set(_rm):
                    _sr_auto_prod_hrs[_ema] = float(_pm.get(_ema, 0.0)) + float(_rm.get(_ema, 0.0))
            # MEC & Other hrs per Sr. (weighted)
            _sr_auto_mec, _sr_auto_other = {}, {}
            _need_a = ['Ideal Proc', 'Ideal Rev', 'Capacity Processing Hours', 'Capacity reviewing hours', 'type', 'Sr. Accountant']
            if not _df_ca_w.empty and all(c in _df_ca_w.columns for c in _need_a):
                _sk   = _df_ca_w['Sr. Accountant'].astype(str).str.lower().str.strip()
                _ipa  = _df_ca_w['Ideal Proc'].astype(str).str.strip()
                _ira  = _df_ca_w['Ideal Rev'].astype(str).str.strip()
                _tya  = _df_ca_w['type'].astype(str).str.strip().str.upper()
                _pha  = pd.to_numeric(_df_ca_w['Capacity Processing Hours'], errors='coerce').fillna(0.0)
                _rha  = pd.to_numeric(_df_ca_w['Capacity reviewing hours'],  errors='coerce').fillna(0.0)
                _cpa  = pd.concat([
                    pd.DataFrame({'_sr': _sk[_ipa == 'Sr. Accountant'], '_ty': _tya[_ipa == 'Sr. Accountant'], '_h': _pha[_ipa == 'Sr. Accountant']}),
                    pd.DataFrame({'_sr': _sk[_ira == 'Sr. Accountant'], '_ty': _tya[_ira == 'Sr. Accountant'], '_h': _rha[_ira == 'Sr. Accountant']}),
                ], ignore_index=True)
                if not _cpa.empty:
                    _piva = _cpa.groupby(['_sr', '_ty'])['_h'].sum().unstack(fill_value=0.0)
                    _sr_auto_mec   = _piva.get('MEC',   pd.Series(dtype=float)).to_dict()
                    _sr_auto_other = _piva.get('OTHER', pd.Series(dtype=float)).to_dict()
            # "With clients" filter: AM/GA only included if their email appears in srs map
            _srs_rid_map_a = st.session_state.get('_srs_rid_email_map', {}) or {}
            _with_clients_emails_a = _get_srs_emails_with_clients()
            _person_extras_a = _build_person_client_extras(_srs_rid_map_a)
            # Client count fallback for AM/GA emails not in cli_cnt_by_email
            _all_role_cli_a = dict(_sr_auto_cli_cnt)
            for _hid, _em in _srs_rid_map_a.items():
                _ek = str(_em).strip().lower()
                if _ek and '@' in _ek and _ek not in _all_role_cli_a:
                    _all_role_cli_a[_ek] = sum(
                        1 for _h2, _e2 in _srs_rid_map_a.items()
                        if str(_e2).strip().lower() == _ek
                    )
            def _ast(p):
                if p > _THRESHOLD_PCT_A:   return '🟢 Available'
                if p >= -_THRESHOLD_PCT_A: return '✅ On Track'
                return '🔴 Potential Burnout'
            _role_sources_a = [
                ('Sr. Accountant',         _sr_auto_hc.get('by_sr_email', {}) or {}, True),
                ('Principal Accountant',   _sr_auto_hc.get('by_principal_acct_email', {}) or {}, True),
                ('Accounting Manager',     _sr_auto_hc.get('by_acctmgr_email', {}) or {}, True),
                ('Sr. Accounting Manager', _sr_auto_hc.get('by_sracctmgr_email', {}) or {}, True),
                ('General Accountant',     _sr_auto_hc.get('by_ga_email', {}) or {}, False),
            ]
            _sr_auto_rows = []
            for _role_lbl_a, _src_map_a, _apply_ops_a in _role_sources_a:
                for _sea, _sia in _src_map_a.items():
                    _eml_n = str(_sea).strip().lower()
                    if _role_lbl_a != 'Sr. Accountant' and _eml_n not in _with_clients_emails_a:
                        continue
                    _drc  = int(_sia.get('dr_total', 0))
                    _podv = str(_sia.get('pod', ''))
                    _sdt  = _sia.get('start_date', pd.NaT)
                    _clic = int(_all_role_cli_a.get(_eml_n, 0))
                    _prh  = float(_sr_auto_prod_hrs.get(_eml_n, 0.0))
                    _sc   = _sr_auto_net_days / _SR_OPS_BASE_DAYS_A
                    _oph  = ((_SR_OPS_FIXED_MONTHLY_A + _SR_OPS_VAR_PER_DR_A * _drc) * _sc) if _apply_ops_a else 0.0
                    _toh  = _SR_HRS_PER_DAY_A * _sr_auto_net_days
                    _cph  = max(_toh - _oph, 0.0)
                    _rmh  = _toh - _prh - _oph
                    _pct  = (_rmh / _toh * 100) if _toh > 0 else 0.0
                    _clih = float(_sr_auto_mec.get(_eml_n, 0.0)) + float(_sr_auto_other.get(_eml_n, 0.0))
                    _rmmc = _toh - _clih - _oph
                    _pctm = (_rmmc / _toh * 100) if _toh > 0 else 0.0
                    _drf  = '✅' if _DR_MIN_A  <= _drc  <= _DR_MAX_A  else ('⬇️' if _drc  < _DR_MIN_A  else '⬆️')
                    _clf  = '✅' if _CLI_MIN_A <= _clic <= _CLI_MAX_A else ('⬇️' if _clic < _CLI_MIN_A else '⬆️')
                    _dr_display_a = '—' if not _apply_ops_a else f"{_drc} {_drf}"
                    _extras_a = _person_extras_a.get(_eml_n, {})
                    _sr_auto_rows.append({
                        'POD':                               _podv,
                        'Role':                              _role_lbl_a,
                        'Email':                             _eml_n,
                        'Hire Date':                         pd.Timestamp(_sdt).strftime('%Y-%m-%d') if pd.notna(_sdt) else '—',
                        'Direct Reports':                    _dr_display_a,
                        'Clients Assigned':                  f"{_clic} {_clf}",
                        'MRR ($)':                            round(_extras_a.get('mrr', 0.0), 2),
                        'Client Status':                      _extras_a.get('status', '—'),
                        'Client Names':                       _extras_a.get('client_names', ''),
                        'Record IDs':                         _extras_a.get('record_ids', ''),
                        'Productive Hrs':                    round(_prh, 1),
                        'Total Work Hours':                  round(_toh, 1),
                        'Ops Rhythm Hrs':                    round(_oph, 1),
                        'Productive Capacity (After Ops R)': round(_cph, 1),
                        'Remaining Hrs':                     round(_rmh, 1),
                        '% Remaining':                       round(_pct, 1),
                        'Status':                            _ast(_pct),
                        'MEC & Other Client Hrs':            round(_clih, 1),
                        'Remaining Hrs (MEC)':               round(_rmmc, 1),
                        '% Remaining (MEC)':                 round(_pctm, 1),
                        'Status (MEC)':                      _ast(_pctm),
                    })
            if _sr_auto_rows:
                st.session_state['_s3_sr_ratios_df'] = (
                    pd.DataFrame(_sr_auto_rows)
                    .sort_values(['POD', 'Role', 'Email'])
                    .reset_index(drop=True)
                )

        # ── Environment fingerprint (tracked for future use; visual feedback via JS bar) ──
        _dash_env_now = json.dumps([
            st.session_state.get('view_mode_radio', ''),
            sorted(st.session_state.get('_dash_sel_pods',    [])),
            sorted(st.session_state.get('_dash_sel_srs',     [])),
            st.session_state.get('_fd_version', 0),
        ], sort_keys=True)
        st.session_state['_dash_env_prev'] = _dash_env_now

        try:
            _log_event('end', "Step 3 cascade — dashboards generated",
                       duration_ms=(_time_casc.time() - _t_casc) * 1000)
        except Exception:
            pass
        st.success("✅ Dashboards and Final Reports Generated Successfully!")

        # ── View mode selector ────────────────────────────────────────────────────
        _view_mode = st.radio(
            "Select view:",
            ["⚡ Quick Overview", "📊 Complete View", "🎮 Complete + Playground"],
            index=1,          # default to Complete View
            horizontal=True,
            key="view_mode_radio",
        )

        # ── View level context (populated when cascade runs) ──────────────────────
        _dash_level       = st.session_state.get('_dash_level', 'overall')
        _dash_sel_pods    = st.session_state.get('_dash_sel_pods', [])
        _dash_sel_srs     = st.session_state.get('_dash_sel_srs', [])
        _dash_sel_clients = st.session_state.get('_dash_sel_clients', [])
        # Hide Actual HC only when clients are the sole filter (no POD / Sr. context available)
        _hide_actual_hc   = bool(_dash_sel_clients) and not _dash_sel_pods and not _dash_sel_srs

        _level_label_map = {
            'overall':   '🌎 Overall — all data',
            'pod':       '🚀 POD View',
            'sr':        '👤 Sr. Accountant View',
            'client':    '👤 Single Client View',
            'multi_pod': '🌎 Multi-POD View',
        }
        if _dash_level != 'overall':
            _flbl = []
            if _dash_sel_pods:    _flbl.append(f"POD: {', '.join(_dash_sel_pods)}")
            if _dash_sel_srs:     _flbl.append(f"Sr: {', '.join(_dash_sel_srs)}")
            if _dash_sel_clients: _flbl.append(f"{len(_dash_sel_clients)} client(s) selected")
            st.info(f"{_level_label_map.get(_dash_level, '')}  •  {' | '.join(_flbl)}")
        if _hide_actual_hc:
            st.warning("⚠️ Client filter active — Actual HC indicators are hidden (HC is tracked at team level, not per client).")

        # ── Tab jump dropdown ─────────────────────────────────────────────────
        _s3_tab_options = [
            "📋 Capacity Overview",
            "🌎 General Waterfall Summary",
            "🚀 Summary by POD (Cascade)",
            "🏢 POD × Sr. Accountant",
            "📊 Client & Role Summary (Cascade)",
            "💰 Client MRR by Month",
            "🔬 Baseline Audit",
            "👤 Employee Level",
            "📊 Client Management Hrs",
        ]
        _s3_tab_prev = st.session_state.get('_s3_tab_jump_prev')
        _s3_tab_sel  = st.selectbox(
            "Go to tab:",
            _s3_tab_options,
            key="s3_tab_jump",
            label_visibility="collapsed",
        )
        if _s3_tab_sel != _s3_tab_prev:
            st.session_state['_s3_tab_jump_prev'] = _s3_tab_sel
            import streamlit.components.v1 as _stc_s3
            _stc_s3.html(f"""<script>
(function() {{
    var target = {json.dumps(_s3_tab_sel)};
    function tryClick(n) {{
        var btns = window.parent.document.querySelectorAll('[data-testid="stTabs"] button[role="tab"]');
        for (var i = 0; i < btns.length; i++) {{
            if (btns[i].innerText.trim() === target) {{ btns[i].click(); return; }}
        }}
        if (n < 8) setTimeout(function() {{ tryClick(n + 1); }}, 150);
    }}
    tryClick(0);
}})();
</script>""", height=0)

        # (Tab scrolling handled by global CSS at page top)
        t_overview, t_gral, t_pod, t_pod_sr, t_cli, t_cli_mrr, t_baseline, t_employee, t_sr_ratios = st.tabs([
            "📋 Capacity Overview",
            "🌎 General Waterfall Summary",
            "🚀 Summary by POD (Cascade)",
            "🏢 POD × Sr. Accountant",
            "📊 Client & Role Summary (Cascade)",
            "💰 Client MRR by Month",
            "🔬 Baseline Audit",
            "👤 Employee Level",
            "📊 Client Management Hrs",
        ])

        # Column configs for monetary/FTE columns in the general dashboard
        _money_col  = lambda label: st.column_config.NumberColumn(label, format="$%.2f")
        _number_col = lambda label: st.column_config.NumberColumn(label, format="%.2f")

        general_col_cfg = {
            "Total MRR ($)":            _money_col("Total MRR ($)"),
            "4.1 Cost Saving ($)":      _money_col("4.1 Cost Saving ($)"),
            "New MRR ($)":              _money_col("New MRR ($)"),
            "Lost MRR (Churn) ($)":     _money_col("Lost MRR (Churn) ($)"),
        }

        # Build column config for client-level table ($ saving columns)
        cliente_col_cfg = {}
        for i, mes_str in enumerate(meses_proyeccion):
            col_usd = f"M{i+1} ({mes_str}) - Auto Saving ($)"
            cliente_col_cfg[col_usd] = _money_col(col_usd)

        # ── CAPACITY OVERVIEW (WATERFALL VIEW) ───────────────────────────────────
        with t_overview:
            # ── Quick Overview (compact KPI table shown when Quick mode is selected) ─
            if _view_mode == "⚡ Quick Overview":
                # Sr. level uses the Sr. waterfall; all others use the overall waterfall
                _qv_src = (
                    st.session_state.get('_wf_sr_export')
                    if _dash_level == 'sr'
                    else st.session_state.get('_wf_overall_export')
                )
                if _qv_src is not None:
                    st.markdown("### ⚡ Quick Overview")
                    st.caption("Key metrics across projected months. Switch to **Complete View** for the full waterfall breakdown.")

                    # Rows to display — full set when HC available, reduced when client filter active
                    _QV_ALL = [
                        "━ Required Hours",
                        "━ MRR ($)",
                        "━ Required HC (FTEs)",
                        "━ Actual HC (Report)",
                        "━ HC Δ (Actual − Required)",
                        "  Expected Margin ($)",
                        "  Expected Margin (%)",
                        "  Revenue / HC ($)",
                    ]
                    _QV_NO_HC = [
                        "━ Required Hours",
                        "━ MRR ($)",
                        "━ Required HC (FTEs)",
                        "  Capacity Margin ($)",
                        "  Capacity Margin (%)",
                    ]
                    # _qv_src always contains the full waterfall — filter rows here for display
                    _qv_rows_target = _QV_NO_HC if _hide_actual_hc else _QV_ALL
                    _qv_rows_exist  = [r for r in _qv_rows_target if r in _qv_src.index]
                    _df_qv = _qv_src.loc[_qv_rows_exist]

                    # Clean display labels (remove leading dashes/spaces)
                    _df_qv = _df_qv.copy()
                    _df_qv.index = (
                        _df_qv.index
                        .str.replace(r'^[━·\s(+)\-]+\s*', '', regex=True)
                        .str.strip()
                    )

                    st.dataframe(
                        _df_qv,
                        use_container_width=True,
                        height=len(_df_qv) * 35 + 38,
                    )
                else:
                    st.info("⏳ Quick Overview builds on first load — switch to **Complete View** once, then return here.")

            # ── Executive summary (copy-paste) — shown right before the waterfall ────
            try:
                _render_exec_summary(st.session_state.final_dashboards['general'], st.session_state.get('hc_data'), _dash_sel_pods)
            except Exception as _es_err:
                st.caption(f"Executive summary unavailable: {_es_err}")

            # ── Full waterfall expander ──────────────────────────────────────────────
            _show_full = _view_mode in ["📊 Complete View", "🎮 Complete + Playground"]
            with st.expander("📋 Capacity Overview — Waterfall", expanded=_show_full):
                st.caption(
                    "Baseline month + 5 projections. "
                    "Upload HC Weekly Report in the sidebar to see Actual HC and over/under. "
                    "Run AI Prediction to include New Customers hours."
                )

                _exec   = st.session_state.final_dashboards['general']
                _pod_df = st.session_state.final_dashboards['pod']
                _cli_df = st.session_state.final_dashboards['cliente']
                _hc     = st.session_state.get('hc_data', None)
                _ai     = st.session_state.get('ai_results', None)
                _df_raw = st.session_state.get('df_clean', pd.DataFrame())
                _duc    = st.session_state.get('df_clients_unique', pd.DataFrame())

                # ── Aggregate metrics from raw data ─────────────────────────────────
                def _safe_num(series):
                    return pd.to_numeric(series, errors='coerce').fillna(0)

                if not _df_raw.empty:
                    _client_snap = _df_raw.groupby('client_name', as_index=False).agg({
                        c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                        if c in _df_raw.columns
                    })
                    _res_prop_count  = int(_safe_num(_client_snap.get('Res Prop', 0)).sum())
                    _comm_prop_count = int(_safe_num(_client_snap.get('Commercial Properties', 0)).sum())
                    _prop_count      = _res_prop_count + _comm_prop_count
                    _res_door_count  = int(_safe_num(_client_snap.get('Res doors', 0)).sum())
                    _comm_door_count = int(_safe_num(_client_snap.get('Commercial Doors', 0)).sum())
                    _door_count      = _res_door_count + _comm_door_count
                    _sqft_count      = int(_safe_num(_client_snap.get('SQFT Commercial', 0)).sum())
                else:
                    _res_prop_count = _comm_prop_count = _prop_count = 0
                    _res_door_count = _comm_door_count = _door_count = _sqft_count = 0

                # (AI results kept in _ai for other uses, but not shown in the waterfall rows)
                _ai_base_wdays = st.session_state.get('calc_data', {}).get('dict_workable_days', {}).get(0, 21)

                # ── Scope HC report to cascade-selected PODs (multi_pod case) ──────
                # When the cascade ran for a subset of PODs, the Overall waterfall must
                # use only those PODs' employees from the HC report — not the full roster.
                # When no POD filter is active (_dash_sel_pods empty) OR the Overall
                # cascade was run, _hc['total'] / _hc['by_role'] are used as-is.
                _hc_wf = _hc  # default: use full HC data
                if _hc and _dash_sel_pods:
                    _hbpr = _hc.get('by_pod_role', pd.DataFrame())
                    if not _hbpr.empty:
                        def _nhp_ov(s): return str(s).lower().replace(' ', '').strip()
                        _sel_pods_norm = {_nhp_ov(p) for p in _dash_sel_pods}
                        _hbpr_mask = _hbpr['POD'].apply(_nhp_ov).isin(_sel_pods_norm)
                        _hbpr_filt = _hbpr[_hbpr_mask]
                        _sc_by_role = _hbpr_filt.groupby('Capacity Role')['HC'].sum().to_dict()
                        _sc_total   = sum(v for k, v in _sc_by_role.items() if k != 'Other')
                        _sc_mgr_pd  = {
                            k: v for k, v in _hc.get('mgr_by_pod', {}).items()
                            if _nhp_ov(str(k)) in _sel_pods_norm
                        }
                        _sc_mgr_tot = sum(_sc_mgr_pd.values())
                        # Build a lightweight "scoped HC" dict with the same keys
                        _hc_wf = dict(_hc)   # shallow copy
                        _hc_wf['by_role']   = _sc_by_role
                        _hc_wf['total']     = _sc_total
                        _hc_wf['mgr_total'] = _sc_mgr_tot
                        # Recompute mix_pct for this POD subset so HC forecasts
                        # use the selected-POD role ratios, not firm-wide ratios.
                        _sc_total_with_mgr = _sc_total + _sc_mgr_tot
                        if _sc_total_with_mgr > 0:
                            _hc_wf['mix_pct'] = {
                                _rn: round(_sc_by_role.get(_rn, 0) / _sc_total_with_mgr, 6)
                                for _rn in ['Accountant I', 'Accountant II',
                                            'General Accountant', 'Sr. Accountant']
                            }

                # ── Helper to format by metric type ─────────────────────────────────
                # Returns the RAW numeric value (not a baked string like "$1,234.00")
                # so Excel can store it as a real number and apply its own cell
                # number_format — see _detect_wf_row_format() in _apply_pro_formatting,
                # which infers the right format from this row's label text (column A)
                # since every column here is just a month name, not a metric name.
                # `kind` is kept as a no-op parameter so every call site (~200 of them
                # across this function and the WF_POD block) stays unchanged.
                def _fmt(val, kind):
                    if val is None: return "—"
                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        return str(val)
                    return v

                # ── Build the waterfall rows ─────────────────────────────────────────
                def _build_overall_wf():
                    rows   = {}
                    months = []
                    _wdays = st.session_state.get('calc_data', {}).get('dict_workable_days', {})
                    _prev_mrr = 0.0          # tracks previous month MRR for % movement
                    _prev_total_fcast_mrr = 0.0  # compounding forecast base (independent of churn)
                    _proj_store = {}         # {month_idx: {forecasted_mrr_growth, hc_by_role}}

                    for i, mes_str in enumerate(meses_proyeccion):
                        if i >= len(_exec): break
                        r = _exec.iloc[i]
                        months.append(mes_str)

                        wdays        = _wdays.get(i, 21)
                        current_hrs  = r.get("3. Total Hours (Pre-Auto)", 0)
                        auto_hrs     = r.get("4. Automation Saving (Hrs)", 0)
                        churn_hrs    = r.get("Confirmed Churn (Hrs)", 0)
                        new_cli_hrs  = r.get("New Clients Hours", 0)
                        new_mrr_val  = r.get("New MRR ($)", 0)
                        churn_mrr_val = r.get("Lost MRR (Churn) ($)", 0)
                        adj_plus     = r.get("5. Manual Adjustments (+) Hrs", 0)
                        adj_minus    = r.get("6. Manual Adjustments (-) Hrs", 0)
                        final_hrs    = r.get("7. Total Required Hours (Final)", 0)
                        prod_hrs_b   = r.get("1. Productive Hours (Pure Base)", 0)
                        fte_total    = r.get("Total FTEs", 0)
                        fte_acc1     = r.get("FTEs Accountant I", 0)
                        fte_acc2     = r.get("FTEs Accountant II", 0)
                        fte_gen      = r.get("FTEs General Acc.", 0)
                        fte_ga2      = r.get("FTEs General Accountant II", 0)
                        fte_sr       = r.get("FTEs Sr. Accountant", 0)
                        mrr          = r.get("Total MRR ($)", 0)
                        workdays_val = r.get("Working Days (Used)", wdays)
                        holidays_val = holidays_per_month.get(mes_str, 0)

                        cap_prod = (prod_hrs_b / current_hrs * 100) if current_hrs > 0 else 0

                        # ── Month boundaries (needed by dynamic HC and AHT sections) ────
                        _aht_start_m = pd.Timestamp(
                            (today + relativedelta(months=_month_offsets[i])).replace(day=1).date()
                        )
                        _aht_end_m = pd.Timestamp(
                            (_aht_start_m + relativedelta(months=1) - relativedelta(days=1)).date()
                        )

                        # ── Dynamic HC: fractional FTEs per role for this month ──────────
                        # Uses Start Date + 14-day ramp and Last Working Day so employees
                        # joining or leaving mid-month are counted proportionally.
                        _dyn_hc = {}
                        if _hc_wf:
                            _dyn_emp = list(_hc_wf.get('employees') or [])
                            # Filter to selected PODs when a POD scope is active
                            if _dyn_emp and _dash_sel_pods:
                                _dyn_pod_n = {
                                    str(p).lower().replace(' ', '').strip()
                                    for p in _dash_sel_pods
                                }
                                _dyn_emp = [
                                    e for e in _dyn_emp
                                    if str(e['pod']).lower().replace(' ', '').strip() in _dyn_pod_n
                                ]
                            if _dyn_emp:
                                _dyn_hc = _compute_dynamic_hc(_dyn_emp, _aht_start_m, _aht_end_m)
                                hc_acc1  = _dyn_hc.get('Accountant I',       0.0)
                                hc_acc2  = _dyn_hc.get('Accountant II',      0.0)
                                hc_gen   = _dyn_hc.get('General Accountant', 0.0)
                                hc_sr    = _dyn_hc.get('Sr. Accountant',     0.0)
                                hc_other = 0.0   # 'Other' excluded from capacity roles
                                hc_mgr   = (_dyn_hc.get('Acct. Manager', 0.0)
                                            + _dyn_hc.get('Principal Accountant', 0.0)
                                            + _dyn_hc.get('Sr. Acct. Manager', 0.0))
                                hc_total = hc_acc1 + hc_acc2 + hc_gen + hc_sr
                            else:
                                # Fallback: employees list not yet present (older HC file)
                                hc_total = float(_hc_wf.get('total') or 0)
                                hc_acc1  = float(_hc_wf['by_role'].get('Accountant I',       0))
                                hc_acc2  = float(_hc_wf['by_role'].get('Accountant II',      0))
                                hc_gen   = float(_hc_wf['by_role'].get('General Accountant', 0))
                                hc_sr    = float(_hc_wf['by_role'].get('Sr. Accountant',     0))
                                hc_other = float(_hc_wf['by_role'].get('Other', 0))
                                hc_mgr   = float(_hc_wf.get('mgr_total') or 0)
                        else:
                            hc_total = hc_acc1 = hc_acc2 = hc_gen = hc_sr = hc_other = hc_mgr = None

                        act_hc_prod = (
                            (float(hc_acc1 or 0) * util_acc1 +
                             float(hc_acc2 or 0) * util_acc1 +
                             float(hc_gen  or 0) * util_gen  +
                             float(hc_sr   or 0) * util_sr)
                            / float(hc_total) * 100
                        ) if hc_total and float(hc_total) > 0 else None

                        d_total  = round(hc_total - fte_total, 2) if hc_total is not None else None
                        d_acc1   = round(hc_acc1  - fte_acc1,  2) if hc_acc1  is not None else None
                        d_acc2   = round(hc_acc2  - fte_acc2,  2) if hc_acc2  is not None else None
                        # actual HC counts GA II inside General Accountant -> compare against GA + GA II required
                        d_gen    = round(hc_gen   - (fte_gen + fte_ga2), 2) if hc_gen   is not None else None
                        d_sr     = round(hc_sr    - fte_sr,    2) if hc_sr    is not None else None

                        # Revenue / HC uses accounting staff only (Acc I–Sr.), excluding managers
                        hc_staff = (
                            float(hc_acc1 or 0) + float(hc_acc2 or 0) +
                            float(hc_gen  or 0) + float(hc_sr   or 0)
                        ) if _hc else None
                        rev_per_hc = mrr / hc_staff if (hc_staff and hc_staff > 0) else None

                        cap_cost = (
                            float(fte_acc1 or 0) * cost_acc1 +
                            float(fte_acc2 or 0) * cost_acc2 +
                            float(fte_gen  or 0) * cost_gen  +
                            float(fte_ga2  or 0) * cost_ga2  +
                            float(fte_sr   or 0) * cost_sr
                        )
                        cap_margin     = float(mrr or 0) - cap_cost
                        cap_margin_pct = (cap_margin / float(mrr) * 100) if mrr and float(mrr) != 0 else None
                        if hc_total is not None:
                            exp_cost = (
                                float(hc_acc1 or 0) * cost_acc1 +
                                float(hc_acc2 or 0) * cost_acc2 +
                                float(hc_gen  or 0) * cost_gen  +
                                float(hc_sr   or 0) * cost_sr
                            )
                            exp_margin     = float(mrr or 0) - exp_cost
                            exp_margin_pct = (exp_margin / float(mrr) * 100) if mrr and float(mrr) != 0 else None
                        else:
                            exp_cost = exp_margin = exp_margin_pct = None

                        shrinkage_hrs = current_hrs - prod_hrs_b

                        col = mes_str
                        rows.setdefault("━ Required Hours",               {})[col] = _fmt(final_hrs, 'n')
                        rows.setdefault("  Current Customer Hours",       {})[col] = _fmt(prod_hrs_b, 'n')
                        rows.setdefault("  Shrinkage (Hrs)",              {})[col] = _fmt(shrinkage_hrs if shrinkage_hrs > 0 else None, 'n')
                        rows.setdefault("  (+) New Customer Hours",       {})[col] = _fmt(new_cli_hrs if new_cli_hrs else None, 'n')
                        rows.setdefault("  (-) Confirmed Churn (Hrs)",    {})[col] = _fmt(churn_hrs if churn_hrs else None, 'n')
                        rows.setdefault("  (-) Automations",              {})[col] = _fmt(auto_hrs if auto_hrs else None, 'n')
                        rows.setdefault("  (+) Manual Adjustments",       {})[col] = _fmt(adj_plus - adj_minus if (adj_plus - adj_minus) != 0 else None, 'n')
                        rows.setdefault("(/) Capacity Productivity",      {})[col] = _fmt(cap_prod, '%')
                        rows.setdefault("(/) Shrinkage (%)",              {})[col] = _fmt(100 - cap_prod if current_hrs > 0 else None, '%')
                        rows.setdefault("(/) Actual HC Productivity",     {})[col] = _fmt(act_hc_prod, '%')
                        rows.setdefault("━ Required HC (FTEs)",           {})[col] = _fmt(fte_total, 'fte')
                        rows.setdefault("  · Accountant I",               {})[col] = _fmt(fte_acc1, 'fte')
                        rows.setdefault("  · Accountant II",              {})[col] = _fmt(fte_acc2, 'fte')
                        rows.setdefault("  · General Accountant",         {})[col] = _fmt(fte_gen, 'fte')
                        rows.setdefault("  · General Accountant II",      {})[col] = _fmt(fte_ga2, 'fte')
                        rows.setdefault("  · Sr. Accountant",             {})[col] = _fmt(fte_sr, 'fte')
                        rows.setdefault("━ Actual HC (Report)",           {})[col] = _fmt(hc_total, 'fte')
                        rows.setdefault("  · Accountant I (actual)",      {})[col] = _fmt(hc_acc1, 'fte')
                        rows.setdefault("  · Accountant II (actual)",     {})[col] = _fmt(hc_acc2, 'fte')
                        rows.setdefault("  · General Acc. (actual)",      {})[col] = _fmt(hc_gen, 'fte')
                        rows.setdefault("  · Sr. Accountant (actual)",    {})[col] = _fmt(hc_sr, 'fte')
                        rows.setdefault("  · Managers (actual)",          {})[col] = _fmt(hc_mgr, 'fte')
                        rows.setdefault("━ HC Δ (Actual − Required)",     {})[col] = _fmt(d_total, 'dec')
                        rows.setdefault("  · Δ Accountant I",             {})[col] = _fmt(d_acc1, 'dec')
                        rows.setdefault("  · Δ Accountant II",            {})[col] = _fmt(d_acc2, 'dec')
                        rows.setdefault("  · Δ General Accountant",       {})[col] = _fmt(d_gen, 'dec')
                        rows.setdefault("  · Δ Sr. Accountant",           {})[col] = _fmt(d_sr, 'dec')
                        # Tasks HC delta — excludes Sr. and Managers (executor roles only)
                        _tasks_req_v   = (fte_acc1 or 0) + (fte_acc2 or 0) + (fte_gen or 0) + (fte_ga2 or 0)
                        _tasks_hired_v = ((hc_acc1 or 0) + (hc_acc2 or 0) + (hc_gen or 0)) if hc_acc1 is not None else None
                        _tasks_delta_v = (_tasks_hired_v - _tasks_req_v) if _tasks_hired_v is not None else None
                        rows.setdefault("━ Tasks HC Required",            {})[col] = _fmt(_tasks_req_v, 'fte')
                        rows.setdefault("━ Tasks HC Hired",               {})[col] = _fmt(_tasks_hired_v, 'fte')
                        rows.setdefault("━ Δ Tasks HC (Over/Under)",      {})[col] = _fmt(_tasks_delta_v, 'dec')
                        rows.setdefault("━ MRR ($)",                      {})[col] = _fmt(mrr, '$')
                        rows.setdefault("  (+) New MRR ($)",              {})[col] = _fmt(new_mrr_val if new_mrr_val else None, '$')
                        rows.setdefault("  (-) Churn MRR ($)",            {})[col] = _fmt(churn_mrr_val if churn_mrr_val else None, '$')
                        rows.setdefault("  Revenue / HC ($)",             {})[col] = _fmt(rev_per_hc, '$')
                        rows.setdefault("━ Cost & Margin",               {})[col] = _fmt(exp_margin_pct, '%')
                        rows.setdefault("  Capacity Cost ($)",            {})[col] = _fmt(cap_cost, '$')
                        rows.setdefault("  Capacity Margin ($)",          {})[col] = _fmt(cap_margin, '$')
                        rows.setdefault("  Capacity Margin (%)",          {})[col] = _fmt(cap_margin_pct, '%')
                        rows.setdefault("  Expected Cost ($)",            {})[col] = _fmt(exp_cost, '$')
                        rows.setdefault("  Expected Margin ($)",          {})[col] = _fmt(exp_margin, '$')
                        rows.setdefault("  Expected Margin (%)",          {})[col] = _fmt(exp_margin_pct, '%')

                        # ── Pre-compute client count for this month (needed by forecast below) ──
                        # _aht_start_m / _aht_end_m already set at loop top; reuse them here.
                        _m_cli_count = 0
                        if not _duc.empty and 'client_name' in _duc.columns:
                            _duc_gl_o_pre  = pd.to_datetime(_duc.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _duc_fsd_o_pre = pd.to_datetime(_duc.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _m_cli_mask_pre = (
                                (_duc_gl_o_pre.isna()  | (_duc_gl_o_pre  <= _aht_end_m)) &
                                (_duc_fsd_o_pre.isna() | (_duc_fsd_o_pre >= _aht_start_m))
                            )
                            _m_cli_count = int(_m_cli_mask_pre.sum())

                        # ── MRR Forecast Projection (Step 3) ────────────────────────────
                        # Real MRR % Movement: (MRR this month - MRR previous month) / previous
                        _real_mrr_mov = (
                            (float(mrr or 0) - _prev_mrr) / _prev_mrr * 100
                            if _prev_mrr > 0 else None
                        )
                        # Manual growth % from Step 2 MRR Growth tab (M1/M2 locked at 0)
                        _mgdf_v      = st.session_state.s2_mrr_growth_df
                        _mg_col      = f"M{i+1} (%)"
                        _mg_val_pct  = float(_mgdf_v.at[0, _mg_col]) / 100 if _mg_col in _mgdf_v.columns else 0.0
                        # Forecasted MRR Growth: compounds on the forecast (not actual MRR)
                        # so Total Forecasted MRR always grows regardless of real churn.
                        # M3 seeds from previous actual MRR (last stable month); M4+ compound.
                        if i >= 2 and (_prev_mrr > 0 or _prev_total_fcast_mrr > 0):
                            _fcast_base       = _prev_total_fcast_mrr if _prev_total_fcast_mrr > 0 else _prev_mrr
                            _fcast_mrr_growth = _fcast_base * _mg_val_pct
                            _total_fcast_mrr  = _fcast_base + _fcast_mrr_growth
                            _prev_total_fcast_mrr = _total_fcast_mrr
                        else:
                            _fcast_mrr_growth = None
                            _total_fcast_mrr  = None
                        # Average MRR per client
                        # NOTE: _m_cli_count here comes from the pre-computation block
                        # ~30 lines above (uses _duc_gl_o_pre / _duc_fsd_o_pre).
                        # A second _m_cli_count assignment exists further below in the
                        # AHT section (~line 6552) — that one is for row display only.
                        _m_cli_cnt_fcast = _m_cli_count if _m_cli_count and _m_cli_count > 0 else None
                        _avg_mrr_cli = (
                            float(mrr or 0) / _m_cli_cnt_fcast
                            if _m_cli_cnt_fcast else None
                        )
                        # # of Projected New Clients
                        _n_proj_cli = (
                            _fcast_mrr_growth / _avg_mrr_cli
                            if (_fcast_mrr_growth and _avg_mrr_cli and _avg_mrr_cli > 0)
                            else None
                        )
                        # Forecasted Additional Budget: Growth Budget % × Forecasted MRR Growth
                        _fcast_budget = (
                            growth_budget_pct * _fcast_mrr_growth
                            if _fcast_mrr_growth is not None else None
                        )
                        # Mix % for each productive role (from HC report)
                        # Mix % from dynamic HC of this month (productive + managers denominator)
                        # so the HC forecast reflects actual role ratios for this specific month.
                        _dyn_total_wm = float(hc_total or 0) + float(hc_mgr or 0)
                        if _dyn_hc and _dyn_total_wm > 0:
                            _hc_mix_wf = {
                                r: round(_dyn_hc.get(r, 0.0) / _dyn_total_wm, 6)
                                for r in ['Accountant I', 'Accountant II',
                                          'General Accountant', 'Sr. Accountant']
                            }
                        else:
                            _hc_mix_wf = _hc_wf.get('mix_pct', {}) if _hc_wf else {}
                        # Forecasted HC per role = (mix% × budget) / role_cost
                        _roles_cost = {
                            'Accountant I':       cost_acc1,
                            'Accountant II':      cost_acc2,
                            'General Accountant': cost_gen,
                            'Sr. Accountant':     cost_sr,
                        }
                        _fcast_hc = {}
                        for _rn, _rc in _roles_cost.items():
                            _rmix = _hc_mix_wf.get(_rn, 0.0)
                            _fcast_hc[_rn] = (
                                (_rmix * _fcast_budget) / _rc
                                if (_fcast_budget and _rc > 0) else None
                            )
                        _fcast_hc_sum = (
                            sum(v for v in _fcast_hc.values() if v is not None)
                            if any(v is not None for v in _fcast_hc.values()) else None
                        )
                        # New HC Required = ONLY the incremental new hires for growth
                        # (NOT fte_total — that would inflate the number with existing requirements)
                        _new_hc_req = _fcast_hc_sum   # e.g. 13.7, not 373
                        # Forecasted HC = Actual HC + new hires
                        _fcast_total_hc = (
                            float(hc_total or 0) + _fcast_hc_sum
                            if (hc_total is not None and _fcast_hc_sum is not None) else None
                        )
                        # Forecast Over/Under = Forecasted HC − (existing required + new required)
                        # Answers: "after hiring for growth, are we over or under total demand?"
                        # Option B: "Without hiring anyone, how short am I if growth materializes?"
                        # = current actual HC − (existing required + new hires needed)
                        _fcast_over_under = (
                            float(hc_total or 0) - (float(fte_total or 0) + _fcast_hc_sum)
                            if (_fcast_hc_sum is not None and hc_total is not None) else None
                        )
                        # Write forecast rows
                        rows.setdefault("━ MRR Forecast",                     {})[col] = _fmt(_fcast_mrr_growth,  '$')
                        rows.setdefault("  Real MRR % Movement",               {})[col] = _fmt(_real_mrr_mov,       '%')
                        rows.setdefault("  Forecasted MRR Growth ($)",          {})[col] = _fmt(_fcast_mrr_growth,  '$')
                        rows.setdefault("  Total Forecasted MRR ($)",           {})[col] = _fmt(_total_fcast_mrr,   '$')
                        rows.setdefault("  Avg MRR per Client ($)",             {})[col] = _fmt(_avg_mrr_cli,        '$')
                        rows.setdefault("  # Projected New Clients",            {})[col] = _fmt(_n_proj_cli,         'dec')
                        rows.setdefault("  Forecasted Budget ($)",              {})[col] = _fmt(_fcast_budget,       '$')
                        rows.setdefault("  Fcast HC — Accountant I",            {})[col] = _fmt(_fcast_hc.get('Accountant I'),       'dec')
                        rows.setdefault("  Fcast HC — Accountant II",           {})[col] = _fmt(_fcast_hc.get('Accountant II'),      'dec')
                        rows.setdefault("  Fcast HC — General Accountant",      {})[col] = _fmt(_fcast_hc.get('General Accountant'), 'dec')
                        rows.setdefault("  Fcast HC — Sr. Accountant",          {})[col] = _fmt(_fcast_hc.get('Sr. Accountant'),     'dec')
                        # Fcast Tasks HC — current month required + forecast addition (AC1+AC2+GA)
                        # Delta = Hired − (Current Req + Forecast Addition) → true future shortage
                        _fc_tasks_addition = ((_fcast_hc.get('Accountant I') or 0) + (_fcast_hc.get('Accountant II') or 0) + (_fcast_hc.get('General Accountant') or 0))
                        _fc_tasks_req      = _tasks_req_v + _fc_tasks_addition
                        _fc_tasks_hired    = ((hc_acc1 or 0) + (hc_acc2 or 0) + (hc_gen or 0)) if hc_acc1 is not None else None
                        _fc_tasks_delta    = (_fc_tasks_hired - _fc_tasks_req) if _fc_tasks_hired is not None else None
                        rows.setdefault("  Fcast Tasks HC Required",            {})[col] = _fmt(_fc_tasks_req,       'dec')
                        rows.setdefault("  Fcast Tasks HC Hired",               {})[col] = _fmt(_fc_tasks_hired,     'dec')
                        rows.setdefault("  Fcast Δ Tasks HC (Over/Under)",      {})[col] = _fmt(_fc_tasks_delta,     'dec')
                        rows.setdefault("  New HC Required",                    {})[col] = _fmt(_new_hc_req,         'dec')
                        rows.setdefault("  Forecasted HC (Actual + New)",       {})[col] = _fmt(_fcast_total_hc,     'dec')
                        rows.setdefault("  Forecast Over/Under",                {})[col] = _fmt(_fcast_over_under,   'dec')
                        # Store for Step 4 pre-population (only M3-M7 where forecast is active)
                        if i >= 2:
                            _proj_store[i] = {
                                'forecasted_mrr_growth': _fcast_mrr_growth,
                                'hc_by_role':            {k: v for k, v in _fcast_hc.items()},
                                'actual_hc_by_role':     {
                                    'Accountant I':       hc_acc1,
                                    'Accountant II':      hc_acc2,
                                    'General Accountant': hc_gen,
                                    'Sr. Accountant':     hc_sr,
                                },
                                'current_required_tasks_hc': _tasks_req_v,   # AC1+AC2+GA this month
                            }
                        _prev_mrr = float(mrr or 0)

                        # Per-month learning-curve-aware AHT and split ticket counts
                        # Filter to clients active in this specific month:
                        #   Go Live <= month end  AND  (FSD >= month start OR FSD missing)
                        _aht_start_m = pd.Timestamp((today + relativedelta(months=_month_offsets[i])).replace(day=1).date())
                        _aht_end_m   = pd.Timestamp((_aht_start_m + relativedelta(months=1) - relativedelta(days=1)).date())
                        if not _df_raw.empty:
                            _aht_gl_all  = pd.to_datetime(_df_raw.get('Go Live',              pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _aht_fsd_all = pd.to_datetime(_df_raw.get('Final Service Date',   pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _aht_active  = (
                                (_aht_gl_all.isna()  | (_aht_gl_all  <= _aht_end_m)) &
                                (_aht_fsd_all.isna() | (_aht_fsd_all >= _aht_start_m))
                            )
                            _df_m = _df_raw[_aht_active].copy()
                        else:
                            _df_m = _df_raw
                        if not _df_m.empty and 'Go Live' in _df_m.columns:
                            _aht_gl   = pd.to_datetime(_df_m['Go Live'], errors='coerce')
                            _aht_hagl = _aht_gl.notna()
                            _aht_gl_f = _aht_gl.fillna(_aht_start_m)
                            _aht_md   = np.where(_aht_hagl,
                                (_aht_start_m.year  - _aht_gl_f.dt.year)  * 12 +
                                (_aht_start_m.month - _aht_gl_f.dt.month), 999)
                            _aht_sm0  = _lc_short_m0(_df_m['Go Live'].values)
                            _aht_ap   = _aht_hagl.values if hasattr(_aht_hagl, 'values') else np.array(_aht_hagl)
                            _aht_lc = np.select(
                                [~_aht_hagl,
                                 (_aht_md==0),
                                 (_aht_md==1)&~_aht_sm0,
                                 (_aht_md==1)&_aht_sm0,
                                 (_aht_md==2)&~_aht_sm0,
                                 (_aht_md==2)&_aht_sm0,
                                 (_aht_md==3)&_aht_sm0],
                                [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0)
                        else:
                            _aht_lc = np.ones(len(_df_m)) if not _df_m.empty else np.array([1.0])
                        _aht_ptix = _safe_num(_df_m.get('Closed tickets with Proc time', 0)) if not _df_m.empty else pd.Series([0.0])
                        _aht_rtix = _safe_num(_df_m.get('Closed tickets with rev time',  0)) if not _df_m.empty else pd.Series([0.0])
                        _aht_paht = _safe_num(_df_m.get('>>> FINAL Capacity Proc AHT',   0)) if not _df_m.empty else pd.Series([0.0])
                        _aht_raht = _safe_num(_df_m.get('>>> FINAL Capacity Rev AHT',    0)) if not _df_m.empty else pd.Series([0.0])
                        _aht_proc_tix = int(_aht_ptix.sum())
                        _aht_rev_tix  = int(_aht_rtix.sum())
                        _aht_tot_tix  = _aht_proc_tix + _aht_rev_tix
                        _avg_aht = (
                            (_aht_ptix * _aht_paht * _aht_lc).sum() +
                            (_aht_rtix * _aht_raht * _aht_lc).sum()
                        ) / _aht_tot_tix if _aht_tot_tix > 0 else 0.0
                        # Active client count for this month (Go Live ≤ month end
                        # AND (FSD ≥ month start OR FSD missing)).
                        _m_cli_count = 0
                        if not _duc.empty and 'client_name' in _duc.columns:
                            _duc_gl_o  = pd.to_datetime(_duc.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _duc_fsd_o = pd.to_datetime(_duc.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _m_cli_mask = (
                                (_duc_gl_o.isna()  | (_duc_gl_o  <= _aht_end_m)) &
                                (_duc_fsd_o.isna() | (_duc_fsd_o >= _aht_start_m))
                            )
                            _m_cli_count = int(_m_cli_mask.sum())
                        # ── Per-month properties/doors/sqft (active clients only) ──
                        if not _df_m.empty:
                            _m_snap = _df_m.groupby('client_name', as_index=False).agg({
                                c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                                if c in _df_m.columns
                            })
                            _res_prop_count  = int(_safe_num(_m_snap.get('Res Prop', pd.Series(dtype=float))).sum())
                            _comm_prop_count = int(_safe_num(_m_snap.get('Commercial Properties', pd.Series(dtype=float))).sum())
                            _prop_count      = _res_prop_count + _comm_prop_count
                            _res_door_count  = int(_safe_num(_m_snap.get('Res doors', pd.Series(dtype=float))).sum())
                            _comm_door_count = int(_safe_num(_m_snap.get('Commercial Doors', pd.Series(dtype=float))).sum())
                            _door_count      = _res_door_count + _comm_door_count
                            _sqft_count      = int(_safe_num(_m_snap.get('SQFT Commercial', pd.Series(dtype=float))).sum())
                        else:
                            _res_prop_count = _comm_prop_count = _prop_count = 0
                            _res_door_count = _comm_door_count = _door_count = _sqft_count = 0
                        rows.setdefault("━ Property Count",               {})[col] = _fmt(_prop_count, 'n')
                        rows.setdefault("  Res Properties",               {})[col] = _fmt(_res_prop_count if _res_prop_count else None, 'n')
                        rows.setdefault("  Comm Properties",              {})[col] = _fmt(_comm_prop_count if _comm_prop_count else None, 'n')
                        rows.setdefault("  Client Count",                 {})[col] = _fmt(_m_cli_count, 'n')
                        rows.setdefault("  Res Doors",                    {})[col] = _fmt(_res_door_count if _res_door_count else None, 'n')
                        rows.setdefault("  Comm Doors",                   {})[col] = _fmt(_comm_door_count if _comm_door_count else None, 'n')
                        rows.setdefault("  SQFT (Comm)",                  {})[col] = _fmt(_sqft_count if _sqft_count else None, 'n')
                        rows.setdefault("  Tickets to Process",           {})[col] = _fmt(_aht_proc_tix, 'n')
                        rows.setdefault("  Tickets to Review",            {})[col] = _fmt(_aht_rev_tix,  'n')
                        rows.setdefault("  AHT (min)",                    {})[col] = _fmt(_avg_aht, 'dec')
                        rows.setdefault("━ Working Days",                  {})[col] = _fmt(workdays_val, 'n')
                        rows.setdefault("  Holidays",                     {})[col] = _fmt(holidays_val, 'n')

                    df_wf = pd.DataFrame(rows, index=months).T
                    df_wf.index.name = ""
                    # Store projection data for Step 4 pre-population
                    st.session_state['_projection_data'] = _proj_store
                    return df_wf

                # ── Overall view — rebuild only when cascade or HC data changes ────────
                _wf_cache_key = (
                    st.session_state.get('_fd_version', 0),
                    st.session_state.get('_hc_version', 0),
                    tuple(sorted(_dash_sel_pods)),   # scoped HC depends on selected pods
                )
                if st.session_state.get('_wf_cache_key') != _wf_cache_key:
                    _df_wf_overall_full = _build_overall_wf()
                    st.session_state['_wf_overall_export'] = _df_wf_overall_full
                    st.session_state['_wf_cache_key'] = _wf_cache_key
                else:
                    _df_wf_overall_full = st.session_state['_wf_overall_export']

                # Apply Actual HC row filter for display when client filters are active
                _actual_hc_rows_to_hide = {
                    "━ Actual HC (Report)", "  · Accountant I (actual)", "  · Accountant II (actual)",
                    "  · General Acc. (actual)", "  · Sr. Accountant (actual)", "  · Managers (actual)",
                    "━ HC Δ (Actual − Required)", "  · Δ Accountant I", "  · Δ Accountant II",
                    "  · Δ General Accountant", "  · Δ Sr. Accountant",
                    "(/) Actual HC Productivity", "  Expected Cost ($)", "  Expected Margin ($)",
                    "  Expected Margin (%)", "  Revenue / HC ($)",
                }
                _df_wf_overall = (
                    _df_wf_overall_full[~_df_wf_overall_full.index.isin(_actual_hc_rows_to_hide)]
                    if _hide_actual_hc else _df_wf_overall_full
                )

                # Collapsible row groups (pivot-style)
                _ov_groups_full = {
                    "━ Required Hours":           ["  Current Customer Hours", "  Shrinkage (Hrs)", "  (+) New Customer Hours", "  (-) Confirmed Churn (Hrs)", "  (-) Automations", "  (+) Manual Adjustments"],
                    "━ Required HC (FTEs)":       ["  · Accountant I", "  · Accountant II", "  · General Accountant", "  · General Accountant II", "  · Sr. Accountant"],
                    "━ Actual HC (Report)":       ["  · Accountant I (actual)", "  · Accountant II (actual)", "  · General Acc. (actual)", "  · Sr. Accountant (actual)", "  · Managers (actual)"],
                    "━ HC Δ (Actual − Required)": ["  · Δ Accountant I", "  · Δ Accountant II", "  · Δ General Accountant", "  · Δ Sr. Accountant"],
                    "━ MRR ($)":                  ["  (+) New MRR ($)", "  (-) Churn MRR ($)", "  Revenue / HC ($)"],
                    "━ Cost & Margin":            ["  Capacity Cost ($)", "  Capacity Margin ($)", "  Capacity Margin (%)",
                                                   "  Expected Cost ($)", "  Expected Margin ($)", "  Expected Margin (%)"],
                    "━ MRR Forecast":             ["  Real MRR % Movement", "  Forecasted MRR Growth ($)",
                                                   "  Total Forecasted MRR ($)", "  Avg MRR per Client ($)",
                                                   "  # Projected New Clients", "  Forecasted Budget ($)",
                                                   "  Fcast HC — Accountant I", "  Fcast HC — Accountant II",
                                                   "  Fcast HC — General Accountant", "  Fcast HC — Sr. Accountant",
                                                   "  New HC Required", "  Forecasted HC (Actual + New)",
                                                   "  Forecast Over/Under"],
                    "━ Property Count":           ["  Res Properties", "  Comm Properties", "  Client Count", "  Res Doors", "  Comm Doors", "  SQFT (Comm)"],
                    "━ Working Days":             ["  Holidays"],
                }
                _ov_groups_nohc = {
                    "━ Required Hours":           ["  Current Customer Hours", "  Shrinkage (Hrs)", "  (+) New Customer Hours", "  (-) Confirmed Churn (Hrs)", "  (-) Automations", "  (+) Manual Adjustments"],
                    "━ Required HC (FTEs)":       ["  · Accountant I", "  · Accountant II", "  · General Accountant", "  · General Accountant II", "  · Sr. Accountant"],
                    "━ MRR ($)":                  ["  (+) New MRR ($)", "  (-) Churn MRR ($)"],
                    "━ Cost & Margin":            ["  Capacity Cost ($)", "  Capacity Margin ($)", "  Capacity Margin (%)"],
                    "━ MRR Forecast":             ["  Real MRR % Movement", "  Forecasted MRR Growth ($)",
                                                   "  Total Forecasted MRR ($)", "  Avg MRR per Client ($)",
                                                   "  # Projected New Clients", "  Forecasted Budget ($)",
                                                   "  Fcast HC — Accountant I", "  Fcast HC — Accountant II",
                                                   "  Fcast HC — General Accountant", "  Fcast HC — Sr. Accountant",
                                                   "  New HC Required", "  Forecasted HC (Actual + New)",
                                                   "  Forecast Over/Under"],
                    "━ Property Count":           ["  Res Properties", "  Comm Properties", "  Client Count", "  Res Doors", "  Comm Doors", "  SQFT (Comm)"],
                    "━ Working Days":             ["  Holidays"],
                }
                _ov_groups = _ov_groups_nohc if _hide_actual_hc else _ov_groups_full
                for _gh in _ov_groups:
                    if f"_ov_exp_{_gh}" not in st.session_state:
                        st.session_state[f"_ov_exp_{_gh}"] = False  # collapsed by default

                @st.fragment
                def _ov_table_fragment():
                    _short = lambda s: s.replace("━ ", "").replace(" (FTEs)", "").replace(" ($)", "").replace(" (Report)", "")
                    # Expand / Collapse all
                    _ca_col, _ea_col, *_grp_cols = st.columns([1, 1] + [1] * len(_ov_groups))
                    if _ca_col.button("▶ Collapse All", key="_ov_collapse_all", use_container_width=True):
                        for _gh in _ov_groups:
                            st.session_state[f"_ov_exp_{_gh}"] = False
                        st.rerun(scope="fragment")
                    if _ea_col.button("► Expand All", key="_ov_expand_all", use_container_width=True):
                        for _gh in _ov_groups:
                            st.session_state[f"_ov_exp_{_gh}"] = True
                        st.rerun(scope="fragment")
                    for _ci, (_gh, _drs) in enumerate(_ov_groups.items()):
                        _ek = f"_ov_exp_{_gh}"
                        _icon = "▼" if st.session_state.get(_ek, False) else "▶"
                        if _grp_cols[_ci].button(f"{_icon} {_short(_gh)}", key=f"_ovbtn_{_ci}", use_container_width=True):
                            st.session_state[_ek] = not st.session_state.get(_ek, False)
                            st.rerun(scope="fragment")

                    _all_detail = {_r for _drs in _ov_groups.values() for _r in _drs}
                    _visible = []
                    for _r in _df_wf_overall.index:
                        if _r in _all_detail:
                            for _gh, _drs in _ov_groups.items():
                                if _r in _drs and st.session_state.get(f"_ov_exp_{_gh}", False):
                                    _visible.append(_r)
                                    break
                        else:
                            _visible.append(_r)
                    # Height fitted to content — no large minimum so empty space
                    # doesn't trap mouse-wheel scroll events.
                    _h = min(800, len(_visible) * 35 + 42)
                    st.dataframe(_r2(_df_wf_overall.loc[_visible]), use_container_width=True, height=_h)

                if _dash_level in ('overall', 'client', 'multi_pod'):
                    st.markdown("#### Overall")
                    _ov_table_fragment()

                if _dash_level in ('overall', 'pod'):
                    st.divider()
                    if 'POD' in _pod_df.columns:
                        _pod_df = _pod_df.copy()
                        _pod_df['POD'] = (
                            _pod_df['POD'].fillna('').astype(str).str.strip()
                            .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                            .apply(_canon_pod)
                        )
                    _pod_names = sorted(
                        _pod_df['POD'].unique().tolist() if 'POD' in _pod_df.columns else []
                    )

                    # ── By Sr. Accounting Manager — same tables as By POD, one row per SAM;
                    # a SAM covers every POD in their full downline (direct + indirect). ──
                    _sam_groups_all = (_hc.get('sam_pod_groups', {}) if _hc else {}) or {}
                    if _sam_groups_all and _pod_names and not _pod_df.empty:
                        st.markdown("#### By Sr. Accounting Manager")
                        _nrm = lambda x: str(x).lower().replace(' ', '').strip()
                        _sam_fte, _sam_sa, _sam_tk = [], [], []
                        _cov_norm = {_nrm(x) for _pl in _sam_groups_all.values() for x in _pl}
                        _unc_hc = sorted({str(x) for x in _hc['by_pod_role']['POD'].dropna().unique() if _nrm(x) not in _cov_norm}) if _hc else []
                        _unc_cli = [x for x in _pod_names if _nrm(x) not in _cov_norm]
                        _sam_iter = sorted(_sam_groups_all.items())
                        if _unc_hc or _unc_cli:
                            _sam_iter.append(('No Sr. Accounting Manager', sorted(set(_unc_hc) | set(_unc_cli))))
                        for _sam_nm, _sam_pods in _sam_iter:
                            _mem_norm = {_nrm(x) for x in _sam_pods}
                            _mem_cli = [x for x in _pod_names if _nrm(x) in _mem_norm]
                            _s_tot = _pod_df[_pod_df['POD'].isin(_mem_cli) & (_pod_df['Required Role'] == '>>> POD TOTAL')]
                            _s_rol = _pod_df[_pod_df['POD'].isin(_mem_cli) & (_pod_df['Required Role'] != '>>> POD TOTAL')]
                            _s_emp = [e for e in ((_hc.get('employees') or []) if _hc else []) if _nrm(e['pod']) in _mem_norm]
                            _hbp_x = _hc['by_pod_role']
                            _act_x = int(_hbp_x[_hbp_x['POD'].apply(_nrm).isin(_mem_norm)]['HC'].sum()) if _hc else 0
                            _rf = {'Sr. Accounting Manager': _sam_nm, 'PODs': ', '.join(_sam_pods), 'Actual HC': _act_x if _act_x > 0 else '—'}
                            _ra, _rt = {'Sr. Accounting Manager': _sam_nm, 'PODs': ', '.join(_sam_pods)}, {'Sr. Accounting Manager': _sam_nm, 'PODs': ', '.join(_sam_pods)}
                            for _si, _smes in enumerate(meses_proyeccion):
                                _lbl = f"M{_si+1} ({_smes})"
                                _cf = f"M{_si+1} ({_smes}) - Final FTEs"
                                _fte_t = float(_s_tot[_cf].sum()) if (not _s_tot.empty and _cf in _s_tot.columns) else 0.0
                                _rf[_lbl] = round(_fte_t, 2) if _fte_t > 0 else '—'
                                if not _s_emp:
                                    _ra[_lbl] = _rt[_lbl] = '—'
                                    continue
                                _rq = lambda _rn: float(_s_rol[_s_rol['Required Role'] == _rn][_cf].sum()) if _cf in _s_rol.columns else 0.0
                                _ms = pd.Timestamp((today + relativedelta(months=_month_offsets[_si])).replace(day=1))
                                _me = _ms + relativedelta(months=1) - relativedelta(days=1)
                                _dh = _compute_dynamic_hc(_s_emp, _ms, _me)
                                _h1, _h2 = _dh.get('Accountant I', 0.0) or 0.0, _dh.get('Accountant II', 0.0) or 0.0
                                _hg, _hs = _dh.get('General Accountant', 0.0) or 0.0, _dh.get('Sr. Accountant', 0.0) or 0.0
                                _rq_task = _rq('Accountant I') + _rq('Accountant II') + _rq('General Accountant') + _rq(GA2_ROLE)
                                _ra[_lbl] = round((_h1 + _h2 + _hg + _hs) - (_rq_task + _rq('Sr. Accountant')), 2)
                                _rt[_lbl] = round((_h1 + _h2 + _hg) - _rq_task, 2)
                            _sam_fte.append(_rf); _sam_sa.append(_ra); _sam_tk.append(_rt)
                        _sam_exp = {}
                        for _t_title, _t_rows, _t_sheet in (
                            ("##### 📊 FTE Summary by Sr. Accounting Manager", _sam_fte, 'SAM_FTE_Summary'),
                            ("##### ⚖️ Over/Under by Sr. Accounting Manager — with Sr. Accountants (Actual HC − Required FTE)", _sam_sa, 'SAM_OverUnder_with_SA'),
                            ("##### ⚖️ Over/Under by Sr. Accounting Manager — without Sr. Accountants (Task HC: AC1 + AC2 + GA)", _sam_tk, 'SAM_OverUnder_TaskHC'),
                        ):
                            if _t_rows:
                                _t_df = pd.DataFrame(_t_rows)
                                _num_cols = [c for c in _t_df.columns if c not in ('Sr. Accounting Manager', 'PODs')]
                                _tot = {'Sr. Accounting Manager': 'TOTAL', 'PODs': ''}
                                for _c in _num_cols:
                                    _v = pd.to_numeric(_t_df[_c], errors='coerce')
                                    _tot[_c] = (int(_v.sum()) if _c == 'Actual HC' else round(float(_v.sum()), 2)) if _v.notna().any() else '—'
                                _t_df = pd.concat([_t_df, pd.DataFrame([_tot])], ignore_index=True).set_index('Sr. Accounting Manager')
                                _sam_exp[_t_sheet] = _t_df
                                st.markdown(_t_title)
                                st.dataframe(
                                    _t_df.reset_index(), hide_index=True, use_container_width=True,
                                    height=min(600, (len(_t_rows) + 1) * 35 + 60),
                                    column_config={'Sr. Accounting Manager': st.column_config.TextColumn(width='medium'),
                                                   'PODs': st.column_config.TextColumn(width='large')},
                                )
                        st.session_state['_sam_summary_export'] = _sam_exp
                        st.divider()

                    st.markdown("#### By POD")
                    # ── FTE Summary Table (all PODs × 6 months) ──────────────────
                    if _pod_names and not _pod_df.empty:
                        st.markdown("##### 📊 FTE Summary by POD")
                        def _norm_hc_pod_sum(s):
                            return str(s).lower().replace(' ', '').strip()
                        _fte_sum_rows = []
                        for _pn in _pod_names:
                            _pm_tot = _pod_df[
                                (_pod_df['POD'] == _pn) &
                                (_pod_df['Required Role'] == '>>> POD TOTAL')
                            ]
                            _prow = {'POD': _pn}
                            # Actual HC from HC report
                            _act_hc_sum = 0
                            if _hc:
                                _hbp_s = _hc['by_pod_role']
                                _hbp_s_norm = _hbp_s['POD'].apply(_norm_hc_pod_sum)
                                _pm_hc_s = _hbp_s[_hbp_s_norm == _norm_hc_pod_sum(_pn)]
                                _act_hc_sum = int(_pm_hc_s['HC'].sum()) if not _pm_hc_s.empty else 0
                            _prow['Actual HC'] = _act_hc_sum if _act_hc_sum > 0 else '—'
                            for _si, _smes in enumerate(meses_proyeccion):
                                _sc_fte = f"M{_si+1} ({_smes}) - Final FTEs"
                                _spfte = float(_pm_tot[_sc_fte].sum()) if (not _pm_tot.empty and _sc_fte in _pm_tot.columns) else 0.0
                                _prow[f"M{_si+1} ({_smes})"] = round(_spfte, 2) if _spfte > 0 else '—'
                            _fte_sum_rows.append(_prow)
                        if _fte_sum_rows:
                            _df_fte_sum = pd.DataFrame(_fte_sum_rows).set_index('POD')
                            st.dataframe(
                                _df_fte_sum,
                                use_container_width=True,
                                height=min(600, len(_fte_sum_rows) * 35 + 60),
                            )
                        # ── Over/Under by POD: Actual HC − Required FTE (same month-by-month
                        # dynamic HC as each POD's own waterfall). (+) = over, (−) = under.
                        _ou_sa_rows, _ou_task_rows = [], []
                        for _pn in _pod_names:
                            _pn_norm = _norm_hc_pod_sum(_pn)
                            _ou_pr = _pod_df[(_pod_df['POD'] == _pn) & (_pod_df['Required Role'] != '>>> POD TOTAL')]
                            _ou_emp = [
                                e for e in ((_hc.get('employees') or []) if _hc else [])
                                if _norm_hc_pod_sum(e['pod']) == _pn_norm
                            ]
                            _r_sa, _r_tk = {'POD': _pn}, {'POD': _pn}
                            for _si, _smes in enumerate(meses_proyeccion):
                                _lbl = f"M{_si+1} ({_smes})"
                                _cf = f"M{_si+1} ({_smes}) - Final FTEs"
                                _req = lambda _rn: float(_ou_pr[_ou_pr['Required Role'] == _rn][_cf].sum()) if _cf in _ou_pr.columns else 0.0
                                if not _ou_emp:
                                    _r_sa[_lbl] = _r_tk[_lbl] = '—'
                                    continue
                                _ms = pd.Timestamp((today + relativedelta(months=_month_offsets[_si])).replace(day=1))
                                _me = _ms + relativedelta(months=1) - relativedelta(days=1)
                                _dh = _compute_dynamic_hc(_ou_emp, _ms, _me)
                                _a1, _a2 = _dh.get('Accountant I', 0.0) or 0.0, _dh.get('Accountant II', 0.0) or 0.0
                                _ag, _as = _dh.get('General Accountant', 0.0) or 0.0, _dh.get('Sr. Accountant', 0.0) or 0.0
                                _rq_task = _req('Accountant I') + _req('Accountant II') + _req('General Accountant') + _req(GA2_ROLE)
                                _rq_all = _rq_task + _req('Sr. Accountant')
                                _r_sa[_lbl] = round((_a1 + _a2 + _ag + _as) - _rq_all, 2)
                                _r_tk[_lbl] = round((_a1 + _a2 + _ag) - _rq_task, 2)
                            _ou_sa_rows.append(_r_sa)
                            _ou_task_rows.append(_r_tk)
                        st.session_state['_pod_summary_export'] = {
                            'POD_FTE_Summary': pd.DataFrame(_fte_sum_rows).set_index('POD') if _fte_sum_rows else pd.DataFrame(),
                            'POD_OverUnder_with_SA': pd.DataFrame(_ou_sa_rows).set_index('POD') if _ou_sa_rows else pd.DataFrame(),
                            'POD_OverUnder_TaskHC': pd.DataFrame(_ou_task_rows).set_index('POD') if _ou_task_rows else pd.DataFrame(),
                        }
                        for _ou_title, _ou_rows in (
                            ("##### ⚖️ Over/Under by POD — with Sr. Accountants (Actual HC − Required FTE)", _ou_sa_rows),
                            ("##### ⚖️ Over/Under by POD — without Sr. Accountants (Task HC: AC1 + AC2 + GA)", _ou_task_rows),
                        ):
                            if _ou_rows:
                                st.markdown(_ou_title)
                                st.dataframe(
                                    pd.DataFrame(_ou_rows).set_index('POD'),
                                    use_container_width=True,
                                    height=min(600, len(_ou_rows) * 35 + 60),
                                )
                        st.divider()

                    # ── Super Pod groups — all PODs in one Sr. Accounting Manager's
                    # full downline (direct + indirect reports). Computed inside
                    # `_process_hc_report` (`sam_pod_groups`) since that's where the
                    # Manager-email org chain lives. Confirmed with the user
                    # (2026-09-14): "Super Pod" = a SAM's PODs, NOT a lettered POD
                    # split (POD 6A/6B etc. are unrelated to this). Only SAMs with
                    # 2+ distinct PODs in their downline get a Super Pod tab/sheet —
                    # a SAM with a single POD adds nothing beyond that POD's own tab.
                    _sam_pod_groups = _hc.get('sam_pod_groups', {}) if _hc else {}
                    _super_pod_groups = {}   # SAM name -> {'client': {...}, 'hc': {...}}
                    for _sam_name_sp, _sam_pods_sp in _sam_pod_groups.items():
                        _members_hc_sp = set(_sam_pods_sp)
                        if len(_members_hc_sp) < 2:
                            continue   # single-POD SAM — no Super Pod needed
                        _members_client_sp = {p for p in _pod_names if p in _members_hc_sp}
                        _super_pod_groups[_sam_name_sp] = {'client': _members_client_sp, 'hc': _members_hc_sp}

                    if _pod_names:
                        # Tab list = regular PODs + qualifying Super Pod (SAM) keys.
                        # Kept separate from `_pod_names` (still used unchanged by the
                        # FTE Summary table above) so this is additive and low-risk.
                        _tab_pod_names = _pod_names + sorted(_super_pod_groups.keys())
                        _pod_tab_labels = [
                            f"🔗 {_n} (Super Pod)" if _n in _super_pod_groups else _n
                            for _n in _tab_pod_names
                        ]
                        _pod_tabs = st.tabs(_pod_tab_labels)
                        _wf_pod_all = {}   # accumulate {pod_name: df_pod_wf} for export
                        for _pt, _pod_name in zip(_pod_tabs, _tab_pod_names):
                            with _pt:
                                _is_super_pod = _pod_name in _super_pod_groups
                                if _is_super_pod:
                                    _pod_members = _super_pod_groups[_pod_name]['client'] or {_pod_name}
                                    _pod_members_hc_norm = {
                                        str(m).lower().replace(' ', '').strip()
                                        for m in _super_pod_groups[_pod_name]['hc']
                                    }
                                    st.caption(
                                        f"🔗 **Super Pod** — every POD in **{_pod_name}**'s full downline "
                                        f"(direct + indirect reports): {', '.join(sorted(_super_pod_groups[_pod_name]['hc']))}. "
                                        f"Each POD keeps its own separate tab too."
                                    )
                                else:
                                    _pod_members = {_pod_name}
                                    _pod_members_hc_norm = {str(_pod_name).lower().replace(' ', '').strip()}
                                _pod_rows = {}
                                _pod_hc   = {}
                                if _hc:
                                    _hbp = _hc['by_pod_role']
                                    # Normalize both sides: lowercase + strip spaces for matching
                                    def _norm_hc_pod(s):
                                        return str(s).lower().replace(' ', '').strip()
                                    _hbp_norm = _hbp['POD'].apply(_norm_hc_pod)
                                    _mask_p = _hbp_norm.isin(_pod_members_hc_norm)
                                    # Accumulate (not overwrite) — a Super Pod's mask can match
                                    # several rows for the SAME role (one per sub-pod member).
                                    for _, _hr in _hbp[_mask_p].iterrows():
                                        _pod_hc[_hr['Capacity Role']] = _pod_hc.get(_hr['Capacity Role'], 0) + int(_hr['HC'])

                                # Pre-compute POD clients for MRR and property lookups
                                _duc = st.session_state.get('df_clients_unique', pd.DataFrame())
                                if 'POD' in _cli_df.columns and 'Client' in _cli_df.columns:
                                    _cli_pod_norm_p = (
                                        _cli_df['POD'].fillna('').astype(str).str.strip()
                                        .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                                    )
                                    _pod_clients_lower = set(
                                        _cli_df[_cli_pod_norm_p.isin(_pod_members)]['Client']
                                        .dropna().astype(str).str.strip().str.lower().unique()
                                    )
                                else:
                                    _pod_clients_lower = set()

                                # Pre-compute POD-level property / ticket / AHT from raw data
                                # Normalize df_clean POD values the same way as df_resumen
                                # (NaN → 'No POD', string 'nan'/'none'/'' → 'No POD') before filtering
                                if not _df_raw.empty and 'POD' in _df_raw.columns:
                                    _raw_pod_norm = _df_raw['POD'].fillna('').astype(str).str.strip()
                                    _raw_pod_norm = _raw_pod_norm.where(
                                        ~_raw_pod_norm.str.lower().isin({'nan', 'none', ''}), 'No POD'
                                    )
                                    _pdf_raw = _df_raw[_raw_pod_norm.isin(_pod_members)]
                                else:
                                    _pdf_raw = pd.DataFrame()
                                if not _pdf_raw.empty:
                                    _p_client_snap = _pdf_raw.groupby('client_name', as_index=False).agg({
                                        c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                                        if c in _pdf_raw.columns
                                    })
                                    _p_res_prop_count  = int(_safe_num(_p_client_snap.get('Res Prop', 0)).sum())
                                    _p_comm_prop_count = int(_safe_num(_p_client_snap.get('Commercial Properties', 0)).sum())
                                    _p_prop_count      = _p_res_prop_count + _p_comm_prop_count
                                    _p_res_door_count  = int(_safe_num(_p_client_snap.get('Res doors', 0)).sum())
                                    _p_comm_door_count = int(_safe_num(_p_client_snap.get('Commercial Doors', 0)).sum())
                                    _p_door_count      = _p_res_door_count + _p_comm_door_count
                                    _p_sqft_count      = int(_safe_num(_p_client_snap.get('SQFT Commercial', 0)).sum())
                                else:
                                    _p_res_prop_count = _p_comm_prop_count = _p_prop_count = 0
                                    _p_res_door_count = _p_comm_door_count = _p_door_count = _p_sqft_count = 0

                                _pm_all  = _pod_df[_pod_df['POD'].isin(_pod_members) & (_pod_df['Required Role'] == '>>> POD TOTAL')]
                                _proles_all = _pod_df[_pod_df['POD'].isin(_pod_members) & (_pod_df['Required Role'] != '>>> POD TOTAL')]

                                for i, mes_str in enumerate(meses_proyeccion):
                                    if i >= len(_exec): break
                                    _wdays = st.session_state.get('calc_data',{}).get('dict_workable_days',{})
                                    wdays  = _wdays.get(i, 21)
                                    c_base_col = f"M{i+1} ({mes_str}) - Base Hours"
                                    c_fte_col  = f"M{i+1} ({mes_str}) - Final FTEs"
                                    c_save_col = f"M{i+1} ({mes_str}) - Auto Saving (Hrs)"
                                    c_fin_col  = f"M{i+1} ({mes_str}) - Final Hours"
                                    c_plus_col = f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"
                                    c_minus_col= f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"

                                    _pm     = _pm_all
                                    _proles = _proles_all

                                    p_base  = float(_pm[c_base_col].sum()) if c_base_col  in _pm.columns else 0
                                    p_auto  = float(_pm[c_save_col].sum()) if c_save_col  in _pm.columns else 0
                                    p_fin   = float(_pm[c_fin_col].sum())  if c_fin_col   in _pm.columns else 0
                                    p_fte   = float(_pm[c_fte_col].sum())  if c_fte_col   in _pm.columns else 0
                                    p_plus  = float(_pm[c_plus_col].sum()) if c_plus_col  in _pm.columns else 0
                                    p_minus = float(_pm[c_minus_col].sum())if c_minus_col in _pm.columns else 0

                                    def _prole_fte(role_name):
                                        _r = _proles[_proles['Required Role'] == role_name]
                                        return float(_r[c_fte_col].sum()) if c_fte_col in _r.columns else 0

                                    # Dynamic HC: compute FTE for this POD for this month's boundaries
                                    _pd_mes_date = today + relativedelta(months=_month_offsets[i])
                                    _pd_m_start  = pd.Timestamp(_pd_mes_date.replace(day=1).date())
                                    _pd_m_end    = pd.Timestamp((_pd_m_start + relativedelta(months=1) - relativedelta(days=1)).date())
                                    _dyn_pod_emp = [
                                        e for e in (_hc.get('employees') or [])
                                        if str(e['pod']).lower().replace(' ', '').strip() in _pod_members_hc_norm
                                    ] if _hc else []
                                    if _dyn_pod_emp:
                                        _dyn_p_hc = _compute_dynamic_hc(_dyn_pod_emp, _pd_m_start, _pd_m_end)
                                        hc_p_acc1 = _dyn_p_hc.get('Accountant I',       0.0) or None
                                        hc_p_acc2 = _dyn_p_hc.get('Accountant II',      0.0) or None
                                        hc_p_gen  = _dyn_p_hc.get('General Accountant', 0.0) or None
                                        hc_p_sr   = _dyn_p_hc.get('Sr. Accountant',     0.0) or None
                                        hc_p_mgr  = (_dyn_p_hc.get('Acct. Manager', 0.0)
                                                     + _dyn_p_hc.get('Principal Accountant', 0.0)
                                                     + _dyn_p_hc.get('Sr. Acct. Manager', 0.0))
                                        hc_p_tot  = (hc_p_acc1 or 0) + (hc_p_acc2 or 0) + (hc_p_gen or 0) + (hc_p_sr or 0) or None
                                    else:
                                        # Fallback to static _pod_hc
                                        hc_p_acc1 = _pod_hc.get('Accountant I')
                                        hc_p_acc2 = _pod_hc.get('Accountant II')
                                        hc_p_gen  = _pod_hc.get('General Accountant')
                                        hc_p_sr   = _pod_hc.get('Sr. Accountant')
                                        hc_p_tot  = sum(
                                            v for k, v in _pod_hc.items() if k != 'Other'
                                        ) or None
                                        _p_mgr_by_pod = _hc.get('mgr_by_pod', {}) if _hc else {}
                                        _p_mgr_norm   = {
                                            str(k).lower().replace(' ', '').strip(): int(v)
                                            for k, v in _p_mgr_by_pod.items()
                                        }
                                        # Sum across members — a Super Pod's mgr count is split
                                        # across its sub-pod keys in mgr_by_pod.
                                        hc_p_mgr = sum(_p_mgr_norm.get(_n, 0) for _n in _pod_members_hc_norm)
                                    d_pod     = round(hc_p_tot - p_fte, 2) if hc_p_tot is not None else None
                                    d_p_acc1  = round(hc_p_acc1 - _prole_fte('Accountant I'),       2) if hc_p_acc1 is not None else None
                                    d_p_acc2  = round(hc_p_acc2 - _prole_fte('Accountant II'),      2) if hc_p_acc2 is not None else None
                                    # actual HC counts GA II inside General Accountant -> compare against GA + GA II required
                                    d_p_gen   = round(hc_p_gen  - (_prole_fte('General Accountant') + _prole_fte(GA2_ROLE)), 2) if hc_p_gen  is not None else None
                                    d_p_sr    = round(hc_p_sr   - _prole_fte('Sr. Accountant'),     2) if hc_p_sr   is not None else None

                                    # POD MRR: sum active clients belonging to this POD (with door count variation applied)
                                    _pod_mrr = 0.0
                                    if not _duc.empty and _pod_clients_lower and 'MRR' in _duc.columns:
                                        mes_date = today + relativedelta(months=_month_offsets[i])
                                        _start_m = pd.Timestamp(mes_date.replace(day=1).date())
                                        _end_m   = pd.Timestamp((_start_m + relativedelta(months=1) - relativedelta(days=1)).date())
                                        _m_pod_mrr = (
                                            (_duc['Go Live'].isna() | (_duc['Go Live'] <= _end_m)) &
                                            (_duc['Final Service Date'].isna() | (_duc['Final Service Date'] >= _start_m)) &
                                            (_duc['client_name'].astype(str).str.strip().str.lower().isin(_pod_clients_lower))
                                        )
                                        _pod_mrr = _mrr_sum_with_dc(_duc, _m_pod_mrr, i)

                                    _rev_per_hc = _pod_mrr / hc_p_tot if (hc_p_tot and hc_p_tot > 0) else None

                                    _p_cap_cost = (
                                        float(_prole_fte('Accountant I')       or 0) * cost_acc1 +
                                        float(_prole_fte('Accountant II')      or 0) * cost_acc2 +
                                        float(_prole_fte('General Accountant') or 0) * cost_gen  +
                                        float(_prole_fte(GA2_ROLE)             or 0) * cost_ga2  +
                                        float(_prole_fte('Sr. Accountant')     or 0) * cost_sr
                                    )
                                    _p_cap_margin     = float(_pod_mrr or 0) - _p_cap_cost
                                    _p_cap_margin_pct = (_p_cap_margin / float(_pod_mrr) * 100) if _pod_mrr and float(_pod_mrr) != 0 else None
                                    if hc_p_tot is not None:
                                        _p_exp_cost = (
                                            float(hc_p_acc1 or 0) * cost_acc1 +
                                            float(hc_p_acc2 or 0) * cost_acc2 +
                                            float(hc_p_gen  or 0) * cost_gen  +
                                            float(hc_p_sr   or 0) * cost_sr
                                        )
                                        _p_exp_margin     = float(_pod_mrr or 0) - _p_exp_cost
                                        _p_exp_margin_pct = (_p_exp_margin / float(_pod_mrr) * 100) if _pod_mrr and float(_pod_mrr) != 0 else None
                                    else:
                                        _p_exp_cost = _p_exp_margin = _p_exp_margin_pct = None

                                    # New/churn hours and MRR from pre-computed stores — summed
                                    # across all members (these stores are keyed by the client-side
                                    # POD name, one entry per real sub-pod).
                                    _pod_churn_st  = st.session_state.final_dashboards.get('pod_churn',   {}).get(mes_str, {})
                                    _pod_newh_st   = st.session_state.final_dashboards.get('pod_new_hrs', {}).get(mes_str, {})
                                    _pod_newmrr_st = st.session_state.final_dashboards.get('pod_new_mrr',   {}).get(mes_str, {})
                                    _pod_chmrr_st  = st.session_state.final_dashboards.get('pod_churn_mrr', {}).get(mes_str, {})
                                    _p_churn_hrs  = sum(_pod_churn_st.get(_m, 0.0)  for _m in _pod_members)
                                    _p_new_hrs    = sum(_pod_newh_st.get(_m, 0.0)   for _m in _pod_members)
                                    _p_new_mrr    = sum(_pod_newmrr_st.get(_m, 0.0) for _m in _pod_members)
                                    _p_churn_mrr  = sum(_pod_chmrr_st.get(_m, 0.0)  for _m in _pod_members)

                                    # Productive hours for this POD — use cascade-accumulated
                                    # per-POD data (covers AI-only PODs not in df_resumen_base),
                                    # falling back to df_resumen_base per member and summing —
                                    # a Super Pod's members can be a mix of both sources.
                                    _pod_prod_store = st.session_state.get('calc_data', {}).get('pod_prod_hrs', {})
                                    _c_prod_pod = f"M{i+1} ({mes_str}) - Productive Hours"
                                    _rb_pod = st.session_state.get('calc_data', {}).get('df_resumen_base', pd.DataFrame())
                                    _rb_pod_norm = (
                                        _rb_pod['POD'].fillna('').astype(str).str.strip()
                                        .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                                    ) if (not _rb_pod.empty and 'POD' in _rb_pod.columns) else None
                                    _found_any_prod_src = False
                                    p_prod_hrs = 0.0
                                    for _m in _pod_members:
                                        if _pod_prod_store and _m in _pod_prod_store:
                                            p_prod_hrs += float(_pod_prod_store[_m].get(i, 0.0))
                                            _found_any_prod_src = True
                                        elif _rb_pod_norm is not None and _c_prod_pod in _rb_pod.columns:
                                            p_prod_hrs += float(_rb_pod[_rb_pod_norm == _m][_c_prod_pod].sum())
                                            _found_any_prod_src = True
                                    if not _found_any_prod_src:
                                        p_prod_hrs = p_fin  # last resort: no shrinkage shown

                                    # Use p_fin (Final Hours) as the total so shrinkage is correct
                                    # for both baseline clients (p_fin ≈ p_base) and AI-only PODs
                                    # (p_base = 0, but p_fin = correct post-auto total)
                                    _p_shrinkage_hrs = p_fin - p_prod_hrs

                                    col = mes_str
                                    _pod_rows.setdefault("━ Required Hours",               {})[col] = _fmt(p_fin, 'n')
                                    _pod_rows.setdefault("  Current Customer Hours",       {})[col] = _fmt(p_prod_hrs, 'n')
                                    _pod_rows.setdefault("  Shrinkage (Hrs)",              {})[col] = _fmt(_p_shrinkage_hrs if _p_shrinkage_hrs > 0 else None, 'n')
                                    _pod_rows.setdefault("  (+) New Customer Hours",       {})[col] = _fmt(_p_new_hrs if _p_new_hrs > 0 else None, 'n')
                                    _pod_rows.setdefault("  (-) Confirmed Churn (Hrs)",    {})[col] = _fmt(_p_churn_hrs if _p_churn_hrs > 0 else None, 'n')
                                    _pod_rows.setdefault("  (-) Automations",              {})[col] = _fmt(p_auto if p_auto else None, 'n')
                                    _pod_rows.setdefault("  (+) Manual Adjustments",       {})[col] = _fmt(p_plus - p_minus if (p_plus - p_minus) != 0 else None, 'n')
                                    _p_cap_prod = (p_prod_hrs / p_fin * 100) if p_fin and p_fin > 0 else 0
                                    _p_act_hc_prod = (
                                        (float(hc_p_acc1 or 0) * util_acc1 +
                                         float(hc_p_acc2 or 0) * util_acc1 +
                                         float(hc_p_gen  or 0) * util_gen  +
                                         float(hc_p_sr   or 0) * util_sr)
                                        / float(hc_p_tot) * 100
                                    ) if hc_p_tot and float(hc_p_tot) > 0 else None
                                    _pod_rows.setdefault("(/) Capacity Productivity",      {})[col] = _fmt(_p_cap_prod, '%')
                                    _pod_rows.setdefault("(/) Shrinkage (%)",              {})[col] = _fmt(100 - _p_cap_prod if p_fin > 0 else None, '%')
                                    _pod_rows.setdefault("(/) Actual HC Productivity",     {})[col] = _fmt(_p_act_hc_prod, '%')
                                    _pod_rows.setdefault("━ Required HC (FTEs)",           {})[col] = _fmt(p_fte, 'fte')
                                    _pod_rows.setdefault("  · Accountant I",               {})[col] = _fmt(_prole_fte('Accountant I'), 'fte')
                                    _pod_rows.setdefault("  · Accountant II",              {})[col] = _fmt(_prole_fte('Accountant II'), 'fte')
                                    _pod_rows.setdefault("  · General Accountant",         {})[col] = _fmt(_prole_fte('General Accountant'), 'fte')
                                    _pod_rows.setdefault("  · General Accountant II",      {})[col] = _fmt(_prole_fte(GA2_ROLE), 'fte')
                                    _pod_rows.setdefault("  · Sr. Accountant",             {})[col] = _fmt(_prole_fte('Sr. Accountant'), 'fte')
                                    _pod_rows.setdefault("━ Actual HC (Report)",           {})[col] = _fmt(hc_p_tot, 'fte')
                                    _pod_rows.setdefault("  · Accountant I (actual)",      {})[col] = _fmt(hc_p_acc1, 'fte')
                                    _pod_rows.setdefault("  · Accountant II (actual)",     {})[col] = _fmt(hc_p_acc2, 'fte')
                                    _pod_rows.setdefault("  · General Acc. (actual)",      {})[col] = _fmt(hc_p_gen, 'fte')
                                    _pod_rows.setdefault("  · Sr. Accountant (actual)",    {})[col] = _fmt(hc_p_sr, 'fte')
                                    _pod_rows.setdefault("  · Managers (actual)",          {})[col] = _fmt(hc_p_mgr if _hc else None, 'fte')
                                    _pod_rows.setdefault("━ HC Δ (Actual − Required)",     {})[col] = _fmt(d_pod, 'dec')
                                    _pod_rows.setdefault("  · Δ Accountant I",             {})[col] = _fmt(d_p_acc1, 'dec')
                                    _pod_rows.setdefault("  · Δ Accountant II",            {})[col] = _fmt(d_p_acc2, 'dec')
                                    _pod_rows.setdefault("  · Δ General Accountant",       {})[col] = _fmt(d_p_gen, 'dec')
                                    _pod_rows.setdefault("  · Δ Sr. Accountant",           {})[col] = _fmt(d_p_sr, 'dec')
                                    # Tasks HC delta — executor roles only (AC1 + AC2 + GA)
                                    _p_tasks_req_v   = (_prole_fte('Accountant I') or 0) + (_prole_fte('Accountant II') or 0) + (_prole_fte('General Accountant') or 0) + (_prole_fte(GA2_ROLE) or 0)
                                    _p_tasks_hired_v = ((hc_p_acc1 or 0) + (hc_p_acc2 or 0) + (hc_p_gen or 0)) if hc_p_acc1 is not None else None
                                    _p_tasks_delta_v = (_p_tasks_hired_v - _p_tasks_req_v) if _p_tasks_hired_v is not None else None
                                    _pod_rows.setdefault("━ Tasks HC Required",            {})[col] = _fmt(_p_tasks_req_v, 'fte')
                                    _pod_rows.setdefault("━ Tasks HC Hired",               {})[col] = _fmt(_p_tasks_hired_v, 'fte')
                                    _pod_rows.setdefault("━ Δ Tasks HC (Over/Under)",      {})[col] = _fmt(_p_tasks_delta_v, 'dec')
                                    _pod_rows.setdefault("━ MRR ($)",                      {})[col] = _fmt(_pod_mrr, '$')
                                    _pod_rows.setdefault("  (+) New MRR ($)",              {})[col] = _fmt(_p_new_mrr if _p_new_mrr > 0 else None, '$')
                                    _pod_rows.setdefault("  (-) Churn MRR ($)",            {})[col] = _fmt(_p_churn_mrr if _p_churn_mrr > 0 else None, '$')
                                    _pod_rows.setdefault("  Revenue / HC ($)",             {})[col] = _fmt(_rev_per_hc, '$')
                                    _pod_rows.setdefault("━ Cost & Margin",               {})[col] = _fmt(_p_exp_margin_pct, '%')
                                    _pod_rows.setdefault("  Capacity Cost ($)",            {})[col] = _fmt(_p_cap_cost, '$')
                                    _pod_rows.setdefault("  Capacity Margin ($)",          {})[col] = _fmt(_p_cap_margin, '$')
                                    _pod_rows.setdefault("  Capacity Margin (%)",          {})[col] = _fmt(_p_cap_margin_pct, '%')
                                    _pod_rows.setdefault("  Expected Cost ($)",            {})[col] = _fmt(_p_exp_cost, '$')
                                    _pod_rows.setdefault("  Expected Margin ($)",          {})[col] = _fmt(_p_exp_margin, '$')
                                    _pod_rows.setdefault("  Expected Margin (%)",          {})[col] = _fmt(_p_exp_margin_pct, '%')
                                    # Per-month learning-curve-aware AHT and split ticket counts
                                    # Filter to clients active in this month (Go Live ≤ end, FSD ≥ start or missing)
                                    _paht_sm  = pd.Timestamp((today + relativedelta(months=_month_offsets[i])).replace(day=1).date())
                                    _paht_em  = pd.Timestamp((_paht_sm + relativedelta(months=1) - relativedelta(days=1)).date())
                                    if not _pdf_raw.empty:
                                        _paht_gl_all  = pd.to_datetime(_pdf_raw.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                        _paht_fsd_all = pd.to_datetime(_pdf_raw.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                        _paht_active  = (
                                            (_paht_gl_all.isna()  | (_paht_gl_all  <= _paht_em)) &
                                            (_paht_fsd_all.isna() | (_paht_fsd_all >= _paht_sm))
                                        )
                                        _pdf_m = _pdf_raw[_paht_active].copy()
                                    else:
                                        _pdf_m = _pdf_raw
                                    if not _pdf_m.empty and 'Go Live' in _pdf_m.columns:
                                        _paht_gl  = pd.to_datetime(_pdf_m['Go Live'], errors='coerce')
                                        _paht_hgl = _paht_gl.notna()
                                        _paht_glf = _paht_gl.fillna(_paht_sm)
                                        _paht_md  = np.where(_paht_hgl,
                                            (_paht_sm.year  - _paht_glf.dt.year)  * 12 +
                                            (_paht_sm.month - _paht_glf.dt.month), 999)
                                        _paht_sm0 = _lc_short_m0(_pdf_m['Go Live'].values)
                                        _paht_lc = np.select(
                                            [~_paht_hgl,
                                             (_paht_md==0),
                                             (_paht_md==1)&~_paht_sm0,
                                             (_paht_md==1)&_paht_sm0,
                                             (_paht_md==2)&~_paht_sm0,
                                             (_paht_md==2)&_paht_sm0,
                                             (_paht_md==3)&_paht_sm0],
                                            [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0)
                                    else:
                                        _paht_lc = np.ones(len(_pdf_m)) if not _pdf_m.empty else np.array([1.0])
                                    _paht_ptix = _safe_num(_pdf_m.get('Closed tickets with Proc time', 0)) if not _pdf_m.empty else pd.Series([0.0])
                                    _paht_rtix = _safe_num(_pdf_m.get('Closed tickets with rev time',  0)) if not _pdf_m.empty else pd.Series([0.0])
                                    _paht_pa   = _safe_num(_pdf_m.get('>>> FINAL Capacity Proc AHT',   0)) if not _pdf_m.empty else pd.Series([0.0])
                                    _paht_ra   = _safe_num(_pdf_m.get('>>> FINAL Capacity Rev AHT',    0)) if not _pdf_m.empty else pd.Series([0.0])
                                    _p_proc_tix = int(_paht_ptix.sum())
                                    _p_rev_tix  = int(_paht_rtix.sum())
                                    _p_tot_tix2 = _p_proc_tix + _p_rev_tix
                                    _p_avg_aht  = (
                                        (_paht_ptix * _paht_pa * _paht_lc).sum() +
                                        (_paht_rtix * _paht_ra * _paht_lc).sum()
                                    ) / _p_tot_tix2 if _p_tot_tix2 > 0 else 0.0
                                    # Active client count for this POD this month
                                    _p_cli_count = 0
                                    if not _duc.empty and _pod_clients_lower and 'client_name' in _duc.columns:
                                        _pcl_gl  = pd.to_datetime(_duc.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                        _pcl_fsd = pd.to_datetime(_duc.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                        _pcl_mask = (
                                            (_pcl_gl.isna()  | (_pcl_gl  <= _paht_em)) &
                                            (_pcl_fsd.isna() | (_pcl_fsd >= _paht_sm)) &
                                            (_duc['client_name'].astype(str).str.strip().str.lower().isin(_pod_clients_lower))
                                        )
                                        _p_cli_count = int(_pcl_mask.sum())
                                    # ── Per-month properties/doors/sqft (active clients only) ──
                                    if not _pdf_m.empty:
                                        _pm_snap = _pdf_m.groupby('client_name', as_index=False).agg({
                                            c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                                            if c in _pdf_m.columns
                                        })
                                        _p_res_prop_count  = int(_safe_num(_pm_snap.get('Res Prop', pd.Series(dtype=float))).sum())
                                        _p_comm_prop_count = int(_safe_num(_pm_snap.get('Commercial Properties', pd.Series(dtype=float))).sum())
                                        _p_prop_count      = _p_res_prop_count + _p_comm_prop_count
                                        _p_res_door_count  = int(_safe_num(_pm_snap.get('Res doors', pd.Series(dtype=float))).sum())
                                        _p_comm_door_count = int(_safe_num(_pm_snap.get('Commercial Doors', pd.Series(dtype=float))).sum())
                                        _p_door_count      = _p_res_door_count + _p_comm_door_count
                                        _p_sqft_count      = int(_safe_num(_pm_snap.get('SQFT Commercial', pd.Series(dtype=float))).sum())
                                    else:
                                        _p_res_prop_count = _p_comm_prop_count = _p_prop_count = 0
                                        _p_res_door_count = _p_comm_door_count = _p_door_count = _p_sqft_count = 0
                                    _pod_rows.setdefault("━ Property Count",               {})[col] = _fmt(_p_prop_count, 'n')
                                    _pod_rows.setdefault("  Res Properties",               {})[col] = _fmt(_p_res_prop_count if _p_res_prop_count else None, 'n')
                                    _pod_rows.setdefault("  Comm Properties",              {})[col] = _fmt(_p_comm_prop_count if _p_comm_prop_count else None, 'n')
                                    _pod_rows.setdefault("  Client Count",                 {})[col] = _fmt(_p_cli_count, 'n')
                                    _pod_rows.setdefault("  Res Doors",                    {})[col] = _fmt(_p_res_door_count if _p_res_door_count else None, 'n')
                                    _pod_rows.setdefault("  Comm Doors",                   {})[col] = _fmt(_p_comm_door_count if _p_comm_door_count else None, 'n')
                                    _pod_rows.setdefault("  SQFT (Comm)",                  {})[col] = _fmt(_p_sqft_count if _p_sqft_count else None, 'n')
                                    _pod_rows.setdefault("  Tickets to Process",           {})[col] = _fmt(_p_proc_tix, 'n')
                                    _pod_rows.setdefault("  Tickets to Review",            {})[col] = _fmt(_p_rev_tix,  'n')
                                    _pod_rows.setdefault("  AHT (min)",                    {})[col] = _fmt(_p_avg_aht, 'dec')
                                    _pod_rows.setdefault("━ Working Days",                 {})[col] = _fmt(wdays, 'n')
                                    _pod_rows.setdefault("  Holidays",                     {})[col] = _fmt(holidays_per_month.get(mes_str, 0), 'n')

                                df_pod_wf = pd.DataFrame(_pod_rows, index=[m for m in meses_proyeccion if m in list(_pod_rows.get("━ Required Hours",{}).keys())]).T
                                df_pod_wf.index.name = ""
                                _wf_pod_all[_pod_name] = df_pod_wf   # cache for export

                                # Collapsible groups for POD table (mirrors Overall)
                                _pod_grp_defs = {
                                    "━ Required Hours":           ["  Current Customer Hours", "  Shrinkage (Hrs)", "  (+) New Customer Hours", "  (-) Confirmed Churn (Hrs)", "  (-) Automations", "  (+) Manual Adjustments"],
                                    "━ Required HC (FTEs)":       ["  · Accountant I", "  · Accountant II", "  · General Accountant", "  · General Accountant II", "  · Sr. Accountant"],
                                    "━ Actual HC (Report)":       ["  · Accountant I (actual)", "  · Accountant II (actual)", "  · General Acc. (actual)", "  · Sr. Accountant (actual)", "  · Managers (actual)"],
                                    "━ HC Δ (Actual − Required)": ["  · Δ Accountant I", "  · Δ Accountant II", "  · Δ General Accountant", "  · Δ Sr. Accountant"],
                                    "━ MRR ($)":                  ["  (+) New MRR ($)", "  (-) Churn MRR ($)", "  Revenue / HC ($)"],
                                    "━ Cost & Margin":            ["  Capacity Cost ($)", "  Capacity Margin ($)", "  Capacity Margin (%)",
                                                                   "  Expected Cost ($)", "  Expected Margin ($)", "  Expected Margin (%)"],
                                    "━ Property Count":           ["  Res Properties", "  Comm Properties", "  Client Count", "  Res Doors", "  Comm Doors", "  SQFT (Comm)"],
                                    "━ Working Days":             ["  Holidays"],
                                }
                                for _gh in _pod_grp_defs:
                                    if f"_pod_exp_{_pod_name}_{_gh}" not in st.session_state:
                                        st.session_state[f"_pod_exp_{_pod_name}_{_gh}"] = False  # collapsed by default

                                @st.fragment
                                def _pod_table_fragment(df_pod_wf=df_pod_wf, pod_name=_pod_name, pod_grp_defs=_pod_grp_defs):
                                    _short = lambda s: s.replace("━ ", "").replace(" (FTEs)", "").replace(" ($)", "").replace(" (Report)", "")
                                    _ca_col, _ea_col, *_grp_cols = st.columns([1, 1] + [1] * len(pod_grp_defs))
                                    if _ca_col.button("▶ Collapse All", key=f"_pod_collapse_{pod_name}", use_container_width=True):
                                        for _gh in pod_grp_defs:
                                            st.session_state[f"_pod_exp_{pod_name}_{_gh}"] = False
                                        st.rerun(scope="fragment")
                                    if _ea_col.button("► Expand All", key=f"_pod_expand_{pod_name}", use_container_width=True):
                                        for _gh in pod_grp_defs:
                                            st.session_state[f"_pod_exp_{pod_name}_{_gh}"] = True
                                        st.rerun(scope="fragment")
                                    for _ci, (_gh, _drs) in enumerate(pod_grp_defs.items()):
                                        _ek = f"_pod_exp_{pod_name}_{_gh}"
                                        _icon = "▼" if st.session_state.get(_ek, False) else "▶"
                                        if _grp_cols[_ci].button(f"{_icon} {_short(_gh)}", key=f"_podbtn_{pod_name}_{_ci}", use_container_width=True):
                                            st.session_state[_ek] = not st.session_state.get(_ek, False)
                                            st.rerun(scope="fragment")
                                    _all_detail = {_r for _drs in pod_grp_defs.values() for _r in _drs}
                                    _visible = []
                                    for _r in df_pod_wf.index:
                                        if _r in _all_detail:
                                            for _gh, _drs in pod_grp_defs.items():
                                                if _r in _drs and st.session_state.get(f"_pod_exp_{pod_name}_{_gh}", False):
                                                    _visible.append(_r)
                                                    break
                                        else:
                                            _visible.append(_r)
                                    _h = min(700, len(_visible) * 35 + 42)
                                    st.dataframe(_r2(df_pod_wf.loc[_visible]), use_container_width=True, height=_h)

                                _pod_table_fragment()
                    else:
                        st.info("No POD data available.")
                    # Persist all pod waterfalls for Excel export
                    st.session_state['_wf_pod_all_export'] = _wf_pod_all

                if _dash_level in ('overall', 'pod', 'sr'):
                    st.divider()
                    st.markdown("#### Sr. Accountant Level")
                    _has_sr_col = 'Sr. Accountant' in _cli_df.columns

                    if not _has_sr_col or _cli_df['Sr. Accountant'].eq('').all():
                        st.info("Sr. Accountant column not found in the data. Make sure your capacity file includes a 'Sr. Accountant' column.")
                    else:
                        _all_srs = sorted(
                            _cli_df['Sr. Accountant'].dropna()
                            .astype(str).replace('', pd.NA).dropna().unique().tolist()
                        )
                        if not _all_srs:
                            st.info("No Sr. Accountant values found in the current dataset.")
                        else:
                            _sel_sr = st.selectbox(
                                "Select Sr. Accountant",
                                options=_all_srs,
                                key="ov_sr_selectbox"
                            )

                            _sr_sel_df = _cli_df[_cli_df['Sr. Accountant'].astype(str) == _sel_sr]

                            # ── Waterfall for selected Sr. — full fields matching POD view ─────────
                            _sr_rows = {}

                            # HC for this Sr. from the HC report (direct reports)
                            # Sr. Accountant column may store email OR name — try all lookup keys
                            _sr_hc_data = {}
                            if _hc:
                                _sr_hc_data = (
                                    _hc.get('by_sr_email', {}).get(str(_sel_sr).strip().lower())   # email match (primary)
                                    or _hc.get('by_lead_email', {}).get(str(_sel_sr).strip().lower())  # lead GA / GA II with reports
                                    or _hc.get('by_sr',      {}).get(_sel_sr)                       # exact name match
                                    or _hc.get('by_sr_norm', {}).get(_norm_name(_sel_sr))           # normalized name match
                                    or {}
                                )
                            hc_sr_tot  = _sr_hc_data.get('total', None) or None
                            _sr_by_role = _sr_hc_data.get('by_role', {})
                            hc_sr_mgr   = int(_sr_hc_data.get('managers', 0) or 0) if _sr_hc_data else None

                            # ── Direct reports label + debug table ────────────────────────
                            if _sr_hc_data:
                                _dr_cnt = _sr_hc_data.get('dr_total', hc_sr_tot - 1 if hc_sr_tot else 0)
                                _lbl_parts = [f"**{_dr_cnt} direct report{'s' if _dr_cnt != 1 else ''}**"]
                                for _rl, _cnt in [
                                    ('Accountant I',       _sr_by_role.get('Accountant I', 0)),
                                    ('Accountant II',      _sr_by_role.get('Accountant II', 0)),
                                    ('General Accountant', _sr_by_role.get('General Accountant', 0)),
                                ]:
                                    if _cnt: _lbl_parts.append(f"{_rl}: {int(_cnt)}")
                                st.caption("  ·  ".join(_lbl_parts))
                            elif _hc:
                                st.caption("⚠️ No HC data matched for this Sr. — check debug table below.")

                            # Temporary debug: show all Srs and their DR counts from HC file
                            with st.expander("🔍 [DEBUG] All Sr. Accountants — Direct Reports from HC file", expanded=False):
                                _by_sr_dbg = (_hc or {}).get('by_sr_email', {})
                                if _by_sr_dbg:
                                    _dbg_rows = sorted([
                                        {
                                            'Email (HC key)': _em,
                                            'Name (HC file)': v.get('email', _em),  # email stored in data
                                            'DRs only': v.get('dr_total', 0),
                                            'Total (incl. Sr.)': v.get('total', 0),
                                            'AccI': v['by_role'].get('Accountant I', 0),
                                            'AccII': v['by_role'].get('Accountant II', 0),
                                            'GenAcc': v['by_role'].get('General Accountant', 0),
                                            'Sr. (self)': v['by_role'].get('Sr. Accountant', 0),
                                        }
                                        for _em, v in _by_sr_dbg.items()
                                    ], key=lambda x: x['Email (HC key)'])
                                    st.caption(f"HC file: {len(_dbg_rows)} Sr. Accountants · "
                                               f"Total DRs: {sum(r['DRs only'] for r in _dbg_rows)} · "
                                               f"Selected Sr. key: `{str(_sel_sr).strip().lower()}`")
                                    st.dataframe(pd.DataFrame(_dbg_rows), use_container_width=True, hide_index=True)
                                else:
                                    st.warning("No by_sr_email data found. Reload the HC file.")
                                    if _hc:
                                        st.code(f"by_sr keys (first 5): {list((_hc.get('by_sr') or {}).keys())[:5]}")
                            # At Sr. level: total = direct reports + 1 (the Sr. themselves)
                            # Sr. Accountant row is always 1 (themselves); DRs are AccI/AccII/GenAcc
                            hc_sr_acc1 = float(_sr_by_role.get('Accountant I',       0)) if hc_sr_tot is not None else None
                            hc_sr_acc2 = float(_sr_by_role.get('Accountant II',      0)) if hc_sr_tot is not None else None
                            hc_sr_gen  = float(_sr_by_role.get('General Accountant', 0)) if hc_sr_tot is not None else None
                            hc_sr_sr   = 1.0                                               if hc_sr_tot is not None else None

                            # Property / ticket / AHT from raw data filtered to Sr.'s clients
                            _sr_clients_set = set(
                                _sr_sel_df['Client'].dropna().astype(str).str.strip().unique()
                            ) if 'Client' in _sr_sel_df.columns else set()
                            _sr_clients_lower = {c.lower() for c in _sr_clients_set}
                            _sr_raw = (
                                _df_raw[_df_raw['client_name'].astype(str).str.strip().str.lower().isin(_sr_clients_lower)]
                                if not _df_raw.empty and 'client_name' in _df_raw.columns else pd.DataFrame()
                            )
                            if not _sr_raw.empty:
                                _sr_snap = _sr_raw.groupby('client_name', as_index=False).agg({
                                    c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                                    if c in _sr_raw.columns
                                })
                                _sr_res_prop_count  = int(_safe_num(_sr_snap.get('Res Prop', 0)).sum())
                                _sr_comm_prop_count = int(_safe_num(_sr_snap.get('Commercial Properties', 0)).sum())
                                _srp_count          = _sr_res_prop_count + _sr_comm_prop_count
                                _sr_res_door_count  = int(_safe_num(_sr_snap.get('Res doors', 0)).sum())
                                _sr_comm_door_count = int(_safe_num(_sr_snap.get('Commercial Doors', 0)).sum())
                                _srd_count          = _sr_res_door_count + _sr_comm_door_count
                                _srs_count          = int(_safe_num(_sr_snap.get('SQFT Commercial', 0)).sum())
                            else:
                                _sr_res_prop_count = _sr_comm_prop_count = _srp_count = 0
                                _sr_res_door_count = _sr_comm_door_count = _srd_count = _srs_count = 0

                            _duc = st.session_state.get('df_clients_unique', pd.DataFrame())

                            for i, mes_str in enumerate(meses_proyeccion):
                                if i >= len(_exec): break
                                _wdays_sr = st.session_state.get('calc_data', {}).get('dict_workable_days', {})
                                wdays_sr  = _wdays_sr.get(i, 21)
                                c_fte_col  = f"M{i+1} ({mes_str}) - Final FTEs"
                                c_base_col = f"M{i+1} ({mes_str}) - Base Hours"
                                c_fin_col  = f"M{i+1} ({mes_str}) - Final Hours"
                                c_save_col = f"M{i+1} ({mes_str}) - Auto Saving (Hrs)"
                                c_plus_col = f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"
                                c_minus_col= f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"

                                def _srv(col): return float(_sr_sel_df[col].sum()) if col in _sr_sel_df.columns else 0.0
                                def _srole_fte(role):
                                    _s = _sr_sel_df[_sr_sel_df['Required Role'] == role] if 'Required Role' in _sr_sel_df.columns else pd.DataFrame()
                                    return float(_s[c_fte_col].sum()) if c_fte_col in _s.columns else 0.0

                                # MRR + new/churn for this Sr.'s clients
                                _sr_mrr = 0.0
                                _sr_new_hrs = 0.0
                                _sr_churn_hrs = 0.0
                                _sr_new_mrr = 0.0
                                _sr_churn_mrr = 0.0
                                if not _duc.empty and 'client_name' in _duc.columns and 'MRR' in _duc.columns:
                                    _mes_d = today + relativedelta(months=_month_offsets[i])
                                    _s_m   = pd.Timestamp(_mes_d.replace(day=1).date())
                                    _e_m   = pd.Timestamp((_s_m + relativedelta(months=1) - relativedelta(days=1)).date())
                                    _mask_active = (
                                        (_duc['Go Live'].isna()  | (_duc['Go Live'] <= _e_m)) &
                                        (_duc['Final Service Date'].isna() | (_duc['Final Service Date'] >= _s_m)) &
                                        (_duc['client_name'].isin(_sr_clients_set))
                                    )
                                    _sr_mrr = _mrr_sum_with_dc(_duc, _mask_active, i)
                                    # New clients going live this month
                                    _mask_new = (
                                        (_duc['Go Live'] >= _s_m) & (_duc['Go Live'] <= _e_m) &
                                        (_duc['client_name'].isin(_sr_clients_set))
                                    )
                                    _new_cli_names = set(_duc.loc[_mask_new, 'client_name'].astype(str).str.strip().str.lower())
                                    _new_rows = _sr_sel_df[_sr_sel_df['Client'].astype(str).str.strip().str.lower().isin(_new_cli_names)]
                                    _sr_new_hrs = 0.0  # reassigned below from c_base_col
                                    _sr_new_mrr = _mrr_sum_with_dc(_duc, _mask_new, i)
                                    # Churning clients this month
                                    _mask_churn = (
                                        (_duc['Final Service Date'] >= _s_m) & (_duc['Final Service Date'] <= _e_m) &
                                        (_duc['client_name'].isin(_sr_clients_set))
                                    )
                                    _churn_cli_names = set(_duc.loc[_mask_churn, 'client_name'].astype(str).str.strip().str.lower())
                                    _churn_rows = _sr_sel_df[_sr_sel_df['Client'].astype(str).str.strip().str.lower().isin(_churn_cli_names)]
                                    _sr_churn_hrs = 0.0  # reassigned below from c_base_col
                                    _sr_churn_mrr = _mrr_sum_with_dc(_duc, _mask_churn, i)

                                # Dynamic HC for this Sr. this month
                                _sr_mes_d   = today + relativedelta(months=_month_offsets[i])
                                _sr_m_start = pd.Timestamp(_sr_mes_d.replace(day=1).date())
                                _sr_m_end   = pd.Timestamp((_sr_m_start + relativedelta(months=1) - relativedelta(days=1)).date())
                                _sr_email   = str(_sr_hc_data.get('email', '')).strip().lower()
                                _dyn_sr_emp = [
                                    e for e in (_hc.get('employees') or [])
                                    if (e.get('manager_email', '') == _sr_email
                                        or e.get('email', '') == _sr_email)
                                ] if (_hc and _sr_email) else []
                                if _dyn_sr_emp:
                                    _dyn_sr_hc = _compute_dynamic_hc(_dyn_sr_emp, _sr_m_start, _sr_m_end)
                                    hc_sr_acc1 = _dyn_sr_hc.get('Accountant I',       0.0) or None
                                    hc_sr_acc2 = _dyn_sr_hc.get('Accountant II',      0.0) or None
                                    hc_sr_gen  = _dyn_sr_hc.get('General Accountant', 0.0) or None
                                    hc_sr_sr   = _dyn_sr_hc.get('Sr. Accountant',     0.0) or None
                                    hc_sr_mgr  = int(_dyn_sr_hc.get('Acct. Manager', 0.0)
                                                     + _dyn_sr_hc.get('Principal Accountant', 0.0)
                                                     + _dyn_sr_hc.get('Sr. Acct. Manager', 0.0))
                                    hc_sr_tot  = (hc_sr_acc1 or 0) + (hc_sr_acc2 or 0) + (hc_sr_gen or 0) + (hc_sr_sr or 0) or None
                                # (else: static hc_sr_tot / hc_sr_acc1 / etc. from before loop remain in effect)

                                d_sr_tot  = round(hc_sr_tot  - _srv(c_fte_col),          2) if hc_sr_tot  is not None else None
                                d_sr_acc1 = round(hc_sr_acc1 - _srole_fte('Accountant I'),       2) if hc_sr_acc1 is not None else None
                                d_sr_acc2 = round(hc_sr_acc2 - _srole_fte('Accountant II'),      2) if hc_sr_acc2 is not None else None
                                d_sr_gen  = round(hc_sr_gen  - (_srole_fte('General Accountant') + _srole_fte(GA2_ROLE)), 2) if hc_sr_gen  is not None else None
                                d_sr_sr   = round(hc_sr_sr   - _srole_fte('Sr. Accountant'),     2) if hc_sr_sr   is not None else None

                                _rev_sr   = _sr_mrr / hc_sr_tot if (hc_sr_tot and hc_sr_tot > 0) else None
                                _sr_cap_cost = (
                                    float(_srole_fte('Accountant I')       or 0) * cost_acc1 +
                                    float(_srole_fte('Accountant II')      or 0) * cost_acc2 +
                                    float(_srole_fte('General Accountant') or 0) * cost_gen  +
                                    float(_srole_fte(GA2_ROLE)             or 0) * cost_ga2  +
                                    float(_srole_fte('Sr. Accountant')     or 0) * cost_sr
                                )
                                _sr_cap_margin     = float(_sr_mrr or 0) - _sr_cap_cost
                                _sr_cap_margin_pct = (_sr_cap_margin / float(_sr_mrr) * 100) if _sr_mrr and float(_sr_mrr) != 0 else None
                                if hc_sr_tot is not None:
                                    _sr_exp_cost = (
                                        float(hc_sr_acc1 or 0) * cost_acc1 +
                                        float(hc_sr_acc2 or 0) * cost_acc2 +
                                        float(hc_sr_gen  or 0) * cost_gen  +
                                        1.0                    * cost_sr
                                    )
                                    _sr_exp_margin     = float(_sr_mrr or 0) - _sr_exp_cost
                                    _sr_exp_margin_pct = (_sr_exp_margin / float(_sr_mrr) * 100) if _sr_mrr and float(_sr_mrr) != 0 else None
                                else:
                                    _sr_exp_cost = _sr_exp_margin = _sr_exp_margin_pct = None
                                # Productive hours for this Sr.'s clients from df_resumen_base
                                _c_prod_sr = f"M{i+1} ({mes_str}) - Productive Hours"
                                _rb_sr = st.session_state.get('calc_data', {}).get('df_resumen_base', pd.DataFrame())
                                if not _rb_sr.empty and 'Client' in _rb_sr.columns and _c_prod_sr in _rb_sr.columns:
                                    _sr_prod_hrs = float(
                                        _rb_sr[_rb_sr['Client'].astype(str).str.strip().str.lower().isin(_sr_clients_lower)][_c_prod_sr].sum()
                                    )
                                else:
                                    _sr_prod_hrs = _srv(c_base_col)

                                _sr_new_hrs   = float(_new_rows[c_base_col].sum())   if c_base_col   in _new_rows.columns   else 0.0
                                _sr_churn_hrs = float(_churn_rows[c_base_col].sum()) if c_base_col in _churn_rows.columns else 0.0
                                _sr_shrinkage_hrs = _srv(c_base_col) - _sr_prod_hrs

                                col = mes_str
                                _sr_rows.setdefault("━ Required Hours",               {})[col] = _fmt(_srv(c_fin_col), 'n')
                                _sr_rows.setdefault("  Current Customer Hours",       {})[col] = _fmt(_sr_prod_hrs, 'n')
                                _sr_rows.setdefault("  Shrinkage (Hrs)",              {})[col] = _fmt(_sr_shrinkage_hrs if _sr_shrinkage_hrs > 0 else None, 'n')
                                _sr_rows.setdefault("  (+) New Customer Hours",       {})[col] = _fmt(_sr_new_hrs   if _sr_new_hrs   > 0 else None, 'n')
                                _sr_rows.setdefault("  (-) Confirmed Churn (Hrs)",    {})[col] = _fmt(_sr_churn_hrs if _sr_churn_hrs > 0 else None, 'n')
                                _sr_rows.setdefault("  (-) Automations",              {})[col] = _fmt(_srv(c_save_col) if _srv(c_save_col) else None, 'n')
                                _sr_rows.setdefault("  (+) Manual Adjustments",       {})[col] = _fmt(_srv(c_plus_col) - _srv(c_minus_col) if (_srv(c_plus_col) - _srv(c_minus_col)) != 0 else None, 'n')
                                _sr_cap_prod = (_sr_prod_hrs / _srv(c_fin_col) * 100) if _srv(c_fin_col) > 0 else 0
                                _sr_act_hc_prod = (
                                    (float(hc_sr_acc1 or 0) * util_acc1 +
                                     float(hc_sr_acc2 or 0) * util_acc1 +
                                     float(hc_sr_gen  or 0) * util_gen  +
                                     1.0                    * util_sr)
                                    / float(hc_sr_tot) * 100
                                ) if hc_sr_tot and float(hc_sr_tot) > 0 else None
                                _sr_rows.setdefault("(/) Capacity Productivity",      {})[col] = _fmt(_sr_cap_prod, '%')
                                _sr_rows.setdefault("(/) Shrinkage (%)",              {})[col] = _fmt(100 - _sr_cap_prod if _srv(c_fin_col) > 0 else None, '%')
                                _sr_rows.setdefault("(/) Actual HC Productivity",     {})[col] = _fmt(_sr_act_hc_prod, '%')
                                _sr_rows.setdefault("━ Required HC (FTEs)",           {})[col] = _fmt(_srv(c_fte_col), 'fte')
                                _sr_rows.setdefault("  · Accountant I",               {})[col] = _fmt(_srole_fte('Accountant I'), 'fte')
                                _sr_rows.setdefault("  · Accountant II",              {})[col] = _fmt(_srole_fte('Accountant II'), 'fte')
                                _sr_rows.setdefault("  · General Accountant",         {})[col] = _fmt(_srole_fte('General Accountant'), 'fte')
                                _sr_rows.setdefault("  · General Accountant II",      {})[col] = _fmt(_srole_fte(GA2_ROLE), 'fte')
                                _sr_rows.setdefault("  · Sr. Accountant",             {})[col] = _fmt(_srole_fte('Sr. Accountant'), 'fte')
                                _sr_rows.setdefault("━ Actual HC (Report)",           {})[col] = _fmt(hc_sr_tot, 'fte')
                                _sr_rows.setdefault("  · Accountant I (actual)",      {})[col] = _fmt(hc_sr_acc1, 'fte')
                                _sr_rows.setdefault("  · Accountant II (actual)",     {})[col] = _fmt(hc_sr_acc2, 'fte')
                                _sr_rows.setdefault("  · General Acc. (actual)",      {})[col] = _fmt(hc_sr_gen, 'fte')
                                _sr_rows.setdefault("  · Sr. Accountant (actual)",    {})[col] = _fmt(hc_sr_sr, 'fte')
                                _sr_rows.setdefault("  · Managers (actual)",          {})[col] = _fmt(hc_sr_mgr, 'fte')
                                _sr_rows.setdefault("━ HC Δ (Actual − Required)",     {})[col] = _fmt(d_sr_tot, 'dec')
                                _sr_rows.setdefault("  · Δ Accountant I",             {})[col] = _fmt(d_sr_acc1, 'dec')
                                _sr_rows.setdefault("  · Δ Accountant II",            {})[col] = _fmt(d_sr_acc2, 'dec')
                                _sr_rows.setdefault("  · Δ General Accountant",       {})[col] = _fmt(d_sr_gen, 'dec')
                                _sr_rows.setdefault("  · Δ Sr. Accountant",           {})[col] = _fmt(d_sr_sr, 'dec')
                                _sr_rows.setdefault("━ MRR ($)",                      {})[col] = _fmt(_sr_mrr, '$')
                                _sr_rows.setdefault("  (+) New MRR ($)",              {})[col] = _fmt(_sr_new_mrr   if _sr_new_mrr   > 0 else None, '$')
                                _sr_rows.setdefault("  (-) Churn MRR ($)",            {})[col] = _fmt(_sr_churn_mrr if _sr_churn_mrr > 0 else None, '$')
                                _sr_rows.setdefault("  Revenue / HC ($)",             {})[col] = _fmt(_rev_sr, '$')
                                _sr_rows.setdefault("━ Cost & Margin",               {})[col] = _fmt(_sr_exp_margin_pct, '%')
                                _sr_rows.setdefault("  Capacity Cost ($)",            {})[col] = _fmt(_sr_cap_cost, '$')
                                _sr_rows.setdefault("  Capacity Margin ($)",          {})[col] = _fmt(_sr_cap_margin, '$')
                                _sr_rows.setdefault("  Capacity Margin (%)",          {})[col] = _fmt(_sr_cap_margin_pct, '%')
                                _sr_rows.setdefault("  Expected Cost ($)",            {})[col] = _fmt(_sr_exp_cost, '$')
                                _sr_rows.setdefault("  Expected Margin ($)",          {})[col] = _fmt(_sr_exp_margin, '$')
                                _sr_rows.setdefault("  Expected Margin (%)",          {})[col] = _fmt(_sr_exp_margin_pct, '%')
                                # Per-month learning-curve-aware AHT and split ticket counts
                                # Filter to clients active in this month (Go Live ≤ end, FSD ≥ start or missing)
                                _saht_sm  = pd.Timestamp((today + relativedelta(months=_month_offsets[i])).replace(day=1).date())
                                _saht_em  = pd.Timestamp((_saht_sm + relativedelta(months=1) - relativedelta(days=1)).date())
                                if not _sr_raw.empty:
                                    _saht_gl_all  = pd.to_datetime(_sr_raw.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                    _saht_fsd_all = pd.to_datetime(_sr_raw.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                    _saht_active  = (
                                        (_saht_gl_all.isna()  | (_saht_gl_all  <= _saht_em)) &
                                        (_saht_fsd_all.isna() | (_saht_fsd_all >= _saht_sm))
                                    )
                                    _sr_m = _sr_raw[_saht_active].copy()
                                else:
                                    _sr_m = _sr_raw
                                if not _sr_m.empty and 'Go Live' in _sr_m.columns:
                                    _saht_gl  = pd.to_datetime(_sr_m['Go Live'], errors='coerce')
                                    _saht_hgl = _saht_gl.notna()
                                    _saht_glf = _saht_gl.fillna(_saht_sm)
                                    _saht_md  = np.where(_saht_hgl,
                                        (_saht_sm.year  - _saht_glf.dt.year)  * 12 +
                                        (_saht_sm.month - _saht_glf.dt.month), 999)
                                    _saht_sm0 = _lc_short_m0(_sr_m['Go Live'].values)
                                    _saht_lc = np.select(
                                        [~_saht_hgl,
                                         (_saht_md==0),
                                         (_saht_md==1)&~_saht_sm0,
                                         (_saht_md==1)&_saht_sm0,
                                         (_saht_md==2)&~_saht_sm0,
                                         (_saht_md==2)&_saht_sm0,
                                         (_saht_md==3)&_saht_sm0],
                                        [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0)
                                else:
                                    _saht_lc = np.ones(len(_sr_m)) if not _sr_m.empty else np.array([1.0])
                                _saht_ptix = _safe_num(_sr_m.get('Closed tickets with Proc time', 0)) if not _sr_m.empty else pd.Series([0.0])
                                _saht_rtix = _safe_num(_sr_m.get('Closed tickets with rev time',  0)) if not _sr_m.empty else pd.Series([0.0])
                                _saht_pa   = _safe_num(_sr_m.get('>>> FINAL Capacity Proc AHT',   0)) if not _sr_m.empty else pd.Series([0.0])
                                _saht_ra   = _safe_num(_sr_m.get('>>> FINAL Capacity Rev AHT',    0)) if not _sr_m.empty else pd.Series([0.0])
                                _sr_proc_tix = int(_saht_ptix.sum())
                                _sr_rev_tix  = int(_saht_rtix.sum())
                                _sr_tot_tix2 = _sr_proc_tix + _sr_rev_tix
                                _sr_avg_aht  = (
                                    (_saht_ptix * _saht_pa * _saht_lc).sum() +
                                    (_saht_rtix * _saht_ra * _saht_lc).sum()
                                ) / _sr_tot_tix2 if _sr_tot_tix2 > 0 else 0.0
                                # Active client count for this Sr. this month
                                _sr_cli_count = 0
                                if not _duc.empty and _sr_clients_set and 'client_name' in _duc.columns:
                                    _sc_gl  = pd.to_datetime(_duc.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                    _sc_fsd = pd.to_datetime(_duc.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                    _sc_mask = (
                                        (_sc_gl.isna()  | (_sc_gl  <= _saht_em)) &
                                        (_sc_fsd.isna() | (_sc_fsd >= _saht_sm)) &
                                        (_duc['client_name'].isin(_sr_clients_set))
                                    )
                                    _sr_cli_count = int(_sc_mask.sum())
                                # ── Per-month properties/doors/sqft (active clients only) ──
                                if not _sr_m.empty:
                                    _sm_snap = _sr_m.groupby('client_name', as_index=False).agg({
                                        c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors','SQFT Commercial']
                                        if c in _sr_m.columns
                                    })
                                    _sr_res_prop_count  = int(_safe_num(_sm_snap.get('Res Prop', pd.Series(dtype=float))).sum())
                                    _sr_comm_prop_count = int(_safe_num(_sm_snap.get('Commercial Properties', pd.Series(dtype=float))).sum())
                                    _srp_count          = _sr_res_prop_count + _sr_comm_prop_count
                                    _sr_res_door_count  = int(_safe_num(_sm_snap.get('Res doors', pd.Series(dtype=float))).sum())
                                    _sr_comm_door_count = int(_safe_num(_sm_snap.get('Commercial Doors', pd.Series(dtype=float))).sum())
                                    _srd_count          = _sr_res_door_count + _sr_comm_door_count
                                    _srs_count          = int(_safe_num(_sm_snap.get('SQFT Commercial', pd.Series(dtype=float))).sum())
                                else:
                                    _sr_res_prop_count = _sr_comm_prop_count = _srp_count = 0
                                    _sr_res_door_count = _sr_comm_door_count = _srd_count = _srs_count = 0
                                _sr_rows.setdefault("━ Property Count",               {})[col] = _fmt(_srp_count, 'n')
                                _sr_rows.setdefault("  Res Properties",               {})[col] = _fmt(_sr_res_prop_count if _sr_res_prop_count else None, 'n')
                                _sr_rows.setdefault("  Comm Properties",              {})[col] = _fmt(_sr_comm_prop_count if _sr_comm_prop_count else None, 'n')
                                _sr_rows.setdefault("  Client Count",                 {})[col] = _fmt(_sr_cli_count, 'n')
                                _sr_rows.setdefault("  Res Doors",                    {})[col] = _fmt(_sr_res_door_count if _sr_res_door_count else None, 'n')
                                _sr_rows.setdefault("  Comm Doors",                   {})[col] = _fmt(_sr_comm_door_count if _sr_comm_door_count else None, 'n')
                                _sr_rows.setdefault("  SQFT (Comm)",                  {})[col] = _fmt(_srs_count if _srs_count else None, 'n')
                                _sr_rows.setdefault("  Tickets to Process",           {})[col] = _fmt(_sr_proc_tix, 'n')
                                _sr_rows.setdefault("  Tickets to Review",            {})[col] = _fmt(_sr_rev_tix,  'n')
                                _sr_rows.setdefault("  AHT (min)",                    {})[col] = _fmt(_sr_avg_aht, 'dec')
                                _sr_rows.setdefault("━ Working Days",                 {})[col] = _fmt(wdays_sr, 'n')
                                _sr_rows.setdefault("  Holidays",                     {})[col] = _fmt(holidays_per_month.get(mes_str, 0), 'n')

                                # Clients breakdown
                                if 'Client' in _sr_sel_df.columns:
                                    for _cli_n in sorted(_sr_sel_df['Client'].dropna().unique()):
                                        _cli_sub = _sr_sel_df[_sr_sel_df['Client'] == _cli_n]
                                        _sr_rows.setdefault(f"  · {_cli_n}", {})[col] = _fmt(
                                            float(_cli_sub[c_fte_col].sum()) if c_fte_col in _cli_sub.columns else 0, 'fte'
                                        )

                            if _sr_rows:
                                _valid_months = [m for m in meses_proyeccion if m in list(list(_sr_rows.values())[0].keys())]
                                df_sr_wf = pd.DataFrame(_sr_rows, index=_valid_months).T
                                df_sr_wf.index.name = ""
                                # Cache for Quick Overview and for export
                                st.session_state['_wf_sr_export'] = df_sr_wf
                                if '_wf_sr_all_export' not in st.session_state or not isinstance(st.session_state.get('_wf_sr_all_export'), dict):
                                    st.session_state['_wf_sr_all_export'] = {}
                                st.session_state['_wf_sr_all_export'][_sel_sr] = df_sr_wf

                                # Collapsible groups matching the POD / Overall pattern
                                _sr_grp_defs = {
                                    "━ Required Hours":           ["  Current Customer Hours", "  Shrinkage (Hrs)", "  (+) New Customer Hours", "  (-) Confirmed Churn (Hrs)", "  (-) Automations", "  (+) Manual Adjustments"],
                                    "━ Required HC (FTEs)":       ["  · Accountant I", "  · Accountant II", "  · General Accountant", "  · General Accountant II", "  · Sr. Accountant"],
                                    "━ Actual HC (Report)":       ["  · Accountant I (actual)", "  · Accountant II (actual)", "  · General Acc. (actual)", "  · Sr. Accountant (actual)", "  · Managers (actual)"],
                                    "━ HC Δ (Actual − Required)": ["  · Δ Accountant I", "  · Δ Accountant II", "  · Δ General Accountant", "  · Δ Sr. Accountant"],
                                    "━ MRR ($)":                  ["  (+) New MRR ($)", "  (-) Churn MRR ($)", "  Revenue / HC ($)"],
                                    "━ Cost & Margin":            ["  Capacity Cost ($)", "  Capacity Margin ($)", "  Capacity Margin (%)",
                                                                   "  Expected Cost ($)", "  Expected Margin ($)", "  Expected Margin (%)"],
                                    "━ Property Count":           ["  Res Properties", "  Comm Properties", "  Client Count", "  Res Doors", "  Comm Doors", "  SQFT (Comm)"],
                                    "━ Working Days":             ["  Holidays"],
                                }
                                # Client rows are also collapsible
                                _sr_cli_rows = [k for k in _sr_rows if k.startswith("  · ") and not any(k in v for v in _sr_grp_defs.values())]
                                if _sr_cli_rows:
                                    _sr_grp_defs["━ Required HC (FTEs)"] = _sr_grp_defs["━ Required HC (FTEs)"]  # keep intact
                                    _sr_grp_defs["━ Clients (FTE breakdown)"] = _sr_cli_rows

                                for _gh in _sr_grp_defs:
                                    if f"_sr_exp_{_sel_sr}_{_gh}" not in st.session_state:
                                        st.session_state[f"_sr_exp_{_sel_sr}_{_gh}"] = False

                                @st.fragment
                                def _sr_table_fragment(df_sr_wf=df_sr_wf, sel_sr=_sel_sr, sr_grp_defs=_sr_grp_defs):
                                    _short = lambda s: s.replace("━ ", "").replace(" (FTEs)", "").replace(" ($)", "").replace(" (Report)", "")
                                    _ca_col, _ea_col, *_grp_cols = st.columns([1, 1] + [1] * len(sr_grp_defs))
                                    if _ca_col.button("▶ Collapse All", key=f"_sr_collapse_{sel_sr}", use_container_width=True):
                                        for _gh in sr_grp_defs:
                                            st.session_state[f"_sr_exp_{sel_sr}_{_gh}"] = False
                                        st.rerun(scope="fragment")
                                    if _ea_col.button("► Expand All", key=f"_sr_expand_{sel_sr}", use_container_width=True):
                                        for _gh in sr_grp_defs:
                                            st.session_state[f"_sr_exp_{sel_sr}_{_gh}"] = True
                                        st.rerun(scope="fragment")
                                    for _ci, (_gh, _drs) in enumerate(sr_grp_defs.items()):
                                        _ek = f"_sr_exp_{sel_sr}_{_gh}"
                                        _icon = "▼" if st.session_state.get(_ek, False) else "▶"
                                        if _grp_cols[_ci].button(f"{_icon} {_short(_gh)}", key=f"_srbtn_{sel_sr}_{_ci}", use_container_width=True):
                                            st.session_state[_ek] = not st.session_state.get(_ek, False)
                                            st.rerun(scope="fragment")
                                    _all_detail = {_r for _drs in sr_grp_defs.values() for _r in _drs}
                                    _visible = []
                                    for _r in df_sr_wf.index:
                                        if _r in _all_detail:
                                            for _gh, _drs in sr_grp_defs.items():
                                                if _r in _drs and st.session_state.get(f"_sr_exp_{sel_sr}_{_gh}", False):
                                                    _visible.append(_r)
                                                    break
                                        else:
                                            _visible.append(_r)
                                    _h = min(800, len(_visible) * 35 + 42)
                                    st.dataframe(_r2(df_sr_wf.loc[_visible]), use_container_width=True, height=_h)

                                _sr_table_fragment()

                            # ── Detailed data table for audit ─────────────────────────────
                            with st.expander("🔍 Detailed Data — Audit View", expanded=False):
                                st.caption(f"All rows for Sr. Accountant: **{_sel_sr}** — {len(_sr_sel_df)} records")
                                # Show all columns, format numeric ones
                                _detail_show = _sr_sel_df.copy()
                                # Round float columns for readability
                                for _dc in _detail_show.select_dtypes(include='number').columns:
                                    _detail_show[_dc] = _detail_show[_dc].round(2)
                                st.dataframe(_detail_show, use_container_width=True, height=min(600, len(_detail_show) * 35 + 38))

                                # Download button for this Sr.'s data
                                _sr_buf = BytesIO()
                                _sr_sel_df.to_excel(_sr_buf, index=False)
                                st.download_button(
                                    label=f"📥 Download {_sel_sr} data",
                                    data=_sr_buf.getvalue(),
                                    file_name=f"Sr_{_sel_sr.replace('@','_').replace('.','_')}_{datetime.now().strftime('%Y%m%d')}.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    key="dl_sr_detail"
                                )

        with t_gral:
            st.write("### Executive Dashboard (Cascade Impact & ROI)")
            st.dataframe(
                st.session_state.final_dashboards['general'],
                use_container_width=True,
                column_config=general_col_cfg
            )

        with t_pod:
            with st.expander("🚀 Summary by POD", expanded=True):
                pod_col_cfg = {}
                for i, mes_str in enumerate(meses_proyeccion):
                    pod_col_cfg[f"M{i+1} ({mes_str}) - Auto Saving ($)"] = _money_col(f"M{i+1} ({mes_str}) - Auto Saving ($)")
                st.dataframe(
                    st.session_state.final_dashboards['pod'],
                    use_container_width=True,
                    column_config=pod_col_cfg
                )

        with t_pod_sr:
            with st.expander("👤 POD × Sr. Accountant", expanded=True):
                st.caption("Select a POD to see each Sr. Accountant's capacity waterfall within that POD.")
                _psr_cli   = st.session_state.final_dashboards['cliente']
                _psr_has   = 'Sr. Accountant' in _psr_cli.columns and 'POD' in _psr_cli.columns

                if not _psr_has:
                    st.info("Sr. Accountant or POD column not found in the cascade results.")
                else:
                    # Normalize POD column in the client dashboard to avoid 'nan' strings
                    _psr_cli = _psr_cli.copy()
                    _psr_cli['POD'] = (
                        _psr_cli['POD'].fillna('').astype(str).str.strip()
                        .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                        .apply(_canon_pod)
                    )
                    _psr_pods = sorted(_psr_cli['POD'].unique().tolist())
                    if not _psr_pods:
                        st.info("No POD data available.")
                    else:
                        _sel_psr_pod = st.selectbox("Select POD", options=_psr_pods, key="pod_sr_pod_sel")
                        _psr_pod_df  = _psr_cli[_psr_cli['POD'] == _sel_psr_pod]
                        _psr_srs     = sorted(
                            _psr_pod_df['Sr. Accountant'].dropna().astype(str).replace('', pd.NA).dropna().unique().tolist()
                        )

                        if not _psr_srs:
                            st.info(f"No Sr. Accountant data for {_sel_psr_pod}.")
                        else:
                            # One sub-tab per Sr. within the selected POD
                            _psr_tabs = st.tabs(_psr_srs)
                            for _psr_tab, _psr_sr in zip(_psr_tabs, _psr_srs):
                                with _psr_tab:
                                    _psr_sr_df = _psr_pod_df[_psr_pod_df['Sr. Accountant'].astype(str) == _psr_sr]
                                    _psr_rows  = {}
                                    _duc_psr   = st.session_state.get('df_clients_unique', pd.DataFrame())

                                    for i, mes_str in enumerate(meses_proyeccion):
                                        if i >= len(st.session_state.final_dashboards['general']): break
                                        c_base_col = f"M{i+1} ({mes_str}) - Base Hours"
                                        c_fte_col  = f"M{i+1} ({mes_str}) - Final FTEs"
                                        c_save_col = f"M{i+1} ({mes_str}) - Auto Saving (Hrs)"
                                        c_fin_col  = f"M{i+1} ({mes_str}) - Final Hours"
                                        c_plus_col = f"M{i+1} ({mes_str}) - Adjustments (+) Hrs"
                                        c_minus_col= f"M{i+1} ({mes_str}) - Adjustments (-) Hrs"

                                        def _psrv(col): return float(_psr_sr_df[col].sum()) if col in _psr_sr_df.columns else 0.0
                                        def _psrole(role):
                                            _s = _psr_sr_df[_psr_sr_df['Required Role'] == role] if 'Required Role' in _psr_sr_df.columns else pd.DataFrame()
                                            return float(_s[c_fte_col].sum()) if c_fte_col in _s.columns else 0.0

                                        # MRR for this Sr. in this POD
                                        _psr_clients = _psr_sr_df['Client'].dropna().unique() if 'Client' in _psr_sr_df.columns else []
                                        _psr_mrr = 0.0
                                        if not _duc_psr.empty and 'client_name' in _duc_psr.columns and 'MRR' in _duc_psr.columns:
                                            _pm_s = pd.Timestamp((today + relativedelta(months=_month_offsets[i])).replace(day=1).date())
                                            _pm_e = pd.Timestamp((_pm_s + relativedelta(months=1) - relativedelta(days=1)).date())
                                            _mm   = (
                                                (_duc_psr['Go Live'].isna() | (_duc_psr['Go Live'] <= _pm_e)) &
                                                (_duc_psr['Final Service Date'].isna() | (_duc_psr['Final Service Date'] >= _pm_s)) &
                                                (_duc_psr['client_name'].isin(_psr_clients))
                                            )
                                            _psr_mrr = _mrr_sum_with_dc(_duc_psr, _mm, i)

                                        col = mes_str
                                        _psr_rows.setdefault("Base Hours",              {})[col] = _fmt(_psrv(c_base_col), 'n')
                                        _psr_rows.setdefault("  ─ Auto Savings (Hrs)",  {})[col] = _fmt(_psrv(c_save_col), 'n')
                                        _psr_rows.setdefault("  + Adj (+) Hrs",         {})[col] = _fmt(_psrv(c_plus_col), 'n')
                                        _psr_rows.setdefault("  − Adj (−) Hrs",         {})[col] = _fmt(_psrv(c_minus_col), 'n')
                                        _psr_rows.setdefault("━ Required Hours",        {})[col] = _fmt(_psrv(c_fin_col), 'n')
                                        _psr_rows.setdefault("━ Required FTEs",         {})[col] = _fmt(_psrv(c_fte_col), 'fte')
                                        _psr_rows.setdefault("  · Accountant I",        {})[col] = _fmt(_psrole('Accountant I'), 'fte')
                                        _psr_rows.setdefault("  · Accountant II",       {})[col] = _fmt(_psrole('Accountant II'), 'fte')
                                        _psr_rows.setdefault("  · General Accountant",  {})[col] = _fmt(_psrole('General Accountant'), 'fte')
                                        _psr_rows.setdefault("  · General Accountant II", {})[col] = _fmt(_psrole(GA2_ROLE), 'fte')
                                        _psr_rows.setdefault("  · Sr. Accountant",      {})[col] = _fmt(_psrole('Sr. Accountant'), 'fte')
                                        _psr_rows.setdefault("━ MRR ($)",               {})[col] = _fmt(_psr_mrr, '$')

                                        # Clients breakdown
                                        for _cn in sorted(_psr_sr_df['Client'].dropna().unique()):
                                            _cs = _psr_sr_df[_psr_sr_df['Client'] == _cn]
                                            _psr_rows.setdefault(f"  · {_cn}", {})[col] = _fmt(
                                                float(_cs[c_fte_col].sum()) if c_fte_col in _cs.columns else 0, 'fte'
                                            )

                                    if _psr_rows:
                                        _vm = [m for m in meses_proyeccion if m in list(list(_psr_rows.values())[0].keys())]
                                        df_psr_wf = pd.DataFrame(_psr_rows, index=_vm).T
                                        df_psr_wf.index.name = ""
                                        # Cache for export (all Srs. rendered for the selected POD)
                                        if '_wf_sr_all_export' not in st.session_state or not isinstance(st.session_state.get('_wf_sr_all_export'), dict):
                                            st.session_state['_wf_sr_all_export'] = {}
                                        st.session_state['_wf_sr_all_export'][_psr_sr] = df_psr_wf
                                        st.dataframe(_r2(df_psr_wf), use_container_width=True)

        with t_cli:
            st.write("### Client & Ideal Role Level")
            _cli_raw = st.session_state.final_dashboards['cliente'].copy()
            if not _cli_raw.empty:
                _cli_raw = _insert_rid_after_client(_cli_raw)
                _cli_grp_cols = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID', 'Required Role'] if c in _cli_raw.columns]
                _cli_id_cols  = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID'] if c in _cli_raw.columns]
                _cli_num_cols = [c for c in _cli_raw.columns if c not in _cli_grp_cols]
                # Build display df with a CLIENT TOTAL row after each client's roles
                _cli_frames = []
                _group_by = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID'] if c in _cli_raw.columns]
                for _cli_key, _cli_sub in _cli_raw.groupby(_group_by, sort=False):
                    _cli_frames.append(_cli_sub)
                    _tot_row = {c: '' for c in _cli_raw.columns}
                    for _ic in _cli_id_cols:
                        _tot_row[_ic] = _cli_sub[_ic].iloc[0] if not _cli_sub.empty else ''
                    if 'Required Role' in _tot_row:
                        _tot_row['Required Role'] = '>>> CLIENT TOTAL'
                    for _nc in _cli_num_cols:
                        try:
                            _tot_row[_nc] = _cli_sub[_nc].sum()
                        except Exception:
                            _tot_row[_nc] = ''
                    _cli_frames.append(pd.DataFrame([_tot_row]))
                _cli_display = pd.concat(_cli_frames, ignore_index=True) if _cli_frames else _cli_raw
                st.dataframe(
                    _cli_display,
                    use_container_width=True,
                    column_config=cliente_col_cfg,
                    height=min(800, len(_cli_display) * 35 + 38),
                )
            else:
                st.dataframe(_cli_raw, use_container_width=True, column_config=cliente_col_cfg)

        # ── CLIENT MRR BY MONTH ──────────────────────────────────────────────────
        with t_cli_mrr:
            st.write("### 💰 Client MRR by Month")
            st.caption(
                "Expected MRR per client per projected month. "
                "MRR drops to **0** in months after the client's Final Service Date, "
                "and is **0** in months before the client's Go Live date."
            )
            _cmrr_df = st.session_state.final_dashboards.get('client_mrr', pd.DataFrame())
            if not _cmrr_df.empty:
                # Summary metrics
                _cmrr_cols = [c for c in _cmrr_df.columns if c in meses_proyeccion]
                _cmrr_m1, _cmrr_m2 = st.columns(2)
                _cmrr_m1.metric("Active Clients (M1)",
                                 int((_cmrr_df[_cmrr_cols[0]] > 0).sum()) if _cmrr_cols else 0)
                _cmrr_m2.metric("Total MRR M1 ($)",
                                 f"${_cmrr_df[_cmrr_cols[0]].sum():,.0f}" if _cmrr_cols else "$0")
                # Format MRR columns as currency
                _cmrr_col_cfg = {c: st.column_config.NumberColumn(c, format="$%.0f") for c in _cmrr_cols}
                _cmrr_col_cfg['MRR (Base)'] = st.column_config.NumberColumn('MRR (Base)', format="$%.0f")
                st.dataframe(_cmrr_df, use_container_width=True, column_config=_cmrr_col_cfg)

                # Per-POD MRR summary (pivot)
                if 'POD' in _cmrr_df.columns and _cmrr_cols:
                    st.divider()
                    st.markdown("**MRR by POD × Month**")
                    _pod_mrr_summary = (
                        _cmrr_df.groupby('POD')[_cmrr_cols].sum().reset_index()
                    )
                    _pod_mrr_summary.loc[len(_pod_mrr_summary)] = (
                        ['**Total**'] + [_cmrr_df[c].sum() for c in _cmrr_cols]
                    )
                    _pod_mrr_col_cfg = {c: st.column_config.NumberColumn(c, format="$%.0f") for c in _cmrr_cols}
                    st.dataframe(_pod_mrr_summary, use_container_width=True, column_config=_pod_mrr_col_cfg)
            else:
                st.info("Run the cascade to generate Client MRR data.")

        with t_baseline:
            st.write("### Baseline Audit — All Calculated Fields")
            st.caption(
                "One row per client × process × role. Shows every input and calculated field used for M1. "
                "Use this to verify volumes, AHTs, active %, learning curve, shrinkage, and resulting hours/FTEs."
            )
            _bl_df = st.session_state.final_dashboards.get('baseline', pd.DataFrame())
            if _bl_df.empty:
                st.info("No baseline data. Click 'Apply Cascade & Generate Dashboards' to compute.")
            else:
                # Normalize POD in baseline to avoid 'nan' strings
                _bl_df = _bl_df.copy()
                if 'POD' in _bl_df.columns:
                    _bl_df['POD'] = (
                        _bl_df['POD'].fillna('').astype(str).str.strip()
                        .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                        .apply(_canon_pod)
                    )
                # Filters
                _bl_c1, _bl_c2, _bl_c3 = st.columns(3)
                with _bl_c1:
                    _bl_pods = ["All"] + sorted(_bl_df['POD'].unique().tolist()) if 'POD' in _bl_df.columns else ["All"]
                    _bl_pod  = st.selectbox("Filter by POD", _bl_pods, key="bl_pod_filter")
                with _bl_c2:
                    _bl_srs  = ["All"] + sorted(_bl_df['Sr. Accountant'].dropna().astype(str).replace('', pd.NA).dropna().unique().tolist())
                    _bl_sr   = st.selectbox("Filter by Sr. Accountant", _bl_srs, key="bl_sr_filter")
                with _bl_c3:
                    _bl_clis = ["All"] + sorted(_bl_df['Client'].dropna().astype(str).unique().tolist())
                    _bl_cli  = st.selectbox("Filter by Client", _bl_clis, key="bl_cli_filter")

                _bl_view = _bl_df.copy()
                if _bl_pod != "All":  _bl_view = _bl_view[_bl_view['POD'] == _bl_pod]
                if _bl_sr  != "All":  _bl_view = _bl_view[_bl_view['Sr. Accountant'].astype(str) == _bl_sr]
                if _bl_cli != "All":  _bl_view = _bl_view[_bl_view['Client'].astype(str) == _bl_cli]

                # Always hide email columns (internal use by Employee Hours only) +
                # drop any remaining fully-blank columns
                _bl_hide_cols = {'Processor Email', 'Reviewer Email'}
                _bl_view = _bl_view[[c for c in _bl_view.columns if c not in _bl_hide_cols]]
                _bl_view = _bl_view.loc[:, ~_bl_view.apply(
                    lambda col: col.replace('', pd.NA).isna().all()
                )]

                st.caption(f"Showing **{len(_bl_view)}** of {len(_bl_df)} rows")
                st.dataframe(_bl_view, use_container_width=True, height=min(700, len(_bl_view) * 35 + 38))

                _bl_buf = BytesIO()
                _bl_view.to_excel(_bl_buf, index=False)
                st.download_button(
                    label="📥 Download Baseline Audit (filtered)",
                    data=_bl_buf.getvalue(),
                    file_name=f"Baseline_Audit_{datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_baseline"
                )

        # ── EMPLOYEE LEVEL ─────────────────────────────────────────────────────
        with t_employee:
            st.write("### 👤 Employee Level Analysis")
            _hc_el      = st.session_state.get('hc_data', None)
            _el_bl      = st.session_state.final_dashboards.get('baseline', pd.DataFrame())
            _el_cli     = st.session_state.final_dashboards.get('cliente', pd.DataFrame())
            _el_gen     = st.session_state.final_dashboards.get('general', pd.DataFrame())
            _el_hrs_fte = st.session_state.get('calc_data', {}).get('dict_hrs_per_fte', {})
            _el_month_cols = [f"M{i+1} ({meses_proyeccion[i]})" for i in range(7)]

            # ── Overall Role Summary — mirrors Capacity Overview HC section ──────
            _el_role_fte_map_ov = {
                'Accountant I':       'FTEs Accountant I',
                'Accountant II':      'FTEs Accountant II',
                'General Accountant': 'FTEs General Acc.',
                'Sr. Accountant':     'FTEs Sr. Accountant',
            }

            # ── Cascade-aware scope: POD / Sr. filter from Step 3 ────────────
            _ov_cascade_pods = st.session_state.get('_dash_sel_pods', [])
            _ov_cascade_srs  = st.session_state.get('_dash_sel_srs', [])
            _ov_scope_label  = "Overall"
            if _ov_cascade_pods:
                _ov_scope_label = f"POD · {', '.join(_ov_cascade_pods)}"
            elif _ov_cascade_srs:
                _ov_scope_label = f"Sr. · {', '.join(_ov_cascade_srs)}"

            if not _el_gen.empty and not _ov_cascade_pods:
                st.markdown(f"#### 📋 Overall Role Summary — {_ov_scope_label}")
                st.caption(
                    "Matches the Required HC breakdown shown in the Capacity Overview. "
                    "Scoped by the active Step 3 cascade filter (POD / Sr. Accountant). "
                    "Actual HC column requires an HC report upload."
                )
                _el_mcols_ov = [f"M{_ei+1} ({meses_proyeccion[_ei]})" for _ei in range(7)]

                # ── Build required FTEs per role & month, scoped by cascade ──
                _ov_req_by_role = {r: {c: 0.0 for c in _el_mcols_ov} for r in _el_role_fte_map_ov}
                if _ov_cascade_pods or _ov_cascade_srs:
                    # Scope Required FTEs from the client dashboard (hours → FTEs)
                    for _ei in range(7):
                        _mc_o = _el_mcols_ov[_ei]
                        _fcol_ov = f"M{_ei+1} ({meses_proyeccion[_ei]}) - Final Hours"
                        _av_ov   = _el_hrs_fte.get(_ei, 150.0)
                        if not _el_cli.empty and _fcol_ov in _el_cli.columns:
                            _scope_df = _el_cli
                            if _ov_cascade_pods and 'POD' in _scope_df.columns:
                                _scope_df = _scope_df[_scope_df['POD'].astype(str).isin(_ov_cascade_pods)]
                            if _ov_cascade_srs and 'Sr. Accountant' in _scope_df.columns:
                                _scope_df = _scope_df[_scope_df['Sr. Accountant'].astype(str).isin(_ov_cascade_srs)]
                            for _r_ov in _el_role_fte_map_ov:
                                _h = float(_scope_df[_scope_df['Required Role'] == _r_ov][_fcol_ov].sum())
                                _ov_req_by_role[_r_ov][_mc_o] = round(_h / _av_ov, 2) if _av_ov > 0 else 0.0
                else:
                    for _r_ov, _cn_ov in _el_role_fte_map_ov.items():
                        for _ei in range(7):
                            _mc_o = _el_mcols_ov[_ei]
                            _ov_req_by_role[_r_ov][_mc_o] = round(
                                float(_el_gen.iloc[_ei].get(_cn_ov, 0) or 0) if _ei < len(_el_gen) else 0.0, 2
                            )

                # ── Actual HC per role, scoped by cascade ──
                _ov_act_by_role = {r: None for r in _el_role_fte_map_ov}
                if _hc_el:
                    if _ov_cascade_pods:
                        _bpr_ov = _hc_el.get('by_pod_role', pd.DataFrame())
                        if not _bpr_ov.empty:
                            _m_ov = _bpr_ov['POD'].astype(str).isin(_ov_cascade_pods)
                            _bpr_ov = _bpr_ov[_m_ov]
                            for _r_ov in _el_role_fte_map_ov:
                                _rsum = float(_bpr_ov[_bpr_ov['Capacity Role'] == _r_ov]['HC'].sum())
                                _ov_act_by_role[_r_ov] = _rsum
                    elif _ov_cascade_srs:
                        _by_sr_lu = _hc_el.get('by_sr', {})
                        _agg = {r: 0.0 for r in _el_role_fte_map_ov}
                        for _sr_n in _ov_cascade_srs:
                            _sd = _by_sr_lu.get(_sr_n, {})
                            _rd = _sd.get('by_role', {}) if _sd else {}
                            for _r_ov in _el_role_fte_map_ov:
                                _agg[_r_ov] += float(_rd.get(_r_ov, 0) or 0)
                        _ov_act_by_role = {r: _agg[r] for r in _el_role_fte_map_ov}
                    else:
                        _br = _hc_el.get('by_role', {})
                        _ov_act_by_role = {r: float(_br.get(r, 0) or 0) for r in _el_role_fte_map_ov}

                # ── Totals ──
                _ov_total_req = {}
                for _ei in range(7):
                    _mc = _el_mcols_ov[_ei]
                    _ov_total_req[_mc] = round(sum(_ov_req_by_role[r][_mc] for r in _el_role_fte_map_ov), 2)
                _ov_total_act = (sum(v for v in _ov_act_by_role.values() if v is not None)
                                 if _hc_el else None)

                _ov_rows = {}
                _ov_rows['━ Required HC (FTEs)'] = _ov_total_req
                if _ov_total_act is not None:
                    _ov_rows['━ Actual HC (Report)'] = {c: _ov_total_act for c in _el_mcols_ov}
                    _ov_rows['━ Δ (Actual − Required)'] = {
                        c: round(_ov_total_act - _ov_total_req[c], 2) for c in _el_mcols_ov
                    }

                for _r_ov in _el_role_fte_map_ov:
                    _r_req = _ov_req_by_role[_r_ov]
                    _r_act = _ov_act_by_role.get(_r_ov)
                    _ov_rows[f'  · {_r_ov} — Req. FTEs'] = _r_req
                    if _r_act is not None:
                        _ov_rows[f'  · {_r_ov} — Actual HC'] = {c: _r_act for c in _el_mcols_ov}
                        _ov_rows[f'  · {_r_ov} — Δ']         = {c: round(_r_act - _r_req[c], 2) for c in _el_mcols_ov}

                _df_ov_sum = pd.DataFrame(_ov_rows).T
                _df_ov_sum.index.name = "Metric"

                def _ov_style_fn(df):
                    sty = pd.DataFrame('', index=df.index, columns=df.columns)
                    for _idx in df.index:
                        if 'Δ' in _idx:
                            for _col in df.columns:
                                try:
                                    _v = float(df.loc[_idx, _col])
                                    if _v > 0:
                                        sty.loc[_idx, _col] = 'color: green; font-weight: bold'
                                    elif _v < 0:
                                        sty.loc[_idx, _col] = 'color: red; font-weight: bold'
                                except (ValueError, TypeError):
                                    pass
                    return sty

                st.dataframe(
                    _df_ov_sum.style.apply(_ov_style_fn, axis=None).format("{:.2f}"),
                    use_container_width=True,
                    height=min(700, len(_df_ov_sum) * 35 + 60),
                )
                st.divider()

            if _hc_el is None:
                st.info("📂 Upload an HC Weekly Report in the sidebar to enable Employee Level analysis.")
            else:
                _el_has_emails = (
                    not _el_bl.empty
                    and 'Processor Email' in _el_bl.columns
                    and _el_bl['Processor Email'].replace('', pd.NA).notna().any()
                )
                if not _el_has_emails:
                    st.caption(
                        "ℹ️ Re-run **Apply Cascade** to load assignment-based busy hours. "
                        "Showing active HC employees with available hours only."
                    )

                # ── Build HC roster: email → {name, role, pod, attrited} ──
                # Active employees first; then append attrited (terminated) employees
                # with role suffixed by " Att" so capacity planners can see who
                # previously carried load that now needs redistribution.
                _hc_roster = {}
                _hc_det2 = _hc_el.get('detail', pd.DataFrame())
                if not _hc_det2.empty:
                    for _, _hr in _hc_det2[_hc_det2['Capacity Role'].isin(roles_permitidos)].iterrows():
                        _hem = str(_hr.get('Work Email', '')).strip()
                        if _hem and _hem.lower() not in ('nan', 'none', ''):
                            _hc_roster[_hem.lower()] = {
                                'name':     str(_hr.get('Full name', '')).strip(),
                                'email':    _hem,
                                'role':     str(_hr.get('Capacity Role', '')).strip(),
                                'pod':      str(_hr.get('POD', '')).strip(),
                                'attrited': False,
                            }

                # Attrited employees — append with " Att" suffix on role
                _hc_att_det = _hc_el.get('attrited_detail', pd.DataFrame())
                if not _hc_att_det.empty:
                    for _, _har in _hc_att_det.iterrows():
                        _aem = str(_har.get('Work Email', '')).strip()
                        if not _aem or _aem.lower() in ('nan', 'none', ''):
                            continue
                        _aem_k = _aem.lower()
                        # If the person somehow also appears as active, keep the active row
                        if _aem_k in _hc_roster:
                            continue
                        _base_role = str(_har.get('Capacity Role', '')).strip() or 'Other'
                        _hc_roster[_aem_k] = {
                            'name':     str(_har.get('Full name', '')).strip(),
                            'email':    _aem,
                            'role':     f"{_base_role} Att",
                            'pod':      str(_har.get('POD', '')).strip(),
                            'attrited': True,
                        }

                # ── Build ratio cache: (client, role, month_idx) → ratio vs M1 ─
                # Captures fixed-days (flat/learning-curve) vs network-days (proportional)
                _m1_fcol = f"M1 ({meses_proyeccion[0]}) - Final Hours"
                _el_ratio = {}  # (client, role, ei) → ratio
                if not _el_cli.empty and _m1_fcol in _el_cli.columns:
                    for _, _cr in _el_cli.iterrows():
                        _cc = str(_cr.get('Client', '')).strip()
                        _cr2 = str(_cr.get('Required Role', '')).strip()
                        _m1h = float(_cr.get(_m1_fcol, 0) or 0)
                        for _ei in range(7):
                            _mxc = f"M{_ei+1} ({meses_proyeccion[_ei]}) - Final Hours"
                            _mxh = float(_cr.get(_mxc, 0) or 0) if _mxc in _cr.index else _m1h
                            _el_ratio[(_cc, _cr2, _ei)] = _mxh / _m1h if _m1h > 0 else 1.0

                # ── Build assignment dict: email → [(type, client, role, m1_hrs, pod, name)] ─
                _el_assign = {}
                for _, _brow in _el_bl.iterrows():
                    _bpod = str(_brow.get('POD', '')).strip()
                    _bcli = str(_brow.get('Client', '')).strip()

                    _pe  = str(_brow.get('Processor Email', '') or '').strip().lower()
                    _pn  = str(_brow.get('Processor', '') or '').strip()
                    _pr  = str(_brow.get('Processor Role', '') or '').strip()
                    _tp  = float(_brow.get('Prod Hrs Proc (M1)', 0) or 0)
                    if _pe and _pe not in ('nan', 'none', '') and _tp > 0:
                        _el_assign.setdefault(_pe, []).append(('proc', _bcli, _pr, _tp, _bpod, _pn))

                    _re  = str(_brow.get('Reviewer Email', '') or '').strip().lower()
                    _rn  = str(_brow.get('Reviewer', '') or '').strip()
                    _rr  = str(_brow.get('Reviewer Role', '') or '').strip()
                    _tr  = float(_brow.get('Prod Hrs Rev (M1)', 0) or 0)
                    if _re and _re not in ('nan', 'none', '') and _tr > 0:
                        _el_assign.setdefault(_re, []).append(('rev', _bcli, _rr, _tr, _bpod, _rn))

                # ── POD selector (built from union of HC + input assignments) ──
                _el_pods_set = set()
                for _inf in _hc_roster.values():
                    if _inf['pod']: _el_pods_set.add(_inf['pod'])
                for _asns in _el_assign.values():
                    for _a in _asns:
                        if _a[4]: _el_pods_set.add(_a[4])
                _el_pods_sorted = ["Overall"] + sorted(_el_pods_set)
                # Auto-select the cascade POD when exactly one POD was filtered —
                # initialises the key only once so the user can still change it later.
                _el_cascade_pods = st.session_state.get('_dash_sel_pods', [])
                if len(_el_cascade_pods) == 1 and _el_cascade_pods[0] in _el_pods_set:
                    if 'el_pod_sel' not in st.session_state:
                        st.session_state['el_pod_sel'] = _el_cascade_pods[0]
                _el_pod = st.selectbox(
                    "Filter by POD (or Overall)",
                    _el_pods_sorted,
                    key="el_pod_sel"
                )

                # ── Role FTE column mapping ─────────────────────────────────────
                _el_role_fte_col = {
                    "Accountant I":       "FTEs Accountant I",
                    "Accountant II":      "FTEs Accountant II",
                    "General Accountant": "FTEs General Acc.",
                    "Sr. Accountant":     "FTEs Sr. Accountant",
                }

                # ── Role Summary — Required FTEs vs Actual HC ──────────────────
                st.markdown("#### Role Summary — Required FTEs vs Actual HC")
                _el_by_pr = _hc_el.get('by_pod_role', pd.DataFrame()) if _hc_el else pd.DataFrame()
                if _el_pod == "Overall":
                    _el_act = {r: float(_hc_el['by_role'].get(r, 0)) for r in roles_permitidos} if _hc_el else {}
                else:
                    _el_act = {}
                    if not _el_by_pr.empty:
                        _bpr_f = _el_by_pr[_el_by_pr['POD'].astype(str) == _el_pod]
                        for r in roles_permitidos:
                            _m = _bpr_f['Capacity Role'] == r
                            _el_act[r] = float(_bpr_f.loc[_m, 'HC'].sum()) if _m.any() else 0.0

                _el_sum_rows = {}
                for r in roles_permitidos:
                    _el_req_r = {}
                    for _ei in range(7):
                        _mc = _el_month_cols[_ei]
                        if _el_pod == "Overall":
                            _el_req_r[_mc] = float(_el_gen.iloc[_ei].get(_el_role_fte_col[r], 0) or 0) \
                                if not _el_gen.empty and _ei < len(_el_gen) else 0.0
                        else:
                            _el_fcol2 = f"M{_ei+1} ({meses_proyeccion[_ei]}) - Final Hours"
                            _el_av2   = _el_hrs_fte.get(_ei, 150.0)
                            if not _el_cli.empty and _el_fcol2 in _el_cli.columns:
                                _el_pd2 = _el_cli[_el_cli['POD'].astype(str) == _el_pod]
                                _el_h2  = float(_el_pd2[_el_pd2['Required Role'] == r][_el_fcol2].sum())
                                _el_req_r[_mc] = round(_el_h2 / _el_av2, 2) if _el_av2 > 0 else 0.0
                            else:
                                _el_req_r[_mc] = 0.0
                    _el_act_v = _el_act.get(r, 0.0)
                    _el_sum_rows[f"{r} — Required FTEs"] = _el_req_r
                    _el_sum_rows[f"{r} — Actual HC"]      = {c: _el_act_v for c in _el_month_cols}
                    _el_sum_rows[f"{r} — Δ (Actual−Req)"] = {
                        c: round(_el_act_v - _el_req_r[c], 2) for c in _el_month_cols
                    }

                if _el_sum_rows:
                    _df_el_sum = pd.DataFrame(_el_sum_rows).T
                    _df_el_sum.index.name = "Role / Metric"

                    def _el_style_fn(df):
                        sty = pd.DataFrame('', index=df.index, columns=df.columns)
                        for idx in df.index:
                            if 'Δ' in idx:
                                for col in df.columns:
                                    try:
                                        v = float(df.loc[idx, col])
                                        if v > 0:
                                            sty.loc[idx, col] = 'color: green; font-weight: bold'
                                        elif v < 0:
                                            sty.loc[idx, col] = 'color: red; font-weight: bold'
                                    except (ValueError, TypeError):
                                        pass
                        return sty

                    st.dataframe(
                        _df_el_sum.style.apply(_el_style_fn, axis=None).format("{:.2f}"),
                        use_container_width=True,
                        height=len(_df_el_sum) * 35 + 38,
                    )

                # ── Employee Hours Forecast ────────────────────────────────────
                st.markdown("#### Employee Hours Forecast")
                st.caption(
                    "**Busy Hours = productive processing + reviewing hours** assigned to each employee "
                    "(pure work time, before shrinkage), scaled month-by-month using the same cascade logic "
                    "(flat for fixed-days old clients, learning curve for new clients, proportional for network-days). "
                    f"**Productive Capacity = available hours × role productivity goal** "
                    f"(Acct I/II = {int(util_acc1*100)}%, Gen. Acc. = {int(util_gen*100)}%, "
                    f"Sr. Acc. = {int(util_sr*100)}%). "
                    "**Hrs Left = productive capacity − busy hours** — negative values flag roles "
                    "that are already over-utilised vs. their productivity target. "
                    "**Alert Relocate** = employee appears in volume assignments but is not an active productive role (Acc I/II, GA, Sr.) — "
                    "busy hours shown for redistribution planning, Hrs Left = 0. "
                    "Employees with a role ending in ` Att` are attrited."
                )

                # Active HC employees (not attrited) + all volume file employees
                _hc_active_set = {e for e, inf in _hc_roster.items() if not inf.get('attrited', False)}
                _all_em = set(_el_assign.keys()) | _hc_active_set

                # Apply POD filter
                if _el_pod != "Overall":
                    _filtered_em = set()
                    for _em in _all_em:
                        _in_hc_pod = _hc_roster.get(_em, {}).get('pod', '') == _el_pod
                        _in_asn_pod = any(a[4] == _el_pod for a in _el_assign.get(_em, []))
                        if _in_hc_pod or _in_asn_pod:
                            _filtered_em.add(_em)
                    _all_em = _filtered_em

                # Role → utilization goal lookup — strips " Att" and " - Alert Relocate" suffixes
                def _role_util(_r):
                    _rk = (_r or '').replace(' Att', '').replace(' - Alert Relocate', '').strip()
                    return utilization_map.get(_rk, util_acc1)

                _el_emp_rows = []
                for _em in sorted(_all_em):
                    _info    = _hc_roster.get(_em, {})
                    _email_d = _info.get('email', _em)
                    _asns    = _el_assign.get(_em, [])

                    # Determine if this employee is active in HC
                    _is_active_hc = _em in _hc_active_set

                    if _is_active_hc:
                        # Role always from HC report for active employees
                        _role  = _info.get('role', '')
                        _pod_d = _info.get('pod', '')
                        _no_active = False
                    else:
                        # Volume-only or not currently active in HC —
                        # derive role from assignments (most common role used)
                        _asn_roles = [a[2] for a in _asns if a[2]]
                        _base_role = max(set(_asn_roles), key=_asn_roles.count) if _asn_roles else 'Unknown'
                        _role  = f"{_base_role} - Alert Relocate"
                        _pod_d = _asns[0][4] if _asns else ''
                        _no_active = True

                    # POD fallback to assignment if missing
                    if not _pod_d and _asns:
                        _pod_d = _asns[0][4]

                    # Role-specific productivity target (85 / 80 / 50%)
                    _util_goal = _role_util(_role)

                    _rd = {'Email': _email_d, 'Role': _role, 'POD': _pod_d}
                    for _ei in range(7):
                        _avail    = _el_hrs_fte.get(_ei, 150.0)
                        _prod_cap = _avail * _util_goal
                        _busy     = 0.0
                        # Compute busy hours for ALL employees — active AND alert-relocate.
                        # Alert Relocate employees still carry load that needs redistribution;
                        # their Hrs Left is forced to 0 below (no productive capacity target).
                        for _atype, _acli, _arole, _am1, _apod, _aname in _asns:
                            if _el_pod != "Overall" and _apod != _el_pod:
                                continue
                            _ratio = _el_ratio.get((_acli, _arole, _ei), 1.0)
                            _busy += _am1 * _ratio
                        _busy = round(_busy, 1)
                        _mc   = _el_month_cols[_ei]
                        _rd[f"{_mc} Busy Hrs"] = _busy
                        if _no_active:
                            # No productive capacity; Util % left blank
                            _rd[f"{_mc} Hrs Left"] = 0.0
                            _rd[f"{_mc} Util %"]   = None
                        else:
                            _rd[f"{_mc} Hrs Left"] = round(_prod_cap - _busy, 1)
                            _rd[f"{_mc} Util %"]   = round(_busy / _prod_cap * 100, 1) if _prod_cap > 0 else 0.0
                    _el_emp_rows.append(_rd)

                if _el_emp_rows:
                    _df_el_emp = pd.DataFrame(_el_emp_rows).sort_values(['POD', 'Role', 'Email'])
                    st.session_state['_s3_emp_level_df'] = _df_el_emp

                    st.dataframe(
                        _df_el_emp,
                        use_container_width=True,
                        height=min(700, len(_df_el_emp) * 35 + 38),
                    )

                    _el_buf = BytesIO()
                    _df_el_emp.to_excel(_el_buf, index=False)
                    st.download_button(
                        label="📥 Download Employee Level Data",
                        data=_el_buf.getvalue(),
                        file_name=f"Employee_Level_{datetime.now().strftime('%Y%m%d')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="dl_emp_level"
                    )
                else:
                    st.info("No employee data found. Ensure the HC report is uploaded and cascade has been run.")

        # Helper: sanitize a string into a valid Excel sheet name (max 31 chars)
        def _xl_sheet(name, prefix=''):
            import re
            _s = re.sub(r'[/\\?\*\[\]:]', '_', str(name))
            _s = (prefix + _s) if prefix else _s
            return _s[:31]

        from io import BytesIO
        output = BytesIO()
        _log_event('start', "Export builder — generating Excel buffer")
        import time as _time_exp
        _t_exp = _time_exp.time()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            # Tab 1: Capacity Overview — Waterfall (transposed: metrics as rows, months as columns)
            _wf_exp = st.session_state.get('_wf_overall_export', pd.DataFrame())
            if not _wf_exp.empty:
                _wf_exp.to_excel(writer, sheet_name='Capacity_Overview_Waterfall')
            # Tab 1a: MRR Forecast — dedicated clean projection summary (M3-M7)
            _proj_exp_df = _build_proj_export_df(st.session_state.get('_projection_data', {}))
            if not _proj_exp_df.empty:
                _proj_exp_df.to_excel(writer, sheet_name='MRR_Forecast', index=False)
            # Tab 1aa: MRR Growth settings from Step 2
            _mrr_grow_exp = st.session_state.get('s2_mrr_growth_df', pd.DataFrame())
            if not _mrr_grow_exp.empty:
                _mrr_grow_exp.to_excel(writer, sheet_name='MRR_Growth_Settings', index=False)
            # Tab 1b: WF_POD sheets written below after all section DataFrames are built

            # Tab 1c: All Sr. Accountant waterfalls — full cascade format, stacked in one sheet
            _cli_exp   = st.session_state.final_dashboards.get('cliente', pd.DataFrame())
            _hc_xp     = st.session_state.get('hc_data', None)
            _duc_xp    = st.session_state.get('df_clients_unique', pd.DataFrame())
            _raw_xp    = st.session_state.get('df_clean', pd.DataFrame())
            _rb_xp     = st.session_state.get('calc_data', {}).get('df_resumen_base', pd.DataFrame())
            _wdx       = st.session_state.get('calc_data', {}).get('dict_workable_days', {})
            # Door count variation multiplier (per client per month) — published by Step 3 cascade
            _dc_mult_xp = st.session_state.get('_dc_mrr_mult', {}) or {}
            def _mrr_sum_dc_xp(_df, _mask, _month_idx):
                """Sum MRR for masked rows applying door count multiplier (or 1.0 default)."""
                if _df is None or _df.empty or 'MRR' not in _df.columns:
                    return 0.0
                rows = _df.loc[_mask] if hasattr(_mask, 'any') else _df.loc[_mask]
                if rows.empty:
                    return 0.0
                _mrr = pd.to_numeric(rows['MRR'], errors='coerce').fillna(0.0)
                if not _dc_mult_xp:
                    return float(_mrr.sum())
                _keys = rows.get('client_name', pd.Series('', index=rows.index)).astype(str).str.strip().str.lower()
                _mult = _keys.map(lambda k: _dc_mult_xp.get((k, _month_idx), 1.0))
                return float((_mrr.values * _mult.values).sum())
            if not _cli_exp.empty and 'Sr. Accountant' in _cli_exp.columns:
                _all_srs_exp = sorted(
                    _cli_exp['Sr. Accountant'].dropna().astype(str)
                    .replace('', pd.NA).dropna().unique().tolist()
                )
                def _srvx(df, col):
                    return float(df[col].sum()) if col in df.columns else 0.0
                def _srole_x(df, role, col):
                    _s = df[df['Required Role'] == role] if 'Required Role' in df.columns else pd.DataFrame()
                    return float(_s[col].sum()) if col in _s.columns else 0.0
                def _safe_nx(x):
                    try: return pd.to_numeric(x, errors='coerce').fillna(0.0)
                    except: return pd.Series([0.0])
                _sr_stacked_frames = []
                for _sr_nm in _all_srs_exp:
                    _sr_df   = _cli_exp[_cli_exp['Sr. Accountant'].astype(str) == _sr_nm].copy()
                    # HC for this Sr.
                    _sr_hcd  = {}
                    if _hc_xp:
                        _sr_hcd = (
                            _hc_xp.get('by_sr_email', {}).get(str(_sr_nm).strip().lower()) or
                            _hc_xp.get('by_lead_email', {}).get(str(_sr_nm).strip().lower()) or
                            _hc_xp.get('by_sr', {}).get(_sr_nm) or {}
                        )
                    _hcx_tot  = _sr_hcd.get('total', None)
                    _hcx_rl   = _sr_hcd.get('by_role', {})
                    _hcx_acc1 = float(_hcx_rl.get('Accountant I', 0))       if _hcx_tot else None
                    _hcx_acc2 = float(_hcx_rl.get('Accountant II', 0))      if _hcx_tot else None
                    _hcx_gen  = float(_hcx_rl.get('General Accountant', 0)) if _hcx_tot else None
                    _hcx_sr1  = 1.0                                           if _hcx_tot else None
                    # Clients for this Sr.
                    _sr_cli_set   = set(_sr_df['Client'].dropna().astype(str).str.strip().unique()) if 'Client' in _sr_df.columns else set()
                    _sr_cli_lower = {c.lower() for c in _sr_cli_set}
                    _sr_rw = (
                        _raw_xp[_raw_xp['client_name'].astype(str).str.strip().str.lower().isin(_sr_cli_lower)]
                        if not _raw_xp.empty and 'client_name' in _raw_xp.columns else pd.DataFrame()
                    )
                    # Property / door count (static)
                    if not _sr_rw.empty:
                        _sr_snap = _sr_rw.groupby('client_name', as_index=False).agg({
                            c: 'first' for c in ['Res Prop','Commercial Properties','Res doors','Commercial Doors']
                            if c in _sr_rw.columns
                        })
                        _prop_cx = int(_safe_nx(_sr_snap.get('Res Prop', 0)).sum() + _safe_nx(_sr_snap.get('Commercial Properties', 0)).sum())
                        _door_cx = int(_safe_nx(_sr_snap.get('Res doors', 0)).sum() + _safe_nx(_sr_snap.get('Commercial Doors', 0)).sum())
                    else:
                        _prop_cx = _door_cx = 0
                    _rows_x = {}
                    for _ii, _ms in enumerate(meses_proyeccion):
                        _c_fin  = f"M{_ii+1} ({_ms}) - Final Hours"
                        _c_fte  = f"M{_ii+1} ({_ms}) - Final FTEs"
                        _c_base = f"M{_ii+1} ({_ms}) - Base Hours"
                        _c_prod = f"M{_ii+1} ({_ms}) - Productive Hours"
                        _c_save = f"M{_ii+1} ({_ms}) - Auto Saving (Hrs)"
                        _c_plus = f"M{_ii+1} ({_ms}) - Adjustments (+) Hrs"
                        _c_minus= f"M{_ii+1} ({_ms}) - Adjustments (-) Hrs"
                        _fin_h  = _srvx(_sr_df, _c_fin)
                        _fte_t  = _srvx(_sr_df, _c_fte)
                        _base_h = _srvx(_sr_df, _c_base)
                        _save_h = _srvx(_sr_df, _c_save)
                        _adj_h  = _srvx(_sr_df, _c_plus) - _srvx(_sr_df, _c_minus)
                        # Productive hours
                        if not _rb_xp.empty and 'Client' in _rb_xp.columns and _c_prod in _rb_xp.columns:
                            _prod_h = float(_rb_xp[_rb_xp['Client'].astype(str).str.strip().str.lower().isin(_sr_cli_lower)][_c_prod].sum())
                        else:
                            _prod_h = _base_h
                        _shrink_h = max(0.0, _base_h - _prod_h)
                        # New / churn MRR + hours
                        _sr_new_h = _sr_churn_h = _sr_mrr = _sr_new_mrr = _sr_churn_mrr = 0.0
                        if not _duc_xp.empty and 'client_name' in _duc_xp.columns:
                            try:
                                _mes_d = today + relativedelta(months=_month_offsets[_ii])
                                _s_m   = pd.Timestamp(_mes_d.replace(day=1).date())
                                _e_m   = pd.Timestamp((_s_m + relativedelta(months=1) - relativedelta(days=1)).date())
                                _gl_d  = pd.to_datetime(_duc_xp.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                _fsd_d = pd.to_datetime(_duc_xp.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                                _mask_act = ((_gl_d.isna() | (_gl_d <= _e_m)) & (_fsd_d.isna() | (_fsd_d >= _s_m)) & _duc_xp['client_name'].isin(_sr_cli_set))
                                _sr_mrr = _mrr_sum_dc_xp(_duc_xp, _mask_act, _ii)
                                _mask_new = (_gl_d >= _s_m) & (_gl_d <= _e_m) & _duc_xp['client_name'].isin(_sr_cli_set)
                                _new_cn  = set(_duc_xp.loc[_mask_new, 'client_name'].astype(str).str.strip().str.lower())
                                _new_r   = _sr_df[_sr_df['Client'].astype(str).str.strip().str.lower().isin(_new_cn)]
                                _sr_new_h   = float(_new_r[_c_base].sum()) if _c_base in _new_r.columns else 0.0
                                _sr_new_mrr = _mrr_sum_dc_xp(_duc_xp, _mask_new, _ii)
                                _mask_churn = (_fsd_d >= _s_m) & (_fsd_d <= _e_m) & _duc_xp['client_name'].isin(_sr_cli_set)
                                _churn_cn   = set(_duc_xp.loc[_mask_churn, 'client_name'].astype(str).str.strip().str.lower())
                                _churn_r    = _sr_df[_sr_df['Client'].astype(str).str.strip().str.lower().isin(_churn_cn)]
                                _sr_churn_h   = float(_churn_r[_c_base].sum()) if _c_base in _churn_r.columns else 0.0
                                _sr_churn_mrr = _mrr_sum_dc_xp(_duc_xp, _mask_churn, _ii)
                            except Exception:
                                pass
                        # HC delta
                        _dx_tot  = round(_hcx_tot  - _fte_t,                                   2) if _hcx_tot  is not None else None
                        _dx_acc1 = round(_hcx_acc1 - _srole_x(_sr_df,'Accountant I',       _c_fte), 2) if _hcx_acc1 is not None else None
                        _dx_acc2 = round(_hcx_acc2 - _srole_x(_sr_df,'Accountant II',      _c_fte), 2) if _hcx_acc2 is not None else None
                        _dx_gen  = round(_hcx_gen  - (_srole_x(_sr_df,'General Accountant', _c_fte) + _srole_x(_sr_df, GA2_ROLE, _c_fte)), 2) if _hcx_gen  is not None else None
                        _dx_sr   = round(_hcx_sr1  - _srole_x(_sr_df,'Sr. Accountant',     _c_fte), 2) if _hcx_sr1  is not None else None
                        # Tickets / AHT (active clients this month)
                        _s_m2 = pd.Timestamp((today + relativedelta(months=_month_offsets[_ii])).replace(day=1).date())
                        _e_m2 = pd.Timestamp((_s_m2 + relativedelta(months=1) - relativedelta(days=1)).date())
                        if not _sr_rw.empty:
                            _gl_r  = pd.to_datetime(_sr_rw.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _fsd_r = pd.to_datetime(_sr_rw.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                            _sr_rw_m = _sr_rw[(_gl_r.isna() | (_gl_r <= _e_m2)) & (_fsd_r.isna() | (_fsd_r >= _s_m2))]
                        else:
                            _sr_rw_m = _sr_rw
                        _ptix = float(_safe_nx(_sr_rw_m.get('Closed tickets with Proc time', 0)).sum()) if not _sr_rw_m.empty else 0.0
                        _rtix = float(_safe_nx(_sr_rw_m.get('Closed tickets with rev time',  0)).sum()) if not _sr_rw_m.empty else 0.0
                        _paht = float(_safe_nx(_sr_rw_m.get('>>> FINAL Capacity Proc AHT',   0)).sum()) if not _sr_rw_m.empty else 0.0
                        _raht = float(_safe_nx(_sr_rw_m.get('>>> FINAL Capacity Rev AHT',    0)).sum()) if not _sr_rw_m.empty else 0.0
                        _tot_tix = _ptix + _rtix
                        _avg_aht = (_ptix * _paht + _rtix * _raht) / _tot_tix if _tot_tix > 0 else 0.0
                        _cap_prod_x = round(_prod_h / _fin_h * 100, 2) if _fin_h > 0 else None
                        _col_x = _ms   # month name as column key
                        _rows_x.setdefault("━ Required Hours",               {})[_col_x] = round(_fin_h, 1)
                        _rows_x.setdefault("  Current Customer Hours",       {})[_col_x] = round(_prod_h, 1) or None
                        _rows_x.setdefault("  Shrinkage (Hrs)",              {})[_col_x] = round(_shrink_h, 1) if _shrink_h > 0 else None
                        _rows_x.setdefault("  (+) New Customer Hours",       {})[_col_x] = round(_sr_new_h, 1) if _sr_new_h > 0 else None
                        _rows_x.setdefault("  (-) Confirmed Churn (Hrs)",    {})[_col_x] = round(_sr_churn_h, 1) if _sr_churn_h > 0 else None
                        _rows_x.setdefault("  (-) Automations",              {})[_col_x] = round(_save_h, 1) if _save_h > 0 else None
                        _rows_x.setdefault("  (+) Manual Adjustments",       {})[_col_x] = round(_adj_h, 1) if _adj_h != 0 else None
                        _rows_x.setdefault("(/) Capacity Productivity",      {})[_col_x] = _cap_prod_x
                        _rows_x.setdefault("━ Required HC (FTEs)",           {})[_col_x] = round(_fte_t, 2)
                        _rows_x.setdefault("  · Accountant I",               {})[_col_x] = round(_srole_x(_sr_df,'Accountant I',       _c_fte), 2)
                        _rows_x.setdefault("  · Accountant II",              {})[_col_x] = round(_srole_x(_sr_df,'Accountant II',      _c_fte), 2)
                        _rows_x.setdefault("  · General Accountant",         {})[_col_x] = round(_srole_x(_sr_df,'General Accountant', _c_fte), 2)
                        _rows_x.setdefault("  · General Accountant II",      {})[_col_x] = round(_srole_x(_sr_df, GA2_ROLE, _c_fte), 2)
                        _rows_x.setdefault("  · Sr. Accountant",             {})[_col_x] = round(_srole_x(_sr_df,'Sr. Accountant',     _c_fte), 2)
                        _rows_x.setdefault("━ Actual HC (Report)",           {})[_col_x] = _hcx_tot
                        _rows_x.setdefault("  · Accountant I (actual)",      {})[_col_x] = _hcx_acc1
                        _rows_x.setdefault("  · Accountant II (actual)",     {})[_col_x] = _hcx_acc2
                        _rows_x.setdefault("  · General Acc. (actual)",      {})[_col_x] = _hcx_gen
                        _rows_x.setdefault("  · Sr. Accountant (actual)",    {})[_col_x] = _hcx_sr1
                        _rows_x.setdefault("━ HC Δ (Actual − Required)",     {})[_col_x] = _dx_tot
                        _rows_x.setdefault("  · Δ Accountant I",             {})[_col_x] = _dx_acc1
                        _rows_x.setdefault("  · Δ Accountant II",            {})[_col_x] = _dx_acc2
                        _rows_x.setdefault("  · Δ General Accountant",       {})[_col_x] = _dx_gen
                        _rows_x.setdefault("  · Δ Sr. Accountant",           {})[_col_x] = _dx_sr
                        # Tasks HC delta — executor roles only (AC1 + AC2 + GA)
                        _s_tasks_req_v   = (round(_srole_x(_sr_df,'Accountant I',       _c_fte), 2)
                                          + round(_srole_x(_sr_df,'Accountant II',      _c_fte), 2)
                                          + round(_srole_x(_sr_df,'General Accountant', _c_fte), 2)
                                          + round(_srole_x(_sr_df, GA2_ROLE, _c_fte), 2))
                        _s_tasks_hired_v = ((_hcx_acc1 or 0) + (_hcx_acc2 or 0) + (_hcx_gen or 0)) if _hcx_acc1 is not None else None
                        _s_tasks_delta_v = round(_s_tasks_hired_v - _s_tasks_req_v, 2) if _s_tasks_hired_v is not None else None
                        _rows_x.setdefault("━ Tasks HC Required",            {})[_col_x] = round(_s_tasks_req_v, 2)
                        _rows_x.setdefault("━ Tasks HC Hired",               {})[_col_x] = _s_tasks_hired_v
                        _rows_x.setdefault("━ Δ Tasks HC (Over/Under)",      {})[_col_x] = _s_tasks_delta_v
                        _rows_x.setdefault("━ MRR ($)",                      {})[_col_x] = round(_sr_mrr, 2) if _sr_mrr else None
                        _rows_x.setdefault("  (+) New MRR ($)",              {})[_col_x] = round(_sr_new_mrr, 2) if _sr_new_mrr else None
                        _rows_x.setdefault("  (-) Churn MRR ($)",            {})[_col_x] = round(_sr_churn_mrr, 2) if _sr_churn_mrr else None
                        _rows_x.setdefault("━ Property Count",               {})[_col_x] = _prop_cx or None
                        _rows_x.setdefault("  Doors",                        {})[_col_x] = _door_cx or None
                        _rows_x.setdefault("  Tickets to Process",           {})[_col_x] = int(_ptix) if _ptix else None
                        _rows_x.setdefault("  Tickets to Review",            {})[_col_x] = int(_rtix) if _rtix else None
                        _rows_x.setdefault("  AHT (min)",                    {})[_col_x] = round(_avg_aht, 1) if _avg_aht else None
                        _rows_x.setdefault("━ Working Days",                 {})[_col_x] = _wdx.get(_ii, 21)
                        # Per-client FTE breakdown
                        for _cn in sorted(_sr_cli_set):
                            _cli_sub_x = _sr_df[_sr_df['Client'].astype(str).str.strip() == _cn]
                            _rows_x.setdefault(f"  · {_cn}", {})[_col_x] = round(float(_cli_sub_x[_c_fte].sum()) if _c_fte in _cli_sub_x.columns else 0.0, 2)
                    _df_sr_blk = pd.DataFrame(_rows_x, index=meses_proyeccion).T
                    _hdr_frame  = pd.DataFrame({_ms: [_sr_nm] for _ms in meses_proyeccion}, index=[f'▶ {_sr_nm}'])
                    _blank_frame = pd.DataFrame({_ms: [None]   for _ms in meses_proyeccion}, index=[''])
                    _sr_stacked_frames.extend([_hdr_frame, _df_sr_blk, _blank_frame])
                if _sr_stacked_frames:
                    _combined_sr = pd.concat(_sr_stacked_frames)
                    _combined_sr.index.name = 'Sr. Accountant / Metric'
                    _combined_sr.to_excel(writer, sheet_name='Sr_Accountant_Waterfalls')
            # Tab 2: General Waterfall Summary (raw month-level data)
            st.session_state.final_dashboards['general'].to_excel(writer, index=False, sheet_name='General_Summary')
            # Tab 3: Summary by POD
            _pod_summary_df = st.session_state.final_dashboards.get('pod', pd.DataFrame())
            _pod_summary_df.to_excel(writer, index=False, sheet_name='Summary_by_POD')
            # Tab 3a: POD FTE summary + Over/Under (with SA / Task HC) — same tables as the By POD section
            for _sn_pe, _df_pe in {**(st.session_state.get('_sam_summary_export') or {}), **(st.session_state.get('_pod_summary_export') or {})}.items():
                if _df_pe is not None and not _df_pe.empty:
                    _df_pe.to_excel(writer, sheet_name=_sn_pe)
            # Tab 4: POD x Sr. Accountant — aggregated by POD + Sr. (no Client column)
            _cli_pod_sr = st.session_state.final_dashboards['cliente'].copy()
            _psr_grp_cols = [c for c in ['POD', 'Sr. Accountant', 'Required Role'] if c in _cli_pod_sr.columns]
            _psr_num_cols = [c for c in _cli_pod_sr.columns if c not in _psr_grp_cols and c != 'Client']
            if _psr_grp_cols:
                _cli_pod_sr = _cli_pod_sr.groupby(_psr_grp_cols, as_index=False)[_psr_num_cols].sum()
                _cli_pod_sr = _cli_pod_sr.sort_values(_psr_grp_cols)
            _cli_pod_sr.to_excel(writer, index=False, sheet_name='POD_x_SrAccountant')
            # Tab 5: Client & Role Summary (Cascade) — full detail with CLIENT TOTAL rows
            _cli_raw_exp = st.session_state.final_dashboards['cliente'].copy()
            _cli_grp_exp = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID', 'Required Role'] if c in _cli_raw_exp.columns]
            _cli_id_exp  = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID'] if c in _cli_raw_exp.columns]
            _cli_num_exp = [c for c in _cli_raw_exp.columns if c not in _cli_grp_exp]
            _cli_exp_frames = []
            _cli_grp_by_exp = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID'] if c in _cli_raw_exp.columns]
            _log_event('info',
                f"Client_Role_Detail source has 'Record ID': {'Record ID' in _cli_raw_exp.columns} · "
                f"blank Record ID rows: {int((_cli_raw_exp.get('Record ID', pd.Series(dtype=str)) == '').sum())}"
                if 'Record ID' in _cli_raw_exp.columns else
                "Client_Role_Detail source MISSING 'Record ID' column entirely")
            for _ck_exp, _cs_exp in _cli_raw_exp.groupby(_cli_grp_by_exp, sort=False):
                _cli_exp_frames.append(_cs_exp)
                _tot_exp = {c: '' for c in _cli_raw_exp.columns}
                for _ic in _cli_id_exp:
                    _tot_exp[_ic] = _cs_exp[_ic].iloc[0] if not _cs_exp.empty else ''
                if 'Required Role' in _tot_exp:
                    _tot_exp['Required Role'] = '>>> CLIENT TOTAL'
                for _nc in _cli_num_exp:
                    try:    _tot_exp[_nc] = _cs_exp[_nc].sum()
                    except: _tot_exp[_nc] = ''
                _cli_exp_frames.append(pd.DataFrame([_tot_exp]))
            _cli_detail_exp = pd.concat(_cli_exp_frames, ignore_index=True) if _cli_exp_frames else _cli_raw_exp
            _cli_detail_rid_exp = _insert_rid_after_client(_cli_detail_exp)
            _cli_detail_rid_exp.to_excel(writer, index=False, sheet_name='Client_Role_Detail')
            # Tab 6: Baseline Audit — most detailed level (drop internal email cols)
            if not st.session_state.final_dashboards.get('baseline', pd.DataFrame()).empty:
                _bl_exp = st.session_state.final_dashboards['baseline'].copy()
                _bl_exp = _bl_exp[[c for c in _bl_exp.columns if c not in {'Processor Email', 'Reviewer Email'}]]
                _insert_rid_after_client(_bl_exp).to_excel(writer, index=False, sheet_name='Baseline_Audit')
            # Tab 7: Employee Level
            _el_df_exp = st.session_state.get('_s3_emp_level_df', pd.DataFrame())
            if not _el_df_exp.empty:
                _el_df_exp.to_excel(writer, index=False, sheet_name='Employee_Level')
            # Tab 8: Client Management Hrs — computed inline so it's always fresh
            # Covers 3 roles: Sr. Accountant, Assistant Manager, General Accountant
            # (only those "with clients" = email appears in srs sheet)
            _sr_df_x = pd.DataFrame()
            _sr_hc_exp  = _ensure_am_ga_maps(st.session_state.get('hc_data', None))
            _sr_wday_exp = st.session_state.get('calc_data', {}).get('dict_workable_days', {})
            if _sr_hc_exp and _sr_wday_exp:
                _SR_OPS_FIXED_X = 35.0;  _SR_OPS_VAR_X = 1.5
                _SR_HRS_DAY_X   = 7.5;   _SR_BASE_DAYS_X = 20;  _SR_THRESH_X = 7.0
                _DR_MIN_X, _DR_MAX_X   = 7, 9
                _CLI_MIN_X, _CLI_MAX_X = 3, 5
                _sr_mi_x     = st.session_state.get('_sr_ratios_month', None)
                _sr_opts_x   = [f"M{i+1} — {m}" for i, m in enumerate(meses_proyeccion)]
                _sr_mi_idx_x = _sr_opts_x.index(_sr_mi_x) if _sr_mi_x in _sr_opts_x else 0
                _sr_ndays_x  = _sr_wday_exp.get(_sr_mi_idx_x, 20)
                _df_cx    = st.session_state.get('df_clean', pd.DataFrame())
                _srs_rd_x = st.session_state.get('_srs_ratios_data', {})
                _srs_rid_map_x = st.session_state.get('_srs_rid_email_map', {}) or {}
                _with_clients_emails = _get_srs_emails_with_clients()
                _person_extras_x = _build_person_client_extras(_srs_rid_map_x)
                # ── Client count by email: srs sheet (authoritative) or df_clean FSD fallback ──
                if _srs_rd_x.get('cli_cnt_by_email'):
                    _sr_cli_x = dict(_srs_rd_x['cli_cnt_by_email'])
                else:
                    _sr_cli_x = {}
                    if not _df_cx.empty and 'Sr. Accountant' in _df_cx.columns and 'client_name' in _df_cx.columns:
                        _n2e_x    = {str(_n).lower().strip(): str(_d.get('email', '')).lower().strip()
                                     for _n, _d in (_sr_hc_exp.get('by_sr', {}) or {}).items()
                                     if str(_d.get('email', '')).strip()}
                        _fsd_cx    = pd.to_datetime(_df_cx.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                        _today_cx  = pd.Timestamp.today().normalize()
                        _active_cx = _df_cx[_fsd_cx.isna() | (_fsd_cx >= _today_cx)]
                        _active_cx = _active_cx[_active_cx['Sr. Accountant'].astype(str).str.strip().ne('')]
                        _sr_col_x  = _active_cx['Sr. Accountant'].astype(str).str.lower().str.strip()
                        _norm_x    = _sr_col_x.apply(lambda v: _n2e_x.get(v, v) if '@' not in v else v)
                        _sr_cli_x  = _active_cx.groupby(_norm_x)['client_name'].nunique().to_dict()
                # ── Client count for AMs & GAs: count assignments in srs map ──
                _all_role_cli_cnt = dict(_sr_cli_x)
                for _hid, _em in _srs_rid_map_x.items():
                    _ek = str(_em).strip().lower()
                    if _ek and '@' in _ek and _ek not in _all_role_cli_cnt:
                        _all_role_cli_cnt[_ek] = sum(
                            1 for _h2, _e2 in _srs_rid_map_x.items()
                            if str(_e2).strip().lower() == _ek
                        )
                # ── Apply share weights to hours (shared-client math, zero-div safe) ──
                _sw_rid_x  = _srs_rd_x.get('share_weight_rid',  {})
                _sw_name_x = _srs_rd_x.get('share_weight_name', {})
                _df_cxw = _df_cx.copy()
                if (_sw_rid_x or _sw_name_x) and not _df_cxw.empty:
                    _rid_s_x  = (_df_cxw['record_id'].astype(str).str.strip()
                                 if 'record_id' in _df_cxw.columns
                                 else pd.Series('', index=_df_cxw.index))
                    _name_s_x = (_df_cxw['client_name'].astype(str).str.lower().str.strip()
                                 if 'client_name' in _df_cxw.columns
                                 else pd.Series('', index=_df_cxw.index))
                    _w_vals_x = [_sw_rid_x.get(r) or _sw_name_x.get(n) or 1.0
                                 for r, n in zip(_rid_s_x, _name_s_x)]
                    _df_cxw['_w'] = _w_vals_x
                    for _hcol_x in ['Capacity Processing Hours', 'Capacity reviewing hours']:
                        if _hcol_x in _df_cxw.columns:
                            _df_cxw[_hcol_x] = (
                                pd.to_numeric(_df_cxw[_hcol_x], errors='coerce').fillna(0.0)
                                * _df_cxw['_w']
                            )
                # Productive hours per email (sum where they are processor + reviewer)
                _sr_prh_x = {}
                if ('processor' in _df_cxw.columns and 'Capacity Processing Hours' in _df_cxw.columns
                        and 'reviewer' in _df_cxw.columns and 'Capacity reviewing hours' in _df_cxw.columns):
                    _pm_x = _df_cxw.groupby(_df_cxw['processor'].astype(str).str.lower().str.strip())['Capacity Processing Hours'].sum().to_dict()
                    _rm_x = _df_cxw.groupby(_df_cxw['reviewer'].astype(str).str.lower().str.strip())['Capacity reviewing hours'].sum().to_dict()
                    for _ex in set(_pm_x) | set(_rm_x):
                        _sr_prh_x[_ex] = float(_pm_x.get(_ex, 0.0)) + float(_rm_x.get(_ex, 0.0))
                # MEC & OTHER hours per email by IDEAL role (Sr/AM/GA)
                # For each role, sum hours where Ideal Proc/Rev == role AND type in (MEC, OTHER)
                def _mec_other_by_role(ideal_role):
                    _mec, _oth = {}, {}
                    _need = ['Ideal Proc', 'Ideal Rev', 'Capacity Processing Hours',
                             'Capacity reviewing hours', 'type', ideal_role]
                    if _df_cxw.empty or not all(c in _df_cxw.columns for c in _need):
                        return _mec, _oth
                    _sk = _df_cxw[ideal_role].astype(str).str.lower().str.strip()
                    _ip = _df_cxw['Ideal Proc'].astype(str).str.strip()
                    _ir = _df_cxw['Ideal Rev'].astype(str).str.strip()
                    _ty = _df_cxw['type'].astype(str).str.strip().str.upper()
                    _ph = pd.to_numeric(_df_cxw['Capacity Processing Hours'], errors='coerce').fillna(0.0)
                    _rh = pd.to_numeric(_df_cxw['Capacity reviewing hours'],  errors='coerce').fillna(0.0)
                    _cp = pd.concat([
                        pd.DataFrame({'_p': _sk[_ip==ideal_role], '_ty': _ty[_ip==ideal_role], '_h': _ph[_ip==ideal_role]}),
                        pd.DataFrame({'_p': _sk[_ir==ideal_role], '_ty': _ty[_ir==ideal_role], '_h': _rh[_ir==ideal_role]}),
                    ], ignore_index=True)
                    if not _cp.empty:
                        _piv = _cp.groupby(['_p','_ty'])['_h'].sum().unstack(fill_value=0.0)
                        _mec = _piv.get('MEC',   pd.Series(dtype=float)).to_dict()
                        _oth = _piv.get('OTHER', pd.Series(dtype=float)).to_dict()
                    return _mec, _oth
                _sr_mec_x,  _sr_oth_x  = _mec_other_by_role('Sr. Accountant')
                # AM uses Sr's MEC concept since "Asst. Manager" may not appear as ideal role
                # (the col 'Sr. Accountant' in df_clean holds the assigned email; for AMs/GAs same data path)
                _am_mec_x,  _am_oth_x  = _sr_mec_x,  _sr_oth_x   # AMs share the same MEC pool by email
                _ga_mec_x,  _ga_oth_x  = _sr_mec_x,  _sr_oth_x   # GAs idem (MEC pool keyed by email)
                def _ast_x(p):
                    if p > _SR_THRESH_X:   return '🟢 Available'
                    if p >= -_SR_THRESH_X: return '✅ On Track'
                    return '🔴 Potential Burnout'
                _sr_rows_x = []
                # Build unified list: (role_label, email, info_dict, ops_formula_apply)
                # ops_formula_apply=True → uses (35 + 1.5×DR); False → Ops = 0 (GA)
                _role_sources = [
                    ('Sr. Accountant',         _sr_hc_exp.get('by_sr_email', {}) or {}, True),
                    ('Principal Accountant',   _sr_hc_exp.get('by_principal_acct_email', {}) or {}, True),
                    ('Accounting Manager',     _sr_hc_exp.get('by_acctmgr_email', {}) or {}, True),
                    ('Sr. Accounting Manager', _sr_hc_exp.get('by_sracctmgr_email', {}) or {}, True),
                    ('General Accountant',     _sr_hc_exp.get('by_ga_email', {}) or {}, False),
                ]
                for _role_lbl, _src_map, _apply_ops in _role_sources:
                    for _eml, _info in _src_map.items():
                        _eml_n = str(_eml).strip().lower()
                        # "with clients" filter (skip if not in srs map) — Srs are always included for back-compat
                        if _role_lbl != 'Sr. Accountant' and _eml_n not in _with_clients_emails:
                            continue
                        _drc_x = int(_info.get('dr_total', 0))
                        _sdt_x = _info.get('start_date', pd.NaT)
                        _sc_x  = _sr_ndays_x / _SR_BASE_DAYS_X
                        _oph_x = ((_SR_OPS_FIXED_X + _SR_OPS_VAR_X * _drc_x) * _sc_x) if _apply_ops else 0.0
                        _toh_x = _SR_HRS_DAY_X * _sr_ndays_x
                        _cph_x = max(_toh_x - _oph_x, 0.0)
                        _prh_v = float(_sr_prh_x.get(_eml_n, 0.0))
                        _rmh_x = _toh_x - _prh_v - _oph_x
                        _pct_x = (_rmh_x / _toh_x * 100) if _toh_x > 0 else 0.0
                        _clh_x = float(_sr_mec_x.get(_eml_n, 0.0)) + float(_sr_oth_x.get(_eml_n, 0.0))
                        _rmm_x = _toh_x - _clh_x - _oph_x
                        _ptm_x = (_rmm_x / _toh_x * 100) if _toh_x > 0 else 0.0
                        _cli_c = int(_all_role_cli_cnt.get(_eml_n, 0))
                        _drf_x = '✅' if _DR_MIN_X  <= _drc_x  <= _DR_MAX_X  else ('⬇️' if _drc_x  < _DR_MIN_X  else '⬆️')
                        _clf_x = '✅' if _CLI_MIN_X <= _cli_c <= _CLI_MAX_X else ('⬇️' if _cli_c < _CLI_MIN_X else '⬆️')
                        # GA has no DR by definition — show '—' instead of '⬇️ 0'
                        _dr_display = '—' if not _apply_ops else f"{_drc_x} {_drf_x}"
                        _extras_x = _person_extras_x.get(_eml_n, {})
                        _sr_rows_x.append({
                            'POD':                               str(_info.get('pod', '')),
                            'Role':                              _role_lbl,
                            'Email':                             _eml_n,
                            'Period':                            meses_proyeccion[_sr_mi_idx_x],
                            'Hire Date':                         pd.Timestamp(_sdt_x).strftime('%Y-%m-%d') if pd.notna(_sdt_x) else '—',
                            'Direct Reports':                    _dr_display,
                            'Clients Assigned':                  f"{_cli_c} {_clf_x}",
                            'MRR ($)':                            round(_extras_x.get('mrr', 0.0), 2),
                            'Client Status':                      _extras_x.get('status', '—'),
                            'Client Names':                       _extras_x.get('client_names', ''),
                            'Record IDs':                         _extras_x.get('record_ids', ''),
                            'Productive Hrs':                    round(_prh_v, 1),
                            'Total Work Hours':                  round(_toh_x, 1),
                            'Ops Rhythm Hrs':                    round(_oph_x, 1),
                            'Productive Capacity (After Ops R)': round(_cph_x, 1),
                            'Remaining Hrs':                     round(_rmh_x, 1),
                            '% Remaining':                       round(_pct_x, 1),
                            'Status':                            _ast_x(_pct_x),
                            'MEC & Other Client Hrs':            round(_clh_x, 1),
                            'Remaining Hrs (MEC)':               round(_rmm_x, 1),
                            '% Remaining (MEC)':                 round(_ptm_x, 1),
                            'Status (MEC)':                      _ast_x(_ptm_x),
                        })
                if _sr_rows_x:
                    _sr_df_x = pd.DataFrame(_sr_rows_x).sort_values(['POD', 'Role', 'Email']).reset_index(drop=True)
                    _sr_df_x.to_excel(writer, index=False, sheet_name='Client_Management_Hrs')
                    st.session_state['_s3_sr_ratios_df'] = _sr_df_x.copy()
                # Diagnostic: counts per role in the final table
                _cmh_counts = {'Sr': len(_sr_hc_exp.get('by_sr_email', {}) or {}),
                               'AM': len(_sr_hc_exp.get('by_am_email', {}) or {}),
                               'GA': len(_sr_hc_exp.get('by_ga_email', {}) or {})}
                _cmh_with_clients = len(_with_clients_emails)
                _cmh_rows = len(_sr_rows_x)
                st.session_state['_cmh_diag'] = (
                    f"Client_Management_Hrs: {_cmh_rows} rows total · "
                    f"HC maps [Sr:{_cmh_counts['Sr']} AM:{_cmh_counts['AM']} GA:{_cmh_counts['GA']}] · "
                    f"emails with clients (srs map): {_cmh_with_clients}"
                )
            # Tab 9: Client FTEs by Month — POD + Sr. + Client totals across all roles
            _cli_fte_df  = pd.DataFrame()
            _cli_fte_src = st.session_state.final_dashboards.get('cliente', pd.DataFrame())
            if not _cli_fte_src.empty:
                _fte_id_cols  = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Record ID'] if c in _cli_fte_src.columns]
                _log_event('info',
                    f"Client_FTEs_by_Month source columns: {list(_cli_fte_src.columns)[:8]}... "
                    f"(has 'Record ID': {'Record ID' in _cli_fte_src.columns}) · id cols used: {_fte_id_cols}")
                _fte_m_cols   = [c for c in _cli_fte_src.columns if '- Final FTEs' in c]
                _fte_hrs_cols = [c for c in _cli_fte_src.columns if '- Final Hours' in c]
                _fte_keep     = _fte_id_cols + _fte_m_cols + _fte_hrs_cols
                if _fte_id_cols and _fte_m_cols:
                    _cli_fte_df = (
                        _cli_fte_src[_fte_keep]
                        .groupby(_fte_id_cols, as_index=False)[_fte_m_cols + _fte_hrs_cols].sum()
                        .sort_values(_fte_id_cols)
                        .reset_index(drop=True)
                    )
                    # Inject current MRR from client_master_map (includes HubSpot overrides)
                    _cmap_exp = st.session_state.get('client_master_map', pd.DataFrame())
                    _mrr_lkp  = {}
                    if not _cmap_exp.empty and 'client_name' in _cmap_exp.columns and 'mrr' in _cmap_exp.columns:
                        _mrr_lkp = dict(zip(
                            _cmap_exp['client_name'].astype(str).str.lower().str.strip(),
                            pd.to_numeric(_cmap_exp['mrr'], errors='coerce').fillna(0.0)
                        ))
                    if 'Client' in _cli_fte_df.columns:
                        _mrr_insert_after = 'Record ID' if 'Record ID' in _cli_fte_df.columns else 'Client'
                        _cli_fte_df.insert(
                            _cli_fte_df.columns.get_loc(_mrr_insert_after) + 1,
                            'MRR ($)',
                            _cli_fte_df['Client'].astype(str).str.lower().str.strip().map(_mrr_lkp).fillna(0.0)
                        )
                    # Rename columns: "M1 (Jan 2026) - Final FTEs" → "M1 FTEs", etc.
                    _fte_rename = {}
                    for _c in _fte_m_cols:
                        _lbl = _c.split(' - ')[0]   # e.g. "M1 (Jan 2026)"
                        _fte_rename[_c] = f"{_lbl} FTEs"
                    for _c in _fte_hrs_cols:
                        _lbl = _c.split(' - ')[0]
                        _fte_rename[_c] = f"{_lbl} Hrs"
                    _cli_fte_df.rename(columns=_fte_rename, inplace=True)
                    _cli_fte_df.to_excel(writer, index=False, sheet_name='Client_FTEs_by_Month')
            # Tab 10: Client MRR by Month
            _cmrr_exp = st.session_state.final_dashboards.get('client_mrr', pd.DataFrame())
            if not _cmrr_exp.empty:
                _cmrr_exp.to_excel(writer, index=False, sheet_name='Client_MRR')
            # Tab 11: Client Mapping — HubSpot ID → Sr. email, Client Name, Client Status
            # Reads srs + dc LIVE from vol bytes each run. No reliance on session_state caches.
            def _hid_int(v):
                try:    return int(float(str(v).strip().replace(',', '')))
                except: return None
            def _ci_col_lookup(df_x, *candidates_contains):
                """Find first col where ALL terms in any candidate group are in col name (lower)."""
                for col in df_x.columns:
                    cl = str(col).lower().strip()
                    for group in candidates_contains:
                        if all(t in cl for t in group):
                            return col
                return None
            _sr_int_map = {}   # int(hubspot_id) → email
            _cm_rows    = {}   # int(hubspot_id) → {client_name, client_status}
            _cm_dbg     = {'src_srs': 0, 'src_dc': 0, 'src_dfcl': 0, 'src_hs': 0}
            _vol_bytes  = st.session_state.get('_vol_file_bytes', None)
            # Fallback: read bytes directly from the live file_uploader widget if cache is stale
            if not _vol_bytes:
                _live_up = st.session_state.get('main_data_upload', None)
                if _live_up is not None:
                    try:
                        _live_up.seek(0)
                        _vol_bytes = _live_up.read()
                        _live_up.seek(0)
                        st.session_state['_vol_file_bytes'] = _vol_bytes
                    except Exception:
                        pass
            _dfcl_exp   = st.session_state.get('df_clean', pd.DataFrame())
            _hs_exp     = st.session_state.get('hs_parsed')
            from io import BytesIO as _BIO
            # ── SRS sheet: try vol bytes first, then cached raw ──────────────
            _srs_now = pd.DataFrame()
            if _vol_bytes:
                try:
                    _xln = pd.ExcelFile(_BIO(_vol_bytes))
                    if 'srs' in _xln.sheet_names:
                        _srs_now = pd.read_excel(_BIO(_vol_bytes), sheet_name='srs')
                        _srs_now.columns = _srs_now.columns.astype(str).str.strip()
                except Exception as _e_srs:
                    st.warning(f"⚠️ Client_Mapping: srs bytes read failed — {_e_srs}")
            if _srs_now.empty:
                _srs_now = st.session_state.get('_srs_sheet_raw', pd.DataFrame())
            if not _srs_now.empty:
                _e_c = _ci_col_lookup(_srs_now, ('email',))
                _r_c = _ci_col_lookup(_srs_now, ('hubspot', 'id'), ('record', 'id'))
                if _e_c and _r_c:
                    for _r, _e in zip(_srs_now[_r_c], _srs_now[_e_c]):
                        _ki = _hid_int(_r)
                        _ei = str(_e).strip().lower()
                        if _ki and '@' in _ei:
                            _sr_int_map[_ki] = _ei
                            _cm_dbg['src_srs'] += 1
            # Fallback Sr. map: df_clean (already enriched with srs at upload)
            if not _dfcl_exp.empty:
                _rid_c = _ci_col_lookup(_dfcl_exp, ('record_id',), ('record', 'id'), ('hubspot', 'id'))
                _sr_c  = _ci_col_lookup(_dfcl_exp, ('sr. accountant',), ('sr accountant',))
                if _rid_c and _sr_c:
                    for _r, _e in zip(_dfcl_exp[_rid_c], _dfcl_exp[_sr_c]):
                        _ki = _hid_int(_r)
                        _ei = str(_e).strip().lower()
                        if _ki and '@' in _ei and _ki not in _sr_int_map:
                            _sr_int_map[_ki] = _ei
                            _cm_dbg['src_dfcl'] += 1
            # ── DC sheet: try vol bytes first, then cached raw ───────────────
            _dc_now = pd.DataFrame()
            if _vol_bytes:
                try:
                    _xln = pd.ExcelFile(_BIO(_vol_bytes))
                    if 'dc' in _xln.sheet_names:
                        _dc_now = pd.read_excel(_BIO(_vol_bytes), sheet_name='dc')
                        _dc_now.columns = _dc_now.columns.astype(str).str.strip()
                except Exception as _e_dc:
                    st.warning(f"⚠️ Client_Mapping: dc bytes read failed — {_e_dc}")
            if _dc_now.empty:
                _dc_now = st.session_state.get('_dc_sheet_raw', pd.DataFrame())
            if not _dc_now.empty:
                _dc_rid  = _ci_col_lookup(_dc_now, ('record', 'id'), ('hubspot', 'id'))
                _dc_name = _ci_col_lookup(_dc_now, ('company', 'name'), ('client', 'name'))
                _dc_lc   = _ci_col_lookup(_dc_now, ('lifecycle',))
                if _dc_rid:
                    for _, _row in _dc_now.iterrows():
                        _ki = _hid_int(_row.get(_dc_rid))
                        if not _ki: continue
                        _lc = str(_row.get(_dc_lc, '') or '') if _dc_lc else ''
                        if 'churn' in _lc.lower(): continue
                        _nm = str(_row.get(_dc_name, '') or '') if _dc_name else ''
                        _cm_rows[_ki] = {'client_name': _nm, 'client_status': _lc}
                        _cm_dbg['src_dc'] += 1
            # Fallback universe: df_clean (when dc not available)
            if not _cm_rows and not _dfcl_exp.empty:
                _rid_c = _ci_col_lookup(_dfcl_exp, ('record_id',), ('record', 'id'), ('hubspot', 'id'))
                _nm_c  = _ci_col_lookup(_dfcl_exp, ('client_name',), ('client', 'name'), ('company',))
                if _rid_c:
                    _nm_series = _dfcl_exp[_nm_c] if _nm_c else pd.Series('', index=_dfcl_exp.index)
                    for _r, _nm in zip(_dfcl_exp[_rid_c], _nm_series):
                        _ki = _hid_int(_r)
                        if _ki:
                            _cm_rows.setdefault(_ki, {'client_name': str(_nm), 'client_status': ''})
            # ── HubSpot file: adds/overwrites ─────────────────────────────────
            if _hs_exp is not None and not _hs_exp.empty:
                _hs_rid  = _ci_col_lookup(_hs_exp, ('record_id',), ('record', 'id'), ('hubspot', 'id'))
                _hs_name = _ci_col_lookup(_hs_exp, ('client_name',), ('company', 'name'), ('company',))
                _hs_lc   = _ci_col_lookup(_hs_exp, ('_lifecycle',), ('lifecycle',))
                if _hs_rid:
                    for _, _row in _hs_exp.iterrows():
                        _ki = _hid_int(_row.get(_hs_rid))
                        if not _ki: continue
                        _lc = str(_row.get(_hs_lc, '') or '') if _hs_lc else ''
                        if 'churn' in _lc.lower():
                            _cm_rows.pop(_ki, None)
                            continue
                        _nm = str(_row.get(_hs_name, '') or '') if _hs_name else ''
                        _cm_rows[_ki] = {'client_name': _nm, 'client_status': _lc}
                        _cm_dbg['src_hs'] += 1
            # ── Build final DF + diagnostic message ───────────────────────────
            _cm_df = pd.DataFrame([
                {
                    'HubSpot ID':           _ki,
                    'Sr. Accountant Email': _sr_int_map.get(_ki, 'Pending to Map'),
                    'Client Name':          _dat['client_name'],
                    'Client Status':        _dat['client_status'],
                }
                for _ki, _dat in sorted(_cm_rows.items())
            ]) if _cm_rows else pd.DataFrame(columns=['HubSpot ID', 'Sr. Accountant Email', 'Client Name', 'Client Status'])
            _cm_df.to_excel(writer, index=False, sheet_name='Client_Mapping')
            st.session_state['_cm_diag'] = (
                f"Client_Mapping built: {len(_cm_df)} rows · "
                f"Sr map: {len(_sr_int_map)} · "
                f"sources [srs:{_cm_dbg['src_srs']} dc:{_cm_dbg['src_dc']} df_clean:{_cm_dbg['src_dfcl']} hs:{_cm_dbg['src_hs']}] · "
                f"vol_bytes:{'yes' if _vol_bytes else 'NO'}"
            )
            # Tabs 12 + 13: Org Chart + Non-Delivery Department Ratios
            _hc_raw_for_org = st.session_state.get('_hc_raw_df', pd.DataFrame())
            if (_hc_raw_for_org is None or _hc_raw_for_org.empty) and st.session_state.get('_hc_file_bytes'):
                try:
                    _hc_raw_for_org = pd.read_excel(BytesIO(st.session_state['_hc_file_bytes']),
                                                    sheet_name='Weekly Report')
                except Exception:
                    _hc_raw_for_org = pd.DataFrame()
            try:
                _write_org_chart_sheet(writer, _hc_raw_for_org)
            except Exception as _e_org:
                st.warning(f"⚠️ Org Chart sheet failed: {_e_org}")
            # Resolve attrition (monthly, decimal) + active clients (use Client_Mapping size)
            try:
                _attr_monthly = float(st.session_state.get('gp_att', 3.0)) / 100.0
            except Exception:
                _attr_monthly = None
            _active_clients_n = len(_cm_df) if not _cm_df.empty else None
            try:
                _write_non_delivery_sheet(writer, _hc_raw_for_org, _attr_monthly, _active_clients_n)
            except Exception as _e_nd:
                st.warning(f"⚠️ Non-Delivery Dept Ratios sheet failed: {_e_nd}")
            # Client Management Hrs Methodology — explanatory sheet (linked from every WF_POD)
            _meth_ws = writer.book.add_worksheet('Client_Mgmt_Methodology')
            _meth_book = writer.book
            _f_title = _meth_book.add_format({'bold': True, 'font_size': 16, 'font_color': '#1F3864', 'valign': 'vcenter'})
            _f_h1    = _meth_book.add_format({'bold': True, 'font_size': 13, 'font_color': '#FFFFFF', 'bg_color': '#1F3864',
                                              'valign': 'vcenter', 'align': 'left', 'left': 0, 'right': 0})
            _f_h2    = _meth_book.add_format({'bold': True, 'font_size': 11, 'font_color': '#1F3864', 'valign': 'top'})
            _f_body  = _meth_book.add_format({'text_wrap': True, 'valign': 'top', 'font_size': 11})
            _f_form  = _meth_book.add_format({'font_name': 'Consolas', 'font_size': 10, 'bg_color': '#F2F2F2',
                                              'text_wrap': True, 'valign': 'top', 'left': 1, 'right': 1, 'top': 1, 'bottom': 1,
                                              'border_color': '#BFBFBF'})
            _f_red   = _meth_book.add_format({'bold': True, 'font_color': '#C00000', 'font_size': 11, 'valign': 'top'})
            _f_grn   = _meth_book.add_format({'bold': True, 'font_color': '#00B050', 'font_size': 11, 'valign': 'top'})
            _f_blu   = _meth_book.add_format({'bold': True, 'font_color': '#4472C4', 'font_size': 11, 'valign': 'top'})
            _f_tbl_h = _meth_book.add_format({'bold': True, 'bg_color': '#1F3864', 'font_color': '#FFFFFF',
                                              'align': 'center', 'valign': 'vcenter', 'border': 1})
            _f_tbl   = _meth_book.add_format({'border': 1, 'valign': 'vcenter', 'align': 'center'})
            _f_tbl_l = _meth_book.add_format({'border': 1, 'valign': 'vcenter', 'align': 'left'})

            _meth_ws.set_column('A:A', 26)
            _meth_ws.set_column('B:B', 90)
            _meth_ws.set_column('C:F', 18)
            _meth_ws.hide_gridlines(2)
            _rc = [0]   # mutable counter (nonlocal workaround for non-function scope)

            def _write_section(title):
                _meth_ws.merge_range(_rc[0], 0, _rc[0], 5, title, _f_h1)
                _meth_ws.set_row(_rc[0], 24); _rc[0] += 1
            def _write_pair(label, content, height=None):
                _meth_ws.write(_rc[0], 0, label, _f_h2)
                _meth_ws.merge_range(_rc[0], 1, _rc[0], 5, content, _f_body)
                if height: _meth_ws.set_row(_rc[0], height)
                _rc[0] += 1
            def _write_formula(label, formula, height=28):
                _meth_ws.write(_rc[0], 0, label, _f_h2)
                _meth_ws.merge_range(_rc[0], 1, _rc[0], 5, formula, _f_form)
                _meth_ws.set_row(_rc[0], height); _rc[0] += 1

            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5, '📊 How the Client Management Hrs Calculation Works', _f_title)
            _meth_ws.set_row(_rc[0], 32); _rc[0] += 2
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'The Client Management Hrs model answers a single question for any person with assigned clients '
                '— Sr. Accountants, Principal Accountants, Accounting Managers, Sr. Accounting Managers, and '
                'General Accountants: "Is this person overloaded, balanced, or has free capacity this month?"', _f_body)
            _meth_ws.set_row(_rc[0], 45); _rc[0] += 2

            # ── Roles covered ──
            _write_section('Who is included — "with clients" filter')
            _write_pair('Roles',
                '• Sr. Accountants  (always included)\n'
                '• Principal Accountants, Accounting Managers, Sr. Accounting Managers  '
                '(only if they appear as processor/reviewer in the srs sheet)\n'
                '• General Accountants  (only if they appear as processor/reviewer in the srs sheet)', 60)
            _write_pair('Source of "with clients"',
                'The srs sheet inside the volume Excel file. Any email that appears there is treated as "with clients".', 28)
            _rc[0] += 1

            # ── Formula by role overview ──
            _write_section('Formula by Role — Quick Reference')
            _write_formula('Sr. Accountant & all supervisor tiers (Principal Accountant, Accounting Manager, Sr. Accounting Manager)',
                'Total Work Hours = 7.5 × workable_days\n'
                'Ops Rhythm       = (35 + 1.5 × Direct_Reports) × Day_Scale\n'
                'Productive Hours = Σ Capacity Processing/Reviewing Hours (weighted, where person = processor/reviewer)\n'
                'Remaining        = Total Work − Productive − Ops Rhythm\n'
                '(Same formula and thresholds for all supervisor tiers — none of them execute tasks, span of control only)', 80)
            _write_formula('General Accountant',
                'Total Work Hours = 7.5 × workable_days\n'
                'Ops Rhythm       = 0   (GAs have no management overhead)\n'
                'Productive Hours = Σ (Capacity Processing Hours where GA = processor)\n'
                '                 + Σ (Capacity Reviewing  Hours where GA = reviewer)\n'
                'Remaining        = Total Work − Productive', 75)
            _rc[0] += 1

            # ── Layer 1 ──
            _write_section('Layer 1 — How much can the Sr. work this month?')
            _write_formula('Formula', 'Total Work Hours = 7.5 hrs/day × workable_days_in_month')
            _write_pair('Constants', '• 7.5 hrs/day = 8-hour shift minus 30-min break\n'
                                     '• workable_days = Mon-Fri minus holidays', 45)
            _write_pair('Example', '22-day month → 7.5 × 22 = 165 hours total')
            _rc[0] += 1

            # ── Layer 2 ──
            _write_section('Layer 2 — How much time is "burned" on management overhead?')
            _write_pair('Why',
                'Sr. Accountants and every supervisor tier (Principal Accountant, Accounting Manager, Sr. Accounting '
                'Manager) don\'t spend 100% of their time on client work. '
                'They lose time to meetings, admin, 1:1s, coaching, and reviewing their direct reports\' work. '
                'General Accountants do NOT have this overhead — their Ops Rhythm = 0.', 75)
            _write_formula('Sr / Supervisor Formula',
                'Ops Rhythm Hours = (35 + 1.5 × Direct_Reports) × Day_Scale\n'
                'Day_Scale = workable_days / 20  (20 = reference month)', 42)
            _write_formula('GA Formula', 'Ops Rhythm Hours = 0', 24)
            _write_pair('Constants',
                '• 35 hrs/month fixed = baseline admin / standups / planning\n'
                '• 1.5 hrs/month per direct report = 1:1s, reviews, coaching\n'
                '• Day_Scale adjusts proportionally for shorter or longer months', 60)
            _write_pair('Example (Sr/AM)', 'Sr. with 8 direct reports in a 22-day month → '
                                   '(35 + 1.5×8) × (22/20) = 47 × 1.10 = 51.7 hrs Ops Rhythm', 30)
            _rc[0] += 1

            # ── Layer 3 ──
            _write_section('Layer 3 — What are they actually doing?')
            _write_pair('Source', 'The model looks at the volume file and sums:\n'
                                  '• Capacity Processing Hours where person = processor\n'
                                  '• Capacity Reviewing  Hours where person = reviewer', 60)
            _write_pair('Share weighting',
                'If a client is shared between multiple people, hours are weighted (1 / n_assignments) to avoid '
                'double-counting. Applied uniformly across Sr, AM, and GA.', 45)
            _write_pair('Note — GA mapping',
                'For GAs, "In Progress hours" maps to Capacity Processing Hours, and '
                '"In QA hours" maps to Capacity Reviewing Hours.', 35)
            _write_formula('Formula (all roles)',
                'Productive Hours = Σ (Hours where person = processor OR reviewer, weighted by sharing)', 28)
            _rc[0] += 1

            # ── Final calc & Status ──
            _write_section('Final Calculation & Status')
            _write_formula('Formula (Main)',
                'Remaining Hours = Total Work Hours − Productive Hours − Ops Rhythm\n'
                '% Remaining     = (Remaining / Total Work Hours) × 100', 42)
            _write_formula('Formula (MEC variant)',
                'Remaining Hrs (MEC) = Total Work Hours − MEC & Other Client Hrs − Ops Rhythm\n'
                '% Remaining (MEC)   = (Remaining (MEC) / Total Work Hours) × 100', 42)
            _write_pair('Note', 'A "Productive Capacity" column is shown too (Total Work − Ops Rhythm) as a reference '
                                'for the ceiling of client work after overhead, but it is NOT used in the Remaining '
                                'formula directly.', 45)
            _meth_ws.write(_rc[0], 0, 'Status thresholds', _f_h2); _rc[0] += 1
            _meth_ws.write(_rc[0], 1, '% Remaining', _f_tbl_h)
            _meth_ws.write(_rc[0], 2, 'Status', _f_tbl_h)
            _meth_ws.merge_range(_rc[0], 3, _rc[0], 5, 'Meaning', _f_tbl_h); _rc[0] += 1
            for vals in [('> +7%', '🟢 Available', 'Has free capacity, can take more'),
                         ('−7% to +7%', '✅ On Track', 'Well balanced'),
                         ('< −7%', '🔴 Potential Burnout', 'Overloaded, risk')]:
                _meth_ws.write(_rc[0], 1, vals[0], _f_tbl)
                _meth_ws.write(_rc[0], 2, vals[1], _f_tbl)
                _meth_ws.merge_range(_rc[0], 3, _rc[0], 5, vals[2], _f_tbl_l)
                _rc[0] += 1
            _rc[0] += 1

            # ── Direct Reports & Clients health checks ──
            _write_section('Bonus — Direct Reports & Clients Health Check')
            _meth_ws.write(_rc[0], 1, 'Range', _f_tbl_h)
            _meth_ws.write(_rc[0], 2, 'Direct Reports', _f_tbl_h)
            _meth_ws.merge_range(_rc[0], 3, _rc[0], 5, 'Clients Assigned', _f_tbl_h); _rc[0] += 1
            for vals in [('✅', '7–9', '3–5'),
                         ('⬇️', '< 7 (under-managed)', '< 3 (under-utilized)'),
                         ('⬆️', '> 9 (over-managed)', '> 5 (over-loaded)')]:
                _meth_ws.write(_rc[0], 1, vals[0], _f_tbl)
                _meth_ws.write(_rc[0], 2, vals[1], _f_tbl_l)
                _meth_ws.merge_range(_rc[0], 3, _rc[0], 5, vals[2], _f_tbl_l)
                _rc[0] += 1
            _rc[0] += 1

            # ── Examples ──
            _write_section('🎯 Five Examples — 22 working days month')

            # 1) María — Sr Burnout
            _meth_ws.write(_rc[0], 0, '🔴 María — Sr. Accountant — Overloaded, burnout risk', _f_red); _rc[0] += 1
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'Role = Sr. Accountant   ·   Direct Reports = 11   ·   Productive Hours = 145\n'
                'Total Work = 7.5 × 22 = 165 · Day Scale = 1.10 · Ops = (35 + 1.5×11) × 1.10 = 56.7\n'
                'Remaining = 165 − 145 − 56.7 = −36.7 · % = −36.7 / 165 = −22.2%\n'
                '→ Status: 🔴 Potential Burnout · DRs: ⬆️ (>9)', _f_form)
            _meth_ws.set_row(_rc[0], 75); _rc[0] += 2

            # 2) Juan — Sr On Track
            _meth_ws.write(_rc[0], 0, '✅ Juan — Sr. Accountant — Well balanced, on track', _f_blu); _rc[0] += 1
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'Role = Sr. Accountant   ·   Direct Reports = 8   ·   Productive Hours = 105\n'
                'Total Work = 7.5 × 22 = 165 · Day Scale = 1.10 · Ops = (35 + 1.5×8) × 1.10 = 51.7\n'
                'Remaining = 165 − 105 − 51.7 = 8.3 · % = 8.3 / 165 = +5.0%\n'
                '→ Status: ✅ On Track · DRs: ✅ (7–9)', _f_form)
            _meth_ws.set_row(_rc[0], 75); _rc[0] += 2

            # 3) Carla — Sr Available
            _meth_ws.write(_rc[0], 0, '🟢 Carla — Sr. Accountant — Available, room to grow', _f_grn); _rc[0] += 1
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'Role = Sr. Accountant   ·   Direct Reports = 6   ·   Productive Hours = 65\n'
                'Total Work = 7.5 × 22 = 165 · Day Scale = 1.10 · Ops = (35 + 1.5×6) × 1.10 = 48.4\n'
                'Remaining = 165 − 65 − 48.4 = 51.6 · % = 51.6 / 165 = +31.3%\n'
                '→ Status: 🟢 Available · DRs: ⬇️ (<7)', _f_form)
            _meth_ws.set_row(_rc[0], 75); _rc[0] += 2

            # 4) Patricia — Principal Accountant (same formula as Sr; pure supervisor, no tasks)
            _meth_ws.write(_rc[0], 0, '🟢 Patricia — Principal Accountant — Light load, mostly oversight', _f_grn); _rc[0] += 1
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'Role = Principal Accountant   ·   Direct Reports = 10   ·   Productive Hours = 40\n'
                'Total Work = 7.5 × 22 = 165 · Day Scale = 1.10 · Ops = (35 + 1.5×10) × 1.10 = 55.0\n'
                'Remaining = 165 − 40 − 55.0 = 70.0 · % = 70.0 / 165 = +42.4%\n'
                '→ Status: 🟢 Available · DRs: ⬆️ (>9)\n'
                'Interpretation: typical supervisor profile — high DRs (manages a large team) but takes only a few '
                'clients directly. Free capacity here is expected and healthy. Same formula applies to Accounting '
                'Manager and Sr. Accounting Manager — all 3 tiers are pure span-of-control, no execution tasks.', _f_form)
            _meth_ws.set_row(_rc[0], 110); _rc[0] += 2

            # 5) Diego — General Accountant (Ops = 0)
            _meth_ws.write(_rc[0], 0, '✅ Diego — General Accountant — Pure execution, no overhead', _f_blu); _rc[0] += 1
            _meth_ws.merge_range(_rc[0], 0, _rc[0], 5,
                'Role = General Accountant   ·   Direct Reports = 0 (n/a)   ·   Productive Hours = 158\n'
                'Total Work = 7.5 × 22 = 165 · Ops = 0 (GA has no management overhead)\n'
                'Remaining = 165 − 158 − 0 = 7.0 · % = 7.0 / 165 = +4.2%\n'
                '→ Status: ✅ On Track\n'
                'Interpretation: GAs spend nearly all hours on client execution; ±7% margin = perfectly utilized.', _f_form)
            _meth_ws.set_row(_rc[0], 95); _rc[0] += 2

            # ── Side-by-side ──
            _write_section('Side-by-Side Comparison — All 5 Examples')
            _meth_ws.write(_rc[0], 0, 'Metric', _f_tbl_h)
            _meth_ws.write(_rc[0], 1, '🔴 María (Sr)', _f_tbl_h)
            _meth_ws.write(_rc[0], 2, '✅ Juan (Sr)', _f_tbl_h)
            _meth_ws.write(_rc[0], 3, '🟢 Carla (Sr)', _f_tbl_h)
            _meth_ws.write(_rc[0], 4, '🟢 Patricia (AM)', _f_tbl_h)
            _meth_ws.write(_rc[0], 5, '✅ Diego (GA)', _f_tbl_h); _rc[0] += 1
            for vals in [('Role', 'Sr. Accountant', 'Sr. Accountant', 'Sr. Accountant', 'Assistant Mgr', 'General Acct'),
                         ('Direct Reports', '11 ⬆️', '8 ✅', '6 ⬇️', '10 ⬆️', '— (n/a)'),
                         ('Total Work Hours', '165.0', '165.0', '165.0', '165.0', '165.0'),
                         ('Ops Rhythm Hours', '56.7', '51.7', '48.4', '55.0', '0.0'),
                         ('Productive Hours', '145.0', '105.0', '65.0', '40.0', '158.0'),
                         ('Remaining (Total−Prod−Ops)', '−36.7', '+8.3', '+51.6', '+70.0', '+7.0'),
                         ('% Remaining (vs Total Work)', '−22.2%', '+5.0%', '+31.3%', '+42.4%', '+4.2%'),
                         ('Status', '🔴 Burnout', '✅ On Track', '🟢 Available', '🟢 Available', '✅ On Track')]:
                _meth_ws.write(_rc[0], 0, vals[0], _f_tbl_l)
                _meth_ws.write(_rc[0], 1, vals[1], _f_tbl)
                _meth_ws.write(_rc[0], 2, vals[2], _f_tbl)
                _meth_ws.write(_rc[0], 3, vals[3], _f_tbl)
                _meth_ws.write(_rc[0], 4, vals[4], _f_tbl)
                _meth_ws.write(_rc[0], 5, vals[5], _f_tbl)
                _rc[0] += 1
            _meth_ws.freeze_panes(2, 0)
            _meth_ws.set_tab_color('#FFC000')   # yellow (Sr. family)

            # WF_POD sheets — waterfall + HC + filtered sections per POD
            _wf_pods_exp = st.session_state.get('_wf_pod_all_export', {})
            # Defense in depth: Excel sheet names collide case-insensitively
            # ('WF_Pod 6' == 'WF_POD 6'). _canon_pod should already prevent two
            # different-cased keys for the same POD from ever coexisting, but
            # if anything upstream still produces one, merge them here instead
            # of letting xlsxwriter crash with DuplicateWorksheetName.
            if len({str(k).strip().lower() for k in _wf_pods_exp}) != len(_wf_pods_exp):
                _merged_wf_pods = {}
                for _k_wf, _v_wf in _wf_pods_exp.items():
                    _canon_k = _canon_pod(_k_wf)
                    if _canon_k in _merged_wf_pods:
                        _log_event('warn',
                            f"WF_POD export: merging duplicate-case POD keys "
                            f"{_k_wf!r} -> {_canon_k!r} (would have crashed the export)")
                    _merged_wf_pods[_canon_k] = _v_wf
                _wf_pods_exp = _merged_wf_pods
            _hc_pod_role_df = _hc_xp.get('by_pod_role', pd.DataFrame()) if _hc_xp else pd.DataFrame()
            _hc_detail_df   = _hc_xp.get('detail',      pd.DataFrame()) if _hc_xp else pd.DataFrame()
            _emp_level_df   = st.session_state.get('_s3_emp_level_df', pd.DataFrame())
            _pod_sections = [
                ('HC Summary',           _hc_pod_role_df),
                ('HC Detail',            _hc_detail_df),
                ('Employee Level',       _emp_level_df),
                ('Summary by POD',       _pod_summary_df),
                ('Client Management Hrs', _sr_df_x),
                ('POD x Sr. Accountant', _cli_pod_sr),
                ('Client Role Detail',   _cli_detail_rid_exp),
                ('Client FTEs by Month', _cli_fte_df),
                ('Client MRR',           _cmrr_exp),
            ]
            _link_fmt = writer.book.add_format({
                'font_color': '#0563C1', 'bold': True, 'underline': 1,
                'font_size': 11, 'bg_color': '#FFF2CC', 'align': 'left',
                'valign': 'vcenter', 'border': 1, 'border_color': '#BFBFBF',
            })
            for _pn_exp, _df_pw_exp in sorted(_wf_pods_exp.items()):
                if _df_pw_exp.empty:
                    continue
                _sn_exp = _xl_sheet(_pn_exp, 'WF_')
                _df_pw_exp.to_excel(writer, sheet_name=_sn_exp, startrow=2)
                _ws_exp = writer.sheets[_sn_exp]
                # Methodology link at the top of every WF_POD
                _ws_exp.merge_range(0, 0, 0, max(1, _df_pw_exp.shape[1]),
                    "📖 How Client Management Hrs are calculated — click here to read methodology",
                    _link_fmt)
                _ws_exp.write_url(0, 0, "internal:'Client_Mgmt_Methodology'!A1",
                    string="📖 How Client Management Hrs are calculated — click here to read methodology",
                    cell_format=_link_fmt)
                _ws_exp.set_row(0, 26)
                _row_exp = len(_df_pw_exp) + 5  # link row + blank + header + data + 1 blank
                for _sec_title, _sec_df in _pod_sections:
                    if _sec_df is None or (hasattr(_sec_df, 'empty') and _sec_df.empty):
                        continue
                    if 'POD' not in _sec_df.columns:
                        continue
                    _filt_exp = _sec_df[_sec_df['POD'].astype(str).str.strip().str.upper() == str(_pn_exp).strip().upper()]
                    if _filt_exp.empty:
                        continue
                    _ws_exp.write(_row_exp, 0, f'=== {_sec_title} ===')
                    _row_exp += 1
                    _filt_exp.to_excel(writer, sheet_name=_sn_exp, startrow=_row_exp, index=False)
                    _row_exp += len(_filt_exp) + 3  # header + data rows + 1 blank

        _n_pod_sheets = len(st.session_state.get('_wf_pod_all_export', {}))
        _n_srs_exp = len(
            st.session_state.final_dashboards.get('cliente', pd.DataFrame())
            ['Sr. Accountant'].dropna().astype(str).replace('', pd.NA).dropna().unique()
        ) if 'cliente' in st.session_state.get('final_dashboards', {}) else 0
        _log_event('end',
            f"Export builder — Excel buffer ready ({output.getbuffer().nbytes / 1024:.0f} KB)",
            duration_ms=(_time_exp.time() - _t_exp) * 1000)
        # ── Apply professional formatting (post-process) ──────────────────────────
        try:
            with st.spinner("🎨 Applying professional formatting…"):
                with _LogTimer("Pro formatting pass"):
                    _formatted_bytes = _apply_pro_formatting(output.getvalue())
        except Exception as _e_fmt:
            st.warning(f"⚠️ Format pass failed — using unformatted buffer ({_e_fmt})")
            _log_event('warn', f"Format pass failed: {_e_fmt}")
            _formatted_bytes = output.getvalue()
        # ── Cache the export buffer keyed by role mode ───────────────────────────
        _mode_tag_exp   = st.session_state.get('_cascade_role_mode', 'ideal')
        _other_tag_exp  = 'real' if _mode_tag_exp == 'ideal' else 'ideal'
        st.session_state[f'_cascade_export_buf_{_mode_tag_exp}'] = _formatted_bytes
        # ── Client_Mapping diagnostic ────────────────────────────────────────────
        _cm_diag_msg = st.session_state.get('_cm_diag', '')
        if _cm_diag_msg:
            st.info(f"🗺️ {_cm_diag_msg}")
        _cmh_diag_msg = st.session_state.get('_cmh_diag', '')
        if _cmh_diag_msg:
            st.info(f"📊 {_cmh_diag_msg}")

        # ── Mode-mismatch warning ─────────────────────────────────────────────────
        # Check if the user has changed the radio since the last cascade run
        _cur_radio_real = st.session_state.get('s3_role_mode_radio', '').startswith("👥")
        _cur_radio_tag  = 'real' if _cur_radio_real else 'ideal'
        _mode_lbl_map   = {'ideal': '🎯 Ideal Pairs', 'real': '👥 Real Roles'}
        if _cur_radio_tag != _mode_tag_exp:
            st.warning(
                f"⚠️ **Mode mismatch** — the last cascade ran in **{_mode_lbl_map[_mode_tag_exp]}** mode, "
                f"but Step 3 is now set to **{_mode_lbl_map[_cur_radio_tag]}**. "
                f"Expand **Step 3 → Apply Cascade** to regenerate results in {_mode_lbl_map[_cur_radio_tag]} mode."
            )
        else:
            st.caption(
                f"Last cascade: **{_mode_lbl_map[_mode_tag_exp]}** mode · "
                f"Includes: Overall waterfall · {_n_pod_sheets} POD waterfall sheet(s) · "
                f"1 Sr. Accountant sheet ({_n_srs_exp} Srs. stacked) · "
                f"General Summary · POD×Sr. Summary · Client Detail · Client MRR · Baseline Audit · Employee Level."
            )
        # ── Two download buttons: current mode + cached other mode ────────────────
        _this_lbl  = _mode_lbl_map[_mode_tag_exp]
        _other_lbl = _mode_lbl_map[_other_tag_exp]
        _exp_c1, _exp_c2 = st.columns(2)
        with _exp_c1:
            # Stable key — does NOT change between ideal/real so Streamlit never
            # destroys/recreates the widget; the label and file name carry mode info.
            st.download_button(
                label=f"📥 Download — {_this_lbl}",
                data=_formatted_bytes,
                file_name=f"Capacity_Projection_Cascade_ROI_{datetime.now().strftime('%Y%m%d')}_{_mode_tag_exp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                key="_dl_btn_primary",
            )
        with _exp_c2:
            _other_buf = st.session_state.get(f'_cascade_export_buf_{_other_tag_exp}')
            if _other_buf:
                st.download_button(
                    label=f"📥 Download — {_other_lbl}",
                    data=_other_buf,
                    file_name=f"Capacity_Projection_Cascade_ROI_{datetime.now().strftime('%Y%m%d')}_{_other_tag_exp}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="_dl_btn_secondary",
                )
            else:
                _other_mode_label = _mode_lbl_map[_other_tag_exp]
                st.info(f"Run cascade in **{_other_mode_label}** mode to enable this download.")

        # ── Volume Input Export ────────────────────────────────────────────────
        # Exports the fully-updated volume input (Master DB + AI clients, with
        # all HubSpot / reconciliation overrides applied) so the same run can be
        # re-loaded without repeating the HubSpot sync and reconciliation steps.
        _df_vol_exp = st.session_state.get('df_vol_export', pd.DataFrame())
        if not _df_vol_exp.empty:
            _vol_export_cols = [
                'client_name', 'type', 'subtype',
                'processor', 'Proc Role', 'reviewer', 'Rev Role',
                'Closed tickets with Proc time', 'Closed tickets with rev time',
                '>>> FINAL Capacity Proc AHT', '>>> FINAL Capacity Rev AHT',
                'Capacity Processing Hours', 'Capacity reviewing hours', 'Capacity Hours spent',
                'Ideal Proc', 'Ideal Rev', 'Volume Variation %',
                'Res doors', 'Res Prop', 'Commercial Properties', 'Commercial Doors',
                'SQFT Commercial', 'Corp Books', 'PMS',
                'MRR', 'Status', 'Go Live', 'Final Service Date',
                'POD', 'Sr. Accountant',
            ]
            # Keep only columns that actually exist in the exported df
            _vol_cols_present = [c for c in _vol_export_cols if c in _df_vol_exp.columns]
            _df_vol_out = _df_vol_exp[_vol_cols_present].copy()
            # Sort for readability: POD → Sr. → client → process
            _vol_sort = [c for c in ['POD', 'Sr. Accountant', 'client_name', 'type', 'subtype'] if c in _df_vol_out.columns]
            if _vol_sort:
                _df_vol_out = _df_vol_out.sort_values(_vol_sort).reset_index(drop=True)
            # Format date columns as YYYY-MM-DD strings for clean Excel output
            for _dc in ['Go Live', 'Final Service Date']:
                if _dc in _df_vol_out.columns:
                    _df_vol_out[_dc] = pd.to_datetime(_df_vol_out[_dc], errors='coerce').dt.strftime('%Y-%m-%d')

            _vol_buf = BytesIO()
            with pd.ExcelWriter(_vol_buf, engine='xlsxwriter') as _vol_xw:
                _df_vol_out.to_excel(_vol_xw, sheet_name='Volume_Input', index=False)
            st.download_button(
                label="📤 Export Volume Input (with all updates)",
                data=_vol_buf.getvalue(),
                file_name=f"Volume_Input_Updated_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                help="Re-loadable volume file with all HubSpot, reconciliation, and AI-client updates baked in. "
                     "Upload this as the Master DB next time to skip the sync steps.",
            )

        # ── CLIENT MANAGEMENT HRS ───────────────────────────────────────────────
        with t_sr_ratios:
            st.markdown("### 📊 Client Management Hrs — Sr. Accountants · Principal Accountants · Accounting Managers · Sr. Accounting Managers · General Accountants")

            # ── Ops Rhythm constants (from Srs Ops Rhythm.xlsx) ────────────────
            # Fixed activities total: Daily AM + Daily PM + Weekly early/later +
            # Bi-weekly team review + Quarterly QBR = 35.0 hrs/month (20-day base)
            _SR_OPS_FIXED_MONTHLY = 35.0   # hrs/month at 20-day reference period
            # Variable: 1:1 with each DR (0.5 hr/DR) + SOP review (1.0 hr/DR) = 1.5 hr/DR/month
            _SR_OPS_VAR_PER_DR    = 1.5
            _SR_HRS_PER_DAY       = 7.5
            _SR_OPS_BASE_DAYS     = 20.0   # reference period for ops rhythm constants

            # Ideal ratio thresholds
            _DR_MIN, _DR_MAX   = 7, 9
            _CLI_MIN, _CLI_MAX = 3, 5
            _THRESHOLD_PCT     = 7.0       # ±7% boundary

            _hc_sr    = _ensure_am_ga_maps(st.session_state.get('hc_data'))
            _cd_sr    = st.session_state.get('calc_data', {})
            _wdays_sr = _cd_sr.get('dict_workable_days', {})
            _meses_sr = meses_proyeccion   # global — always defined
            _fd_sr    = st.session_state.get('final_dashboards')

            if _hc_sr is None:
                st.info("ℹ️ Upload the **HC Weekly Report** in Step 0 to enable Sr. Ratios.")
            elif not _wdays_sr or _fd_sr is None:
                st.info("ℹ️ Run **Step 1** and generate reports first.")
            else:
                # Month selector
                _sr_month_opts = [f"M{i+1} — {m}" for i, m in enumerate(_meses_sr)]
                _sr_sel_label  = st.selectbox("Period", _sr_month_opts, key="_sr_ratios_month")
                _sr_mi         = _sr_month_opts.index(_sr_sel_label)
                _sr_mes_str    = _meses_sr[_sr_mi]
                _sr_net_days   = _wdays_sr.get(_sr_mi, 20)
                _sr_prod_col   = f"M{_sr_mi+1} ({_sr_mes_str}) - Productive Hours"

                # Tenure formatter
                def _sr_tenure(start_dt):
                    if pd.isna(start_dt):
                        return '—'
                    try:
                        _d = relativedelta(pd.Timestamp.today().normalize(),
                                           pd.Timestamp(start_dt).normalize())
                        _parts = []
                        if _d.years:  _parts.append(f"{_d.years} Yr{'s' if _d.years != 1 else ''}")
                        if _d.months: _parts.append(f"{_d.months} Mo")
                        if _d.days:   _parts.append(f"{_d.days} Day{'s' if _d.days != 1 else ''}")
                        return ', '.join(_parts) if _parts else '< 1 Day'
                    except Exception:
                        return '—'

                # ── Read directly from df_clean — the source of truth ────────
                # processor (col D) = processing email
                # reviewer  (col F) = reviewing email
                # Sr. Accountant (col AD) = Sr. email → unique client count
                _df_c = st.session_state.get('df_clean', pd.DataFrame())

                # ── Client count: srs sheet (authoritative) or df_clean FSD fallback ──
                _srs_rd_c = st.session_state.get('_srs_ratios_data', {})
                if _srs_rd_c.get('cli_cnt_by_email'):
                    _sr_cli_count_by_email = dict(_srs_rd_c['cli_cnt_by_email'])
                else:
                    _sr_cli_count_by_email = {}
                    if not _df_c.empty and 'Sr. Accountant' in _df_c.columns and 'client_name' in _df_c.columns:
                        _n2e_c    = {str(_n).lower().strip(): str(_d.get('email', '')).lower().strip()
                                     for _n, _d in (_hc_sr.get('by_sr', {}) or {}).items()
                                     if str(_d.get('email', '')).strip()}
                        _fsd_ct    = pd.to_datetime(_df_c.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
                        _today_ct  = pd.Timestamp.today().normalize()
                        _active_ct = _df_c[_fsd_ct.isna() | (_fsd_ct >= _today_ct)]
                        _active_ct = _active_ct[_active_ct['Sr. Accountant'].astype(str).str.strip().ne('')]
                        _sr_col_c  = _active_ct['Sr. Accountant'].astype(str).str.lower().str.strip()
                        _norm_c    = _sr_col_c.apply(lambda v: _n2e_c.get(v, v) if '@' not in v else v)
                        _sr_cli_count_by_email = _active_ct.groupby(_norm_c)['client_name'].nunique().to_dict()

                # ── Apply share weights to hours (shared-client math, zero-div safe) ──
                _sw_rid_c  = _srs_rd_c.get('share_weight_rid',  {})
                _sw_name_c = _srs_rd_c.get('share_weight_name', {})
                _df_cw = _df_c.copy()
                if (_sw_rid_c or _sw_name_c) and not _df_cw.empty:
                    _rid_s_c  = (_df_cw['record_id'].astype(str).str.strip()
                                 if 'record_id' in _df_cw.columns
                                 else pd.Series('', index=_df_cw.index))
                    _name_s_c = (_df_cw['client_name'].astype(str).str.lower().str.strip()
                                 if 'client_name' in _df_cw.columns
                                 else pd.Series('', index=_df_cw.index))
                    _w_vals_c = [_sw_rid_c.get(r) or _sw_name_c.get(n) or 1.0
                                 for r, n in zip(_rid_s_c, _name_s_c)]
                    _df_cw['_w'] = _w_vals_c
                    for _hcol_c in ['Capacity Processing Hours', 'Capacity reviewing hours']:
                        if _hcol_c in _df_cw.columns:
                            _df_cw[_hcol_c] = (
                                pd.to_numeric(_df_cw[_hcol_c], errors='coerce').fillna(0.0)
                                * _df_cw['_w']
                            )

                # Productive hours per Sr. (weighted)
                _sr_prod_hrs_by_email = {}
                _proc_h = 'Capacity Processing Hours'
                _rev_h  = 'Capacity reviewing hours'
                if ('processor' in _df_cw.columns and _proc_h in _df_cw.columns
                        and 'reviewer' in _df_cw.columns and _rev_h in _df_cw.columns):
                    _proc_map = (
                        _df_cw.groupby(_df_cw['processor'].astype(str).str.lower().str.strip())[_proc_h]
                        .sum().to_dict()
                    )
                    _rev_map = (
                        _df_cw.groupby(_df_cw['reviewer'].astype(str).str.lower().str.strip())[_rev_h]
                        .sum().to_dict()
                    )
                    for _em in set(_proc_map) | set(_rev_map):
                        _sr_prod_hrs_by_email[_em] = (
                            float(_proc_map.get(_em, 0.0)) + float(_rev_map.get(_em, 0.0))
                        )

                # Role mode (follows Step 3 selection)
                _s3_real = st.session_state.get('s3_role_mode_radio', '').startswith("👥")

                # ── MEC & Other hrs from df_clean (weighted) ────────────────────────
                _mec_rev_by_email   = {}
                _other_rev_by_email = {}
                _need_cols = ['Ideal Proc', 'Ideal Rev',
                              'Capacity Processing Hours', 'Capacity reviewing hours',
                              'type', 'Sr. Accountant']
                if not _df_cw.empty and all(c in _df_cw.columns for c in _need_cols):
                    _sr_key  = _df_cw['Sr. Accountant'].astype(str).str.lower().str.strip()
                    _ip      = _df_cw['Ideal Proc'].astype(str).str.strip()
                    _ir      = _df_cw['Ideal Rev'].astype(str).str.strip()
                    _typ     = _df_cw['type'].astype(str).str.strip().str.upper()
                    _proc_h  = pd.to_numeric(_df_cw['Capacity Processing Hours'], errors='coerce').fillna(0.0)
                    _rev_h   = pd.to_numeric(_df_cw['Capacity reviewing hours'],  errors='coerce').fillna(0.0)

                    _p_mask = _ip == 'Sr. Accountant'
                    _proc_contrib = pd.DataFrame({
                        '_sr': _sr_key[_p_mask],
                        '_ty': _typ[_p_mask],
                        '_h':  _proc_h[_p_mask],
                    })
                    _r_mask = _ir == 'Sr. Accountant'
                    _rev_contrib = pd.DataFrame({
                        '_sr': _sr_key[_r_mask],
                        '_ty': _typ[_r_mask],
                        '_h':  _rev_h[_r_mask],
                    })
                    _combined = pd.concat([_proc_contrib, _rev_contrib], ignore_index=True)
                    if not _combined.empty:
                        _pivoted = (
                            _combined.groupby(['_sr', '_ty'])['_h'].sum()
                            .unstack(fill_value=0.0)
                        )
                        _mec_rev_by_email   = _pivoted.get('MEC',   pd.Series(dtype=float)).to_dict()
                        _other_rev_by_email = _pivoted.get('OTHER',  pd.Series(dtype=float)).to_dict()

                # ── Status helper (defined once, used for both status columns) ──
                def _sr_status(pct):
                    if pct > _THRESHOLD_PCT:   return '🟢 Available'
                    if pct >= -_THRESHOLD_PCT: return '✅ On Track'
                    return '🔴 Potential Burnout'

                # "With clients" filter for AM/GA: must appear in srs sheet
                _srs_rid_map_c = st.session_state.get('_srs_rid_email_map', {}) or {}
                _with_clients_emails_c = _get_srs_emails_with_clients()
                _person_extras_c = _build_person_client_extras(_srs_rid_map_c)
                # Client count fallback for AM/GA emails
                _all_role_cli_c = dict(_sr_cli_count_by_email)
                for _hid, _em in _srs_rid_map_c.items():
                    _ek = str(_em).strip().lower()
                    if _ek and '@' in _ek and _ek not in _all_role_cli_c:
                        _all_role_cli_c[_ek] = sum(
                            1 for _h2, _e2 in _srs_rid_map_c.items()
                            if str(_e2).strip().lower() == _ek
                        )
                # Iterate over 3 roles: Sr, AM, GA (GA has Ops Rhythm = 0)
                _role_sources_c = [
                    ('Sr. Accountant',         _hc_sr.get('by_sr_email', {}) or {}, True),
                    ('Principal Accountant',   _hc_sr.get('by_principal_acct_email', {}) or {}, True),
                    ('Accounting Manager',     _hc_sr.get('by_acctmgr_email', {}) or {}, True),
                    ('Sr. Accounting Manager', _hc_sr.get('by_sracctmgr_email', {}) or {}, True),
                    ('General Accountant',     _hc_sr.get('by_ga_email', {}) or {}, False),
                ]
                _sr_table_rows = []
                for _role_lbl_c, _src_map_c, _apply_ops_c in _role_sources_c:
                    for _sr_em, _sr_inf in _src_map_c.items():
                        _eml_n = str(_sr_em).strip().lower()
                        if _role_lbl_c != 'Sr. Accountant' and _eml_n not in _with_clients_emails_c:
                            continue
                        _dr_cnt   = int(_sr_inf.get('dr_total', 0))
                        _pod_v    = str(_sr_inf.get('pod', ''))
                        _start_dt = _sr_inf.get('start_date', pd.NaT)
                        _cli_cnt  = int(_all_role_cli_c.get(_eml_n, 0))
                        _prod_hrs = float(_sr_prod_hrs_by_email.get(_eml_n, 0.0))

                        # Capacity math (GA: Ops = 0)
                        _scale    = _sr_net_days / _SR_OPS_BASE_DAYS
                        _ops_hrs  = ((_SR_OPS_FIXED_MONTHLY + _SR_OPS_VAR_PER_DR * _dr_cnt) * _scale) if _apply_ops_c else 0.0
                        _tot_hrs  = _SR_HRS_PER_DAY * _sr_net_days
                        _cap_hrs  = max(_tot_hrs - _ops_hrs, 0.0)
                        _rem_hrs  = _tot_hrs - _prod_hrs - _ops_hrs
                        _pct_rem  = (_rem_hrs / _tot_hrs * 100) if _tot_hrs > 0 else 0.0

                        _cli_hrs  = (float(_mec_rev_by_email.get(_eml_n, 0.0))
                                     + float(_other_rev_by_email.get(_eml_n, 0.0)))
                        _rem_mec  = _tot_hrs - _cli_hrs - _ops_hrs
                        _pct_mec  = (_rem_mec / _tot_hrs * 100) if _tot_hrs > 0 else 0.0

                        _dr_flag  = '✅' if _DR_MIN  <= _dr_cnt  <= _DR_MAX  else ('⬇️' if _dr_cnt  < _DR_MIN  else '⬆️')
                        _cli_flag = '✅' if _CLI_MIN <= _cli_cnt <= _CLI_MAX else ('⬇️' if _cli_cnt < _CLI_MIN else '⬆️')
                        _dr_display_c = '—' if not _apply_ops_c else f"{_dr_cnt} {_dr_flag}"
                        _extras_c = _person_extras_c.get(_eml_n, {})

                        _sr_table_rows.append({
                            'POD':                               _pod_v,
                            'Role':                              _role_lbl_c,
                            'Email':                             _eml_n,
                            'Hire Date':                         pd.Timestamp(_start_dt).strftime('%Y-%m-%d') if pd.notna(_start_dt) else '—',
                            'Tenure':                            _sr_tenure(_start_dt),
                            'Direct Reports':                    _dr_display_c,
                            'Clients Assigned':                  f"{_cli_cnt} {_cli_flag}",
                            'MRR ($)':                            round(_extras_c.get('mrr', 0.0), 2),
                            'Client Status':                      _extras_c.get('status', '—'),
                            'Client Names':                       _extras_c.get('client_names', ''),
                            'Record IDs':                         _extras_c.get('record_ids', ''),
                            'Productive Hrs':                    round(_prod_hrs, 1),
                            'Total Work Hours':                  round(_tot_hrs, 1),
                            'Ops Rhythm Hrs':                    round(_ops_hrs, 1),
                            'Productive Capacity (After Ops R)': round(_cap_hrs, 1),
                            'Remaining Hrs':                     round(_rem_hrs, 1),
                            '% Remaining':                       round(_pct_rem, 1),
                            'Status':                            _sr_status(_pct_rem),
                            'MEC & Other Client Hrs':            round(_cli_hrs, 1),
                            'Remaining Hrs (MEC)':               round(_rem_mec, 1),
                            '% Remaining (MEC)':                 round(_pct_mec, 1),
                            'Status (MEC)':                      _sr_status(_pct_mec),
                        })

                if _sr_table_rows:
                    _sr_df = (
                        pd.DataFrame(_sr_table_rows)
                        .sort_values(['POD', 'Role', 'Email'])
                        .reset_index(drop=True)
                    )
                    # Persist so download buttons can include it
                    st.session_state['_s3_sr_ratios_df'] = _sr_df.copy()
                    _mode_lbl = "Real Roles" if _s3_real else "Ideal Pairs"
                    st.caption(f"Role mode: **{_mode_lbl}** (follows Step 3 selection)")
                    st.dataframe(
                        _sr_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            'Productive Hrs':                    st.column_config.NumberColumn('Productive Hrs',                    format='%.1f'),
                            'Total Work Hours':                  st.column_config.NumberColumn('Total Work Hours',                  format='%.1f'),
                            'Ops Rhythm Hrs':                    st.column_config.NumberColumn('Ops Rhythm Hrs',                    format='%.1f'),
                            'Productive Capacity (After Ops R)': st.column_config.NumberColumn('Productive Capacity (After Ops R)', format='%.1f'),
                            'Remaining Hrs':                     st.column_config.NumberColumn('Remaining Hrs',                     format='%.1f'),
                            '% Remaining':                       st.column_config.NumberColumn('% Remaining',                      format='%.1f%%'),
                            'MEC & Other Client Hrs':            st.column_config.NumberColumn('MEC & Other Client Hrs', format='%.1f'),
                            'Remaining Hrs (MEC)':               st.column_config.NumberColumn('Remaining Hrs (MEC)',    format='%.1f'),
                            '% Remaining (MEC)':                 st.column_config.NumberColumn('% Remaining (MEC)',   format='%.1f%%'),
                        }
                    )
                    st.caption(
                        f"**Period:** {_sr_mes_str} · {_sr_net_days} network days · {_SR_HRS_PER_DAY} hrs/day  \n"
                        f"**Ops Rhythm:** {_SR_OPS_FIXED_MONTHLY} hrs/mo fixed + {_SR_OPS_VAR_PER_DR} hrs × DR (scaled to period)  \n"
                        f"**Ratios:** Direct Reports ideal 7–9 · Clients ideal 3–5  \n"
                        f"**Status:** 🟢 Available (>+7%) · ✅ On Track (±7%) · 🔴 Potential Burnout (<−7%)  \n"
                        f"**MEC / Other hrs:** Capacity reviewing hours (col M) where Ideal Proc or Ideal Rev = Sr. Accountant, grouped by type (col B)"
                    )
                else:
                    st.warning("No Sr. Accountant data found in the HC report.")

        # (View-change feedback handled by JS thin progress bar — no blocking overlay)


# ==========================================
# STEP 4: CAPACITY SCENARIO PLANNER
# ==========================================
if (
    "final_dashboards" in st.session_state
    and "calc_data" in st.session_state
    and st.session_state.get("view_mode_radio") == "🎮 Complete + Playground"
):
    st.divider()
    st.subheader("📈 Step 4: Capacity Scenario Planner")
    st.markdown(
        "Select **Overall** or a specific **POD**, then adjust Actual HC by role (Ramp Up / Down) "
        "and MRR (New / Churn) to explore how the metrics change. "
        "All adjustments **forward-fill** to upcoming months."
    )

    # Init scenario params from current globals (runs after Global Parameters tab sets the values)
    if "s4v2_params_df" not in st.session_state:
        st.session_state.s4v2_params_df = pd.DataFrame([
            {"Role": "Accountant I",       "Utilization (%)": round(util_acc1 * 100, 1), "Cost / Month ($)": cost_acc1},
            {"Role": "Accountant II",      "Utilization (%)": round(util_acc1 * 100, 1), "Cost / Month ($)": cost_acc2},
            {"Role": "General Accountant", "Utilization (%)": round(util_gen  * 100, 1), "Cost / Month ($)": cost_gen},
            {"Role": "Sr. Accountant",     "Utilization (%)": round(util_sr   * 100, 1), "Cost / Month ($)": cost_sr},
        ])

    @st.fragment
    def _s4v2_fragment():
        # ── Scope selector ──────────────────────────────────────────────────
        # Build Sr. Accountant list from final_dashboards['cliente']
        _fd_cli = st.session_state.final_dashboards.get('cliente', pd.DataFrame())
        _lista_srs_s4 = []
        if not _fd_cli.empty and 'Sr. Accountant' in _fd_cli.columns:
            _lista_srs_s4 = sorted(
                _fd_cli['Sr. Accountant'].dropna().astype(str)
                .replace('', pd.NA).dropna().unique().tolist()
            )
        with st.expander("📍 Scope & Parameters", expanded=True):
            # Always derive available PODs from the cascade result so the selector
            # only shows PODs that were actually computed — respects the POD filter
            # selected at Step 0.  Fall back to the full list only if no cascade data.
            _fd_pod_tmp = st.session_state.get('final_dashboards', {}).get('pod', pd.DataFrame())
            if not _fd_pod_tmp.empty and 'POD' in _fd_pod_tmp.columns:
                _s4_lista_pods = sorted(
                    _fd_pod_tmp['POD'].fillna('').astype(str).str.strip()
                    .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}))
                    .dropna().unique().tolist()
                )
            else:
                # Fallback: full pod list (no cascade data yet)
                _s4_lista_pods = lista_pods or st.session_state.get('_lista_pods', [])

            # ── Respect sidebar POD / Sr. filters ───────────────────────────
            # When a POD or Sr. filter is active from Data Load & Filters,
            # "Overall" is not meaningful — only show the matching scope(s).
            _s4_filt_pods = st.session_state.get('_filt_pods', [])
            _s4_filt_srs  = st.session_state.get('_filt_srs',  [])
            if _s4_filt_pods:
                _s4_scope_opts = [p for p in _s4_lista_pods if p in _s4_filt_pods] or _s4_lista_pods
                _s4_scope_hint = "Filtered to selected POD(s) from sidebar"
            elif _s4_filt_srs:
                _s4_scope_opts = [s for s in _lista_srs_s4 if s in _s4_filt_srs] or _lista_srs_s4
                _s4_scope_hint = "Filtered to selected Sr. Accountant(s) from sidebar"
            else:
                _s4_scope_opts = ["Overall"] + _s4_lista_pods + (_lista_srs_s4 if _lista_srs_s4 else [])
                _s4_scope_hint = "Select Overall, a specific POD, or a Sr. Accountant to scope the scenario"

            # If the previously stored scope is no longer valid (e.g. filter changed), reset it
            _s4_cur_scope = st.session_state.get('s4v2_scope', _s4_scope_opts[0])
            if _s4_cur_scope not in _s4_scope_opts:
                st.session_state['s4v2_scope'] = _s4_scope_opts[0]

            _scope = st.selectbox(
                "📊 Scope",
                _s4_scope_opts,
                key="s4v2_scope",
                help=_s4_scope_hint,
            )
            # Determine scope type
            _scope_is_pod = _scope in _s4_lista_pods
            _scope_is_sr  = _scope in _lista_srs_s4 and not _scope_is_pod

            # ── Scenario Parameters editor ───────────────────────────────────────
            st.markdown("#### ⚙️ Scenario Parameters — Utilization & Cost per Role")
            st.caption(
                "Initialized from Global Parameters. Edit freely for this scenario — "
                "changes here only affect Step 4 calculations, not the main cascade."
            )
            _prst_col, _ = st.columns([1, 4])
            if _prst_col.button("↩ Reset to Global Parameters", key="s4v2_reset_params", use_container_width=True):
                st.session_state.s4v2_params_df = pd.DataFrame([
                    {"Role": "Accountant I",       "Utilization (%)": round(util_acc1 * 100, 1), "Cost / Month ($)": cost_acc1},
                    {"Role": "Accountant II",      "Utilization (%)": round(util_acc1 * 100, 1), "Cost / Month ($)": cost_acc2},
                    {"Role": "General Accountant", "Utilization (%)": round(util_gen  * 100, 1), "Cost / Month ($)": cost_gen},
                    {"Role": "Sr. Accountant",     "Utilization (%)": round(util_sr   * 100, 1), "Cost / Month ($)": cost_sr},
                ])
                st.rerun(scope="fragment")
            st.session_state.s4v2_params_df = st.data_editor(
                st.session_state.s4v2_params_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="s4v2_params_ed",
                column_config={
                    "Role":             st.column_config.TextColumn("Role", disabled=True, width="medium"),
                    "Utilization (%)":  st.column_config.NumberColumn("Utilization (%)",  min_value=0.1, max_value=100.0, format="%.1f"),
                    "Cost / Month ($)": st.column_config.NumberColumn("Cost / Month ($)", min_value=0.0, format="$%.0f"),
                }
            )
            # Extract scenario-specific util & cost helpers
            _s4p = st.session_state.s4v2_params_df.set_index("Role")
            def _s4_util(role):
                return float(_s4p.loc[role, "Utilization (%)"] / 100.0) if role in _s4p.index else 0.85
            def _s4_cost_val(role):
                return float(_s4p.loc[role, "Cost / Month ($)"]) if role in _s4p.index else 1140.0


        # ── Base data references ─────────────────────────────────────────────
        _fd     = st.session_state.final_dashboards
        _exec   = _fd.get('general', pd.DataFrame())
        _pod_df = _fd.get('pod', pd.DataFrame())
        _cli_df = _fd.get('cliente', pd.DataFrame())
        _hc     = st.session_state.get('hc_data', None)
        _df_raw = st.session_state.get('df_clean', pd.DataFrame())
        _duc    = st.session_state.get('df_clients_unique', pd.DataFrame())
        _wdays_d     = st.session_state.get('calc_data', {}).get('dict_workable_days', {})
        _dict_hrs_fte = st.session_state.get('calc_data', {}).get('dict_hrs_per_fte', {})

        # ── Ensure session state adj dfs have correct structure ──────────────
        _expected_roles = set(roles_permitidos)
        if "s4v2_hc_adj_df" not in st.session_state or \
                set(st.session_state.s4v2_hc_adj_df.get("Role", pd.Series()).unique()) != _expected_roles:
            _hc_init = []
            for _rl in roles_permitidos:
                _hc_init.append({"Confirmed": False, "Direction": "↑ Ramp Up",   "Role": _rl, **{c: 0.0 for c in _s4v2_mc}})
                _hc_init.append({"Confirmed": False, "Direction": "↓ Ramp Down", "Role": _rl, **{c: 0.0 for c in _s4v2_mc}})
            st.session_state.s4v2_hc_adj_df = pd.DataFrame(_hc_init)
        elif "Confirmed" not in st.session_state.s4v2_hc_adj_df.columns:
            st.session_state.s4v2_hc_adj_df.insert(0, "Confirmed", False)
        if "s4v2_mrr_adj_df" not in st.session_state or \
                set(st.session_state.s4v2_mrr_adj_df.get("Adjustment", pd.Series()).unique()) != {"⊕ New MRR", "⊖ Churn MRR"}:
            st.session_state.s4v2_mrr_adj_df = pd.DataFrame([
                {"Confirmed": False, "Adjustment": "⊕ New MRR",   **{c: 0.0 for c in _s4v2_mc}},
                {"Confirmed": False, "Adjustment": "⊖ Churn MRR", **{c: 0.0 for c in _s4v2_mc}},
            ])
        elif "Confirmed" not in st.session_state.s4v2_mrr_adj_df.columns:
            st.session_state.s4v2_mrr_adj_df.insert(0, "Confirmed", False)

        # ── Base HC snapshot for scope ───────────────────────────────────────
        if _hc is None:
            _base_hc_tot = None
            _base_hc_by_role = {_rl: None for _rl in roles_permitidos}
            _base_hc_other = None
            _base_hc_mgr   = None
        elif _scope == "Overall":
            _base_hc_tot = _hc.get('total')
            _by_r = _hc.get('by_role', {})
            _base_hc_by_role = {
                'Accountant I':       float(_by_r.get('Accountant I', 0) or 0),
                'Accountant II':      float(_by_r.get('Accountant II', 0) or 0),
                'General Accountant': float(_by_r.get('General Accountant', 0) or 0),
                'Sr. Accountant':     float(_by_r.get('Sr. Accountant', 0) or 0),
            }
            _base_hc_other = float(_by_r.get('Other', 0) or 0)
            _base_hc_mgr   = float(_hc.get('mgr_total', 0) or 0)
        elif _scope_is_sr:
            _sr_hc_s4 = (
                (
                    _hc.get('by_sr_email', {}).get(str(_scope).strip().lower())
                    or _hc.get('by_lead_email', {}).get(str(_scope).strip().lower())
                    or _hc.get('by_sr', {}).get(_scope)
                    or _hc.get('by_sr_norm', {}).get(_norm_name(_scope))
                )
                if _hc else {}
            ) or {}
            _sr_roles_s4 = _sr_hc_s4.get('by_role', {})
            _sr_tot_s4   = _sr_hc_s4.get('total', 0) or None
            _base_hc_tot = _sr_tot_s4
            _base_hc_by_role = {
                'Accountant I':       float(_sr_roles_s4.get('Accountant I', 0)),
                'Accountant II':      float(_sr_roles_s4.get('Accountant II', 0)),
                'General Accountant': float(_sr_roles_s4.get('General Accountant', 0)),
                'Sr. Accountant':     float(_sr_roles_s4.get('Sr. Accountant', 0)),
            }
            _base_hc_other = None
            _base_hc_mgr   = float(_sr_hc_s4.get('managers', 0) or 0)
        else:
            _pod_hc_raw = {}
            _hbp = _hc.get('by_pod_role', pd.DataFrame()) if isinstance(_hc, dict) else pd.DataFrame()
            if not _hbp.empty and 'POD' in _hbp.columns:
                def _nhp(s): return str(s).lower().replace(' ', '').strip()
                _hbp_pnorm = _hbp['POD'].apply(_nhp)
                for _, _hr in _hbp[_hbp_pnorm == _nhp(_scope)].iterrows():
                    _pod_hc_raw[_hr['Capacity Role']] = int(_hr.get('HC', 0))
            # Total HC must count only productive roles (exclude 'Other' — managers
            # are tracked separately in their own row).
            _base_hc_tot = sum(
                v for k, v in _pod_hc_raw.items() if k != 'Other'
            ) or None
            _base_hc_by_role = {
                'Accountant I':       float(_pod_hc_raw.get('Accountant I', 0)),
                'Accountant II':      float(_pod_hc_raw.get('Accountant II', 0)),
                'General Accountant': float(_pod_hc_raw.get('General Accountant', 0)),
                'Sr. Accountant':     float(_pod_hc_raw.get('Sr. Accountant', 0)),
            }
            _base_hc_other = None
            # Manager count for this POD (key-matching same normalization as by_pod_role lookup)
            _mgr_by_pod_raw = _hc.get('mgr_by_pod', {}) if isinstance(_hc, dict) else {}
            _mgr_norm_map = {
                str(k).lower().replace(' ', '').strip(): int(v)
                for k, v in _mgr_by_pod_raw.items()
            }
            _base_hc_mgr = float(_mgr_norm_map.get(str(_scope).lower().replace(' ', '').strip(), 0))

        # ── Scope-specific setup (POD or Sr. Accountant) ─────────────────────
        _pod_clients_lower = set()
        _pm_all     = pd.DataFrame()
        _proles_all = pd.DataFrame()
        _pdf_raw    = pd.DataFrame()
        if _scope_is_sr:
            # Sr. scope: filter by clients assigned to this Sr. Accountant
            if 'Sr. Accountant' in _cli_df.columns and 'Client' in _cli_df.columns:
                _pod_clients_lower = set(
                    _cli_df[_cli_df['Sr. Accountant'].astype(str) == _scope]['Client']
                    .dropna().astype(str).str.strip().str.lower().unique()
                )
            if not _df_raw.empty and 'client_name' in _df_raw.columns:
                _pdf_raw = _df_raw[
                    _df_raw['client_name'].astype(str).str.strip().str.lower()
                    .isin(_pod_clients_lower)
                ]
        elif _scope_is_pod:
            if 'POD' in _cli_df.columns and 'Client' in _cli_df.columns:
                _cli_pod_norm = (
                    _cli_df['POD'].fillna('').astype(str).str.strip()
                    .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                )
                _pod_clients_lower = set(
                    _cli_df[_cli_pod_norm == _scope]['Client']
                    .dropna().astype(str).str.strip().str.lower().unique()
                )
            if not _pod_df.empty and 'POD' in _pod_df.columns:
                _pm_all     = _pod_df[(_pod_df['POD'] == _scope) & (_pod_df['Required Role'] == '>>> POD TOTAL')]
                _proles_all = _pod_df[(_pod_df['POD'] == _scope) & (_pod_df['Required Role'] != '>>> POD TOTAL')]
            if not _df_raw.empty and 'POD' in _df_raw.columns:
                _raw_pod_norm2 = (
                    _df_raw['POD'].fillna('').astype(str).str.strip()
                    .where(lambda s: ~s.str.lower().isin({'nan', 'none', ''}), 'No POD')
                )
                _pdf_raw = _df_raw[_raw_pod_norm2 == _scope]

        # ── Property / ticket metrics for scope ──────────────────────────────
        _src_raw = _pdf_raw if ((_scope_is_pod or _scope_is_sr) and not _pdf_raw.empty) else _df_raw
        if not _src_raw.empty:
            _csn = _src_raw.groupby('client_name', as_index=False).agg({
                c: 'first' for c in ['Res Prop', 'Commercial Properties', 'Res doors', 'Commercial Doors', 'SQFT Commercial']
                if c in _src_raw.columns
            })
            def _safe_num_s4(s): return pd.to_numeric(s, errors='coerce').fillna(0)
            _s_res_prop  = int(_safe_num_s4(_csn.get('Res Prop', 0)).sum())
            _s_comm_prop = int(_safe_num_s4(_csn.get('Commercial Properties', 0)).sum())
            _s_prop      = _s_res_prop + _s_comm_prop
            _s_res_door  = int(_safe_num_s4(_csn.get('Res doors', 0)).sum())
            _s_comm_door = int(_safe_num_s4(_csn.get('Commercial Doors', 0)).sum())
            _s_door      = _s_res_door + _s_comm_door
            _s_sqft      = int(_safe_num_s4(_csn.get('SQFT Commercial', 0)).sum())
        else:
            _s_res_prop = _s_comm_prop = _s_prop = _s_res_door = _s_comm_door = _s_door = _s_sqft = 0; _s_aht = 0.0

        # ── Read adjustments (only confirmed rows) ───────────────────────────
        _hc_adj_df  = st.session_state.s4v2_hc_adj_df
        _mrr_adj_df = st.session_state.s4v2_mrr_adj_df

        # Only apply confirmed HC rows
        _hc_adj_conf = _hc_adj_df[_hc_adj_df.get("Confirmed", pd.Series(False, index=_hc_adj_df.index)).eq(True)]
        _net_hc = {}
        for _rl in roles_permitidos:
            _up_r   = _hc_adj_conf[(_hc_adj_conf["Direction"] == "↑ Ramp Up")   & (_hc_adj_conf["Role"] == _rl)]
            _dn_r   = _hc_adj_conf[(_hc_adj_conf["Direction"] == "↓ Ramp Down") & (_hc_adj_conf["Role"] == _rl)]
            _net = []
            for _mc in _s4v2_mc:
                _uv = float(pd.to_numeric(_up_r[_mc].values[0] if not _up_r.empty else 0, errors='coerce') or 0)
                _dv = float(pd.to_numeric(_dn_r[_mc].values[0] if not _dn_r.empty else 0, errors='coerce') or 0)
                _net.append(_uv - _dv)
            _net_hc[_rl] = _net

        # Only apply confirmed MRR rows
        _mrr_adj_conf = _mrr_adj_df[_mrr_adj_df.get("Confirmed", pd.Series(False, index=_mrr_adj_df.index)).eq(True)]
        _new_mrr_r   = _mrr_adj_conf[_mrr_adj_conf["Adjustment"] == "⊕ New MRR"]
        _chrn_mrr_r  = _mrr_adj_conf[_mrr_adj_conf["Adjustment"] == "⊖ Churn MRR"]
        _adj_new_mrr   = [float(pd.to_numeric(_new_mrr_r[_mc].values[0]  if not _new_mrr_r.empty  else 0, errors='coerce') or 0) for _mc in _s4v2_mc]
        _adj_chrn_mrr  = [float(pd.to_numeric(_chrn_mrr_r[_mc].values[0] if not _chrn_mrr_r.empty else 0, errors='coerce') or 0) for _mc in _s4v2_mc]

        # ── Pre-compute Step 4: base hours + automation savings ──────────────
        # These depend only on scope, underlying data, automation rules, and month
        # params — NOT on HC / MRR / Hours adjustment tables.
        # Cache the result in session state so that editing the adjustment tables
        # is instant: the expensive loops are skipped on every cache hit.
        _s4a_raw = st.session_state.s4v2_auto_df
        _s4a_src = (
            _s4a_raw[_s4a_raw.get("Confirmed", pd.Series(False, index=_s4a_raw.index)).eq(True)].copy()
            if not _s4a_raw.empty else pd.DataFrame()
        )

        # Cache key: changes only when scope, data shapes, automation rules, or
        # month-calculation parameters change.
        try:
            _auto_hash = int(pd.util.hash_pandas_object(_s4a_raw).sum()) if not _s4a_raw.empty else 0
        except Exception:
            _auto_hash = 0
        _s4_cache_key = hash((
            _scope,
            calc_mode, fixed_days,
            _cli_df.shape[0]  if not _cli_df.empty  else 0,
            _src_raw.shape[0] if not _src_raw.empty else 0,
            _auto_hash,
        ))

        _s4_precomp = st.session_state.get('_s4v2_precomp', {})
        if _s4_precomp.get('key') == _s4_cache_key:
            # ── CACHE HIT: reuse previous result, skip all heavy loops ────────
            _s4_base_hrs_role  = _s4_precomp['bhr']
            _rb_scope          = _s4_precomp['rbs']
            _s4_auto_sav_role  = _s4_precomp['asr']
            _s4_auto_sav_total = _s4_precomp['ast']
        else:
            # ── CACHE MISS: run the full precomputation ───────────────────────
            _s4_base_hrs_role  = {_rl: [0.0]*7 for _rl in roles_permitidos}
            _s4_auto_sav_role  = {_rl: [0.0]*7 for _rl in roles_permitidos}
            _s4_auto_sav_total = [0.0]*7

            # 1. Base hours per role from Step 3 Final Hours (post Step-2+3 adj)
            _rb_scope = pd.DataFrame()
            if not _cli_df.empty:
                if _scope_is_sr and 'Client' in _cli_df.columns:
                    _rb_scope = _cli_df[
                        _cli_df['Client'].astype(str).str.strip().str.lower().isin(_pod_clients_lower)
                    ]
                elif _scope_is_pod and 'POD' in _cli_df.columns:
                    _rb_scope = _cli_df[_cli_df['POD'].astype(str).str.strip() == _scope]
                else:
                    _rb_scope = _cli_df
                for _bi, _bms in enumerate(meses_proyeccion):
                    _bcol = f"M{_bi+1} ({_bms}) - Final Hours"
                    if _bcol in _rb_scope.columns:
                        for _brl in roles_permitidos:
                            _s4_base_hrs_role[_brl][_bi] = float(
                                _rb_scope[_rb_scope['Required Role'].isin(
                                    [_brl] + ([GA2_ROLE] if _brl == 'General Accountant' else []))][_bcol].sum())

            # 2. Automation cascade (same logic as Step 3, using s4v2_auto_df)
            if not _s4a_src.empty and not _src_raw.empty and \
                    'type' in _src_raw.columns and 'subtype' in _src_raw.columns:
                _s4df = _src_raw.copy().reset_index(drop=True)
                _s4n  = len(_s4df)

                # Month params
                _s4mp = []
                for _mj, _msj in enumerate(meses_proyeccion):
                    _mdj = today + relativedelta(months=_mj)
                    _smj = pd.Timestamp(_mdj.replace(day=1).date())
                    _emj = pd.Timestamp((_smj + relativedelta(months=1) - relativedelta(days=1)).date())
                    _ndj = (fixed_days if calc_mode == "Fixed days per month"
                            else int(np.busday_count(_smj.strftime('%Y-%m-%d'),
                                                     (_emj + pd.Timedelta(days=1)).strftime('%Y-%m-%d'))))
                    _s4mp.append((_mj, _msj, _smj, _emj, _ndj))

                # Attendance % and learning-curve arrays (vectorised, shape: n_rows)
                _s4gl  = _s4df['Go Live'].values if 'Go Live' in _s4df.columns else [pd.NaT]*_s4n
                _s4fsd = _s4df['Final Service Date'].values if 'Final Service Date' in _s4df.columns else [pd.NaT]*_s4n
                _s4ap = {}; _s4lc = {}
                for _mj, _msj, _smj, _emj, _ndj in _s4mp:
                    _gls  = pd.to_datetime(pd.Series(_s4gl),  errors='coerce').fillna(_smj).clip(lower=_smj, upper=_emj)
                    _fsds = pd.to_datetime(pd.Series(_s4fsd), errors='coerce').fillna(_emj).clip(lower=_smj, upper=_emj)
                    _dias = np.busday_count(_gls.values.astype('datetime64[D]'),
                                            (_fsds + pd.Timedelta(days=1)).values.astype('datetime64[D]'))
                    _s4ap[_mj] = np.clip(np.maximum(_dias.astype(float), 0) / _ndj, 0.0, 1.0) if _ndj > 0 else np.zeros(_s4n)
                    # Zero out clients whose FSD fell BEFORE this month's start (same fix as Step 3)
                    _s4fsd_ser = pd.to_datetime(pd.Series(_s4fsd), errors='coerce')
                    _s4_churned = _s4fsd_ser.notna() & (_s4fsd_ser < _smj)
                    if _s4_churned.any():
                        _s4ap[_mj] = np.where(_s4_churned.values, 0.0, _s4ap[_mj])
                    _hgl  = pd.notna(pd.Series(_s4gl)).values
                    _glts = pd.DatetimeIndex(pd.to_datetime(pd.Series(_s4gl), errors='coerce').fillna(_smj))
                    _mdf  = np.where(_hgl, (_smj.year-_glts.year.values)*12+(_smj.month-_glts.month.values), 999).astype(int)
                    _ap2  = _s4ap[_mj]
                    _s4sm0 = _lc_short_m0(_s4gl)
                    _s4lc[_mj] = np.select(
                        [~_hgl|(_ap2==0),
                         (_mdf==0)&_hgl&(_ap2>0),
                         (_mdf==1)&_hgl&(_ap2>0)&~_s4sm0,
                         (_mdf==1)&_hgl&(_ap2>0)&_s4sm0,
                         (_mdf==2)&_hgl&(_ap2>0)&~_s4sm0,
                         (_mdf==2)&_hgl&(_ap2>0)&_s4sm0,
                         (_mdf==3)&_hgl&(_ap2>0)&_s4sm0],
                        [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0)

                # Build per-combo automation efficiency lookup dict
                def _s4am(v): return pd.isna(v) or str(v).strip() in ('', 'All')
                _s4ac = {}
                _s4up = (_s4df.assign(_tk=_s4df['type'].astype(str)+' - '+_s4df['subtype'].astype(str))
                              .assign(_pk=_s4df.get('POD', pd.Series('', index=_s4df.index)).fillna('').astype(str).str.strip())
                              .assign(_pmk=_s4df.get('PMS', pd.Series('', index=_s4df.index)).fillna('').astype(str).str.strip())
                              [['client_name','_tk','_pk','_pmk']].drop_duplicates())
                for _, _up in _s4up.iterrows():
                    _ck,_tk,_pk,_pmk = str(_up['client_name']).strip(), str(_up['_tk']).strip(), str(_up['_pk']).strip(), str(_up['_pmk']).strip()
                    _mc  = (_s4a_src["Client"].apply(_s4am)) | (_s4a_src["Client"]==_ck)
                    _mt  = (_s4a_src["Task (Type - Subtype)"].apply(_s4am)) | (_s4a_src["Task (Type - Subtype)"]==_tk)
                    _mpd = ((_s4a_src["POD"].apply(_s4am)) | (_s4a_src["POD"]==_pk)) if "POD" in _s4a_src.columns else pd.Series(True, index=_s4a_src.index)
                    _mpm = ((_s4a_src["PMS"].apply(_s4am)) | (_s4a_src["PMS"]==_pmk)) if "PMS" in _s4a_src.columns else pd.Series(True, index=_s4a_src.index)
                    _arows = _s4a_src[_mc & _mt & _mpd & _mpm]
                    _effs = []
                    for _mj2 in range(7):
                        _evp=_evr=_eap=_ear=0.0
                        if not _arows.empty:
                            for _,_au in _arows.iterrows():
                                _v = (pd.to_numeric(_au.get(f"M{_mj2+1} (%)", 0), errors='coerce') or 0.0)/100.0
                                _af = str(_au.get("Affects",""))
                                _ia = _af=="All (Vol + AHT)"
                                if "Vol Proc" in _af or _ia: _evp+=_v
                                if "Vol Rev"  in _af or _ia: _evr+=_v
                                if "AHT Proc" in _af or _ia: _eap+=_v
                                if "AHT Rev"  in _af or _ia: _ear+=_v
                        _effs.append((min(1.0,_evp),min(1.0,_evr),min(1.0,_eap),min(1.0,_ear)))
                    _s4ac[(_ck,_tk,_pk,_pmk)] = _effs

                # ── Vectorised savings computation (replaces iterrows loop) ───
                # Extract per-row arrays once, then compute all 6 months with numpy
                _ip2_arr  = np.array([
                    (lambda v: v if v not in ('nan','None','') else 'Accountant I')(
                        str(_s4df.at[_ri, 'Ideal Proc'] if 'Ideal Proc' in _s4df.columns
                            else _s4df.at[_ri, 'Proc Role'] if 'Proc Role' in _s4df.columns
                            else 'Accountant I').strip())
                    for _ri in range(_s4n)])
                _ir2_arr  = np.array([
                    (lambda v: v if v not in ('nan','None','') else 'Sr. Accountant')(
                        str(_s4df.at[_ri, 'Ideal Rev'] if 'Ideal Rev' in _s4df.columns
                            else _s4df.at[_ri, 'Rev Role'] if 'Rev Role' in _s4df.columns
                            else 'Sr. Accountant').strip())
                    for _ri in range(_s4n)])
                _ptx_arr  = pd.to_numeric(_s4df.get('Closed tickets with Proc time', 0), errors='coerce').fillna(0).values
                _rtx_arr  = pd.to_numeric(_s4df.get('Closed tickets with rev time',  0), errors='coerce').fillna(0).values
                _pa_arr   = pd.to_numeric(_s4df.get('>>> FINAL Capacity Proc AHT',   0), errors='coerce').fillna(0).values
                _ra_arr   = pd.to_numeric(_s4df.get('>>> FINAL Capacity Rev AHT',    0), errors='coerce').fillna(0).values
                _up_arr   = np.array([utilization_map.get(_r, util_acc1) for _r in _ip2_arr])
                _ur_arr   = np.array([utilization_map.get(_r, util_sr)   for _r in _ir2_arr])
                _ck_arr   = _s4df.get('client_name', pd.Series('', index=_s4df.index)).astype(str).str.strip().values
                _tk_arr   = (_s4df.get('type',   pd.Series('', index=_s4df.index)).astype(str) + ' - ' +
                             _s4df.get('subtype', pd.Series('', index=_s4df.index)).astype(str)).values
                _pk_arr   = _s4df.get('POD', pd.Series('', index=_s4df.index)).fillna('').astype(str).str.strip().values
                _pmk_arr  = _s4df.get('PMS', pd.Series('', index=_s4df.index)).fillna('').astype(str).str.strip().values

                # Build efficiency tensor (n_rows × 7 months × 4 factors) with one Python pass
                _eff_t = np.zeros((_s4n, 7, 4))
                for _ri in range(_s4n):
                    _ef2 = _s4ac.get((_ck_arr[_ri], _tk_arr[_ri], _pk_arr[_ri], _pmk_arr[_ri]), None)
                    if _ef2:
                        for _mj in range(7):
                            _eff_t[_ri, _mj, :] = _ef2[_mj]

                # Per-month vectorised computation
                for _mj3 in range(7):
                    _ac3 = _s4ap[_mj3]          # shape (n_rows,)
                    _lc3 = _s4lc[_mj3]          # shape (n_rows,)
                    _vp3 = _eff_t[:, _mj3, 0]
                    _vr3 = _eff_t[:, _mj3, 1]
                    _ap3 = _eff_t[:, _mj3, 2]
                    _ar3 = _eff_t[:, _mj3, 3]
                    _bp_sav = (_ptx_arr * _ac3 * _pa_arr * _lc3 / 60) * (_vp3 + _ap3 - _vp3 * _ap3)
                    _br_sav = (_rtx_arr * _ac3 * _ra_arr * _lc3 / 60) * (_vr3 + _ar3 - _vr3 * _ar3)
                    _sp3_arr = _bp_sav * (1 + (1 - _up_arr) + absenteeism + attrition)
                    _sr3_arr = _br_sav * (1 + (1 - _ur_arr) + absenteeism + attrition)
                    for _rl in roles_permitidos:
                        _pm = (_ip2_arr == _rl)
                        _rm = (_ir2_arr == _rl)
                        _s4_auto_sav_role[_rl][_mj3] += float(_sp3_arr[_pm].sum() + _sr3_arr[_rm].sum())
                    _s4_auto_sav_total[_mj3] += float(_sp3_arr.sum() + _sr3_arr.sum())

            # Store result in session-state cache
            st.session_state['_s4v2_precomp'] = {
                'key': _s4_cache_key,
                'bhr': _s4_base_hrs_role,
                'rbs': _rb_scope,
                'asr': _s4_auto_sav_role,
                'ast': _s4_auto_sav_total,
            }

        # ── Build scenario rows ──────────────────────────────────────────────
        _scen_rows = {}
        _scen_nums = {}   # raw numeric values for Before vs. After comparison
        _base_nums = {}   # Step-3 baseline numeric values (same keys)
        _months    = []

        # ── PERF: Pre-cache role costs/util and shrinkage once (was looked up
        # dozens of times per month via _s4p.loc[role, ...] = slow DataFrame ops).
        _cost_cache = {_rl: _s4_cost_val(_rl) for _rl in roles_permitidos}
        _util_cache = {_rl: _s4_util(_rl)     for _rl in roles_permitidos}
        _shrink_cache = {_rl: 2.0 - _util_cache[_rl] + absenteeism + attrition
                         for _rl in roles_permitidos}
        _c_a1 = _cost_cache['Accountant I']
        _c_a2 = _cost_cache['Accountant II']
        _c_gn = _cost_cache['General Accountant']
        _c_sr = _cost_cache['Sr. Accountant']

        # ── PERF: Pre-aggregate _rb_scope column sums per month (was summed
        # 3-4 times per month inside the loop on the same column).
        _rb_empty = _rb_scope.empty if hasattr(_rb_scope, 'empty') else True
        _rb_cols  = set(_rb_scope.columns) if not _rb_empty else set()
        _rb_sum_cache = {}
        _rb_rolefte_cache = {}  # (month_idx, role) -> float
        for _i_pc in range(len(meses_proyeccion)):
            _ms_pc = meses_proyeccion[_i_pc]
            for _suffix in ("Final Hours", "Base Hours", "Adjustments (+) Hrs",
                             "Adjustments (-) Hrs", "Productive Hours", "Final FTEs"):
                _c = f"M{_i_pc+1} ({_ms_pc}) - {_suffix}"
                if (not _rb_empty) and _c in _rb_cols:
                    _rb_sum_cache[_c] = float(_rb_scope[_c].sum())
            # Per-role FTE sums (avoids repeated .loc + .sum inside the baseline block)
            _cfte_pc = f"M{_i_pc+1} ({_ms_pc}) - Final FTEs"
            if (not _rb_empty) and _cfte_pc in _rb_cols:
                _gb_fte = _rb_scope.groupby('Required Role')[_cfte_pc].sum()
                for _brl in roles_permitidos:
                    _rb_rolefte_cache[(_i_pc, _brl)] = float(_gb_fte.get(_brl, 0.0))

        # ── PERF: Pre-parse _duc date columns + pre-compute per-month MRR masks
        # (was done every iteration via pd.to_datetime / date comparisons).
        _duc_mrr_by_month = {}
        if (not _duc.empty) and 'MRR' in _duc.columns:
            _duc_gl  = pd.to_datetime(_duc.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
            _duc_fsd = pd.to_datetime(_duc.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
            _duc_name_lower = _duc['client_name'].astype(str).str.strip().str.lower() if 'client_name' in _duc.columns else pd.Series([''] * len(_duc))
            _duc_mrr_vals = pd.to_numeric(_duc['MRR'], errors='coerce').fillna(0.0)
            _pod_clients_lower_set = set(_pod_clients_lower) if _pod_clients_lower else set()
            for _i_pc in range(len(meses_proyeccion)):
                _mdt_pc = today + relativedelta(months=_month_offsets[_i_pc])
                _sm_pc  = pd.Timestamp(_mdt_pc.replace(day=1).date())
                _em_pc  = pd.Timestamp((_sm_pc + relativedelta(months=1) - relativedelta(days=1)).date())
                _active_pc = (_duc_gl.isna() | (_duc_gl <= _em_pc)) & (_duc_fsd.isna() | (_duc_fsd >= _sm_pc))
                _duc_mrr_by_month[_i_pc] = (_sm_pc, _em_pc, _active_pc)

        # ── PERF: Pre-parse _src_raw date columns + precompute active masks
        # per month (for the AHT block — avoids pd.to_datetime on every iter).
        _src_empty = _src_raw.empty if hasattr(_src_raw, 'empty') else True
        if not _src_empty:
            _src_gl_all  = pd.to_datetime(_src_raw.get('Go Live',            pd.Series(dtype='datetime64[ns]')), errors='coerce')
            _src_fsd_all = pd.to_datetime(_src_raw.get('Final Service Date', pd.Series(dtype='datetime64[ns]')), errors='coerce')
        else:
            _src_gl_all  = pd.Series(dtype='datetime64[ns]')
            _src_fsd_all = pd.Series(dtype='datetime64[ns]')
        _src_active_by_month = {}
        _src_sm_em_by_month  = {}
        for _i_pc in range(len(meses_proyeccion)):
            _sm_s4 = pd.Timestamp((today + relativedelta(months=_month_offsets[_i_pc])).replace(day=1).date())
            _em_s4 = pd.Timestamp((_sm_s4 + relativedelta(months=1) - relativedelta(days=1)).date())
            _src_sm_em_by_month[_i_pc] = (_sm_s4, _em_s4)
            if not _src_empty:
                _src_active_by_month[_i_pc] = (
                    (_src_gl_all.isna()  | (_src_gl_all  <= _em_s4)) &
                    (_src_fsd_all.isna() | (_src_fsd_all >= _sm_s4))
                )

        for _i, _ms in enumerate(meses_proyeccion):
            if _i >= len(_exec): break
            _r   = _exec.iloc[_i]
            _months.append(_ms)
            _col = _ms

            _mi_new_mrr  = _adj_new_mrr[_i]  if _i < len(_adj_new_mrr)  else 0.0
            _mi_chrn_mrr = _adj_chrn_mrr[_i] if _i < len(_adj_chrn_mrr) else 0.0
            _net_adj_by_role = {_rl: (_net_hc[_rl][_i] if _i < len(_net_hc.get(_rl, [])) else 0) for _rl in roles_permitidos}
            _net_adj_total   = sum(_net_adj_by_role.values())

            if _scope == "Overall":
                # Use Step 3 final hours (post all adjustments) as base so Step 4 = Step 3 when no changes
                _b_curr = float(_r.get("7. Total Required Hours (Final)", 0) or 0)
                _b_base = float(_r.get("3. Total Hours (Pre-Auto)", 0) or 0)   # for shrinkage/productivity display
                _b_new  = float(_r.get("New Clients Hours", 0) or 0)
                _b_chrn = float(_r.get("Confirmed Churn (Hrs)", 0) or 0)
                _b_ap   = float(_r.get("5. Manual Adjustments (+) Hrs", 0) or 0)
                _b_am   = float(_r.get("6. Manual Adjustments (-) Hrs", 0) or 0)
                _b_prod = float(_r.get("1. Productive Hours (Pure Base)", 0) or 0)
                _b_mrr  = float(_r.get("Total MRR ($)", 0) or 0)
                _b_newm = float(_r.get("New MRR ($)", 0) or 0)
                _b_chnm = float(_r.get("Lost MRR (Churn) ($)", 0) or 0)
                _b_wday = float(_r.get("Working Days (Used)", _wdays_d.get(_i, 21)) or _wdays_d.get(_i, 21))
            else:
                _cfin  = f"M{_i+1} ({_ms}) - Final Hours"
                _cbase = f"M{_i+1} ({_ms}) - Base Hours"
                _cplus = f"M{_i+1} ({_ms}) - Adjustments (+) Hrs"
                _cmins = f"M{_i+1} ({_ms}) - Adjustments (-) Hrs"
                if _scope_is_sr:
                    # Sr. scope: sum Final Hours per role from pre-computed breakdown
                    _b_curr = sum(_s4_base_hrs_role.get(_rl, [0.0]*7)[_i] for _rl in roles_permitidos)
                    _b_base = _rb_sum_cache.get(_cbase, _b_curr)
                    _b_ap   = 0.0
                    _b_am   = 0.0
                else:
                    # POD scope: use Final Hours from _rb_scope (post Step-2 + Step-3 adjusted)
                    _b_curr = _rb_sum_cache.get(_cfin,  0.0)
                    _b_base = _rb_sum_cache.get(_cbase, _b_curr)
                    _b_ap   = _rb_sum_cache.get(_cplus, 0.0)
                    _b_am   = _rb_sum_cache.get(_cmins, 0.0)
                # Productive hours (no shrinkage) from scoped data.
                # If the column doesn't exist in _cli_df, derive from base hours ÷ shrinkage
                # so productivity reads the correct utilization target instead of 100%.
                _cprod_s4 = f"M{_i+1} ({_ms}) - Productive Hours"
                _b_prod_raw = _rb_sum_cache.get(_cprod_s4)
                if _b_prod_raw is not None:
                    _b_prod = _b_prod_raw
                else:
                    # productive_hrs = base_hrs / shrink_factor  (shrink = 2-util+abs+att)
                    _b_prod = sum(
                        _s4_base_hrs_role.get(_rl, [0.0]*7)[_i] / max(_shrink_cache.get(_rl, 1.0), 0.01)
                        for _rl in roles_permitidos
                    )
                # Recalculate _b_base from role breakdown to keep consistent with _b_prod
                _b_base_from_roles = sum(_s4_base_hrs_role.get(_rl, [0.0]*7)[_i] for _rl in roles_permitidos)
                if _b_base_from_roles > 0:
                    _b_base = _b_base_from_roles
                _b_new  = _fd.get('pod_new_hrs',   {}).get(_ms, {}).get(_scope, 0.0)
                _b_chrn = _fd.get('pod_churn',     {}).get(_ms, {}).get(_scope, 0.0)
                _b_newm = _fd.get('pod_new_mrr',   {}).get(_ms, {}).get(_scope, 0.0)
                _b_chnm = _fd.get('pod_churn_mrr', {}).get(_ms, {}).get(_scope, 0.0)
                _b_wday = float(_wdays_d.get(_i, 21))
                _b_mrr  = 0.0
                # Use cached per-month date mask (date ops done once, above the loop)
                if _i in _duc_mrr_by_month and _pod_clients_lower_set:
                    _sm, _em, _active_mask = _duc_mrr_by_month[_i]
                    _mk = _active_mask & _duc_name_lower.isin(_pod_clients_lower_set)
                    _b_mrr = float(_duc_mrr_vals[_mk].sum())

            # ── FTEs from pre-auto base + Step-4 automation savings ──────────
            _d_fte_m = float(_dict_hrs_fte.get(_i, 157.5) or 157.5)
            _req_a1 = max(0.0, (_s4_base_hrs_role.get('Accountant I',       [0.0]*7)[_i] - _s4_auto_sav_role.get('Accountant I',       [0.0]*7)[_i]) / _d_fte_m)
            _req_a2 = max(0.0, (_s4_base_hrs_role.get('Accountant II',      [0.0]*7)[_i] - _s4_auto_sav_role.get('Accountant II',      [0.0]*7)[_i]) / _d_fte_m)
            _req_gn = max(0.0, (_s4_base_hrs_role.get('General Accountant', [0.0]*7)[_i] - _s4_auto_sav_role.get('General Accountant', [0.0]*7)[_i]) / _d_fte_m)
            _req_sr = max(0.0, (_s4_base_hrs_role.get('Sr. Accountant',     [0.0]*7)[_i] - _s4_auto_sav_role.get('Sr. Accountant',     [0.0]*7)[_i]) / _d_fte_m)

            # ── Hours adjustments per role ────────────────────────────────────
            _hrs_role_df   = st.session_state.s4v2_hrs_role_df
            _hrs_role_conf = _hrs_role_df[_hrs_role_df.get("Confirmed", pd.Series(False, index=_hrs_role_df.index)).eq(True)]
            _mc_key        = _s4v2_mc[_i] if _i < len(_s4v2_mc) else _s4v2_mc[-1]

            _hrs_adj_by_role = {}
            for _rl in roles_permitidos:
                _rrow = _hrs_role_conf[_hrs_role_conf["Role"] == _rl]
                _hrs_adj_by_role[_rl] = float(pd.to_numeric(
                    _rrow[_mc_key].values[0] if not _rrow.empty else 0, errors='coerce') or 0)

            # PERF: pre-cached shrinkage per role (computed once before the loop)
            _shrink_a1 = _shrink_cache['Accountant I']
            _shrink_a2 = _shrink_cache['Accountant II']
            _shrink_gn = _shrink_cache['General Accountant']
            _shrink_sr = _shrink_cache['Sr. Accountant']

            _adj_fte_a1 = (_hrs_adj_by_role.get('Accountant I',       0) * _shrink_a1) / _d_fte_m
            _adj_fte_a2 = (_hrs_adj_by_role.get('Accountant II',      0) * _shrink_a2) / _d_fte_m
            _adj_fte_gn = (_hrs_adj_by_role.get('General Accountant', 0) * _shrink_gn) / _d_fte_m
            _adj_fte_sr = (_hrs_adj_by_role.get('Sr. Accountant',     0) * _shrink_sr) / _d_fte_m

            _hrs_total_adj = (
                _hrs_adj_by_role.get('Accountant I',       0) * _shrink_a1 +
                _hrs_adj_by_role.get('Accountant II',      0) * _shrink_a2 +
                _hrs_adj_by_role.get('General Accountant', 0) * _shrink_gn +
                _hrs_adj_by_role.get('Sr. Accountant',     0) * _shrink_sr
            )

            # ── Add Hours (Scenario) per scope ───────────────────────────────
            _s4_mhrs_col = f"M{_i+1} (Hrs)"
            _s4_hist_raw = st.session_state.get('s4v2_hist_df', pd.DataFrame())
            _s4_hist_conf = _s4_hist_raw[
                _s4_hist_raw.get('Confirmed', pd.Series(False, index=_s4_hist_raw.index)).eq(True)
            ] if not _s4_hist_raw.empty else pd.DataFrame()
            # Scope filter
            if not _s4_hist_conf.empty:
                if _scope_is_pod:
                    _s4h_pod_match = _s4_hist_conf['POD'].astype(str).str.strip() == _scope
                    _s4h_cli_match = (_s4_hist_conf.get('Client', pd.Series('', index=_s4_hist_conf.index))
                                      .astype(str).str.strip().str.lower().isin(_pod_clients_lower))
                    _s4_hist_conf = _s4_hist_conf[_s4h_pod_match | _s4h_cli_match]
                elif _scope_is_sr:
                    _s4_hist_conf = _s4_hist_conf[
                        _s4_hist_conf.get('Client', pd.Series('', index=_s4_hist_conf.index))
                        .astype(str).str.strip().str.lower().isin(_pod_clients_lower)
                    ]
                # else Overall: use all confirmed rows
            _s4_add_hrs_by_role = {}
            _s4_add_hrs_total   = 0.0
            if not _s4_hist_conf.empty and _s4_mhrs_col in _s4_hist_conf.columns:
                for _rl in roles_permitidos:
                    _rl_mask = _s4_hist_conf['Required Role'].astype(str).str.strip() == _rl
                    _rl_hrs  = float(pd.to_numeric(_s4_hist_conf.loc[_rl_mask, _s4_mhrs_col], errors='coerce').fillna(0.0).sum())
                    _s4_add_hrs_by_role[_rl] = _rl_hrs
                    _s4_add_hrs_total += _rl_hrs * _shrink_cache.get(_rl, 1.0)

            # ── Reduce Hours (Scenario) per scope ────────────────────────────
            _s4_red_raw = st.session_state.get('s4v2_red_df', pd.DataFrame())
            _s4_red_conf = _s4_red_raw[
                _s4_red_raw.get('Confirmed', pd.Series(False, index=_s4_red_raw.index)).eq(True)
            ] if not _s4_red_raw.empty else pd.DataFrame()
            if not _s4_red_conf.empty:
                if _scope_is_pod:
                    _s4r_pod_match = _s4_red_conf['POD'].astype(str).str.strip() == _scope
                    _s4r_cli_match = (_s4_red_conf.get('Client', pd.Series('', index=_s4_red_conf.index))
                                      .astype(str).str.strip().str.lower().isin(_pod_clients_lower))
                    _s4_red_conf = _s4_red_conf[_s4r_pod_match | _s4r_cli_match]
                elif _scope_is_sr:
                    _s4_red_conf = _s4_red_conf[
                        _s4_red_conf.get('Client', pd.Series('', index=_s4_red_conf.index))
                        .astype(str).str.strip().str.lower().isin(_pod_clients_lower)
                    ]
            _s4_red_hrs_by_role = {}
            _s4_red_hrs_total   = 0.0
            if not _s4_red_conf.empty and _s4_mhrs_col in _s4_red_conf.columns:
                for _rl in roles_permitidos:
                    _rl_mask = _s4_red_conf['Required Role'].astype(str).str.strip() == _rl
                    _rl_hrs  = float(pd.to_numeric(_s4_red_conf.loc[_rl_mask, _s4_mhrs_col], errors='coerce').fillna(0.0).sum())
                    _s4_red_hrs_by_role[_rl] = _rl_hrs
                    _s4_red_hrs_total += _rl_hrs * _shrink_cache.get(_rl, 1.0)
                # Also count rows without a specific role (prorate across all roles)
                _s4r_no_role = _s4_red_conf[
                    _s4_red_conf.get('Required Role', pd.Series('', index=_s4_red_conf.index))
                    .astype(str).str.strip().isin(['', 'nan', 'None'])
                ]
                if not _s4r_no_role.empty:
                    _s4r_norole_hrs = float(pd.to_numeric(_s4r_no_role[_s4_mhrs_col], errors='coerce').fillna(0.0).sum())
                    _s4_red_hrs_total += _s4r_norole_hrs  # use average shrinkage for generic rows

            # ── Door Count Variation (Scenario) per scope ────────────────────
            _s4_dc_raw_s4 = st.session_state.get('s4v2_doorcount_df', pd.DataFrame())
            _s4_dc_conf   = _s4_dc_raw_s4[
                _s4_dc_raw_s4.get('Confirmed', pd.Series(False, index=_s4_dc_raw_s4.index)).eq(True)
            ] if not _s4_dc_raw_s4.empty else pd.DataFrame()
            _s4_dc_adj_hrs = 0.0
            _s4_mpct_col = f"M{_i+1} (%)"
            if not _s4_dc_conf.empty and _s4_mpct_col in _s4_dc_conf.columns:
                # Build per-client base hours from _rb_scope (post Step-3 Final Hours)
                _s4_rb_noempty = not (_rb_scope.empty if hasattr(_rb_scope, 'empty') else True)
                _s4_bcol = f"M{_i+1} ({_ms}) - Final Hours"
                for _, _dcr in _s4_dc_conf.iterrows():
                    _dc_cli  = str(_dcr.get('Client', '') or '').strip()
                    _dc_pod  = str(_dcr.get('POD', '') or '').strip()
                    _dc_pct  = float(pd.to_numeric(_dcr.get(_s4_mpct_col, 0), errors='coerce') or 0.0)
                    if _dc_pct == 0.0 or not _dc_cli:
                        continue
                    # Scope check: if we're in a POD scope, the client must belong to it
                    if _scope_is_pod and _dc_cli.lower() not in _pod_clients_lower:
                        if _dc_pod and _dc_pod != _scope:
                            continue
                    elif _scope_is_sr and _dc_cli.lower() not in _pod_clients_lower:
                        continue
                    # Get client's base hours from rb_scope
                    if _s4_rb_noempty and 'Client' in _rb_scope.columns and _s4_bcol in _rb_scope.columns:
                        _cli_mask_dc = _rb_scope['Client'].astype(str).str.strip().str.lower() == _dc_cli.lower()
                        _cli_base_hrs = float(_rb_scope.loc[_cli_mask_dc, _s4_bcol].sum())
                    else:
                        _cli_base_hrs = 0.0
                    _s4_dc_adj_hrs += _cli_base_hrs * (_dc_pct / 100.0)

            # ── Per-role FTE adjustments from Add/Remove Hours ───────────────
            _add_fte_a1 = (_s4_add_hrs_by_role.get('Accountant I',       0) * _shrink_a1) / _d_fte_m
            _add_fte_a2 = (_s4_add_hrs_by_role.get('Accountant II',      0) * _shrink_a2) / _d_fte_m
            _add_fte_gn = (_s4_add_hrs_by_role.get('General Accountant', 0) * _shrink_gn) / _d_fte_m
            _add_fte_sr = (_s4_add_hrs_by_role.get('Sr. Accountant',     0) * _shrink_sr) / _d_fte_m
            _red_fte_a1 = (_s4_red_hrs_by_role.get('Accountant I',       0) * _shrink_a1) / _d_fte_m
            _red_fte_a2 = (_s4_red_hrs_by_role.get('Accountant II',      0) * _shrink_a2) / _d_fte_m
            _red_fte_gn = (_s4_red_hrs_by_role.get('General Accountant', 0) * _shrink_gn) / _d_fte_m
            _red_fte_sr = (_s4_red_hrs_by_role.get('Sr. Accountant',     0) * _shrink_sr) / _d_fte_m

            # Final Required FTEs (post-auto base + hours adjustments + add/reduce hours)
            _new_req_a1  = max(0.0, _req_a1 + _adj_fte_a1 + _add_fte_a1 - _red_fte_a1)
            _new_req_a2  = max(0.0, _req_a2 + _adj_fte_a2 + _add_fte_a2 - _red_fte_a2)
            _new_req_gn  = max(0.0, _req_gn + _adj_fte_gn + _add_fte_gn - _red_fte_gn)
            _new_req_sr  = max(0.0, _req_sr + _adj_fte_sr + _add_fte_sr - _red_fte_sr)
            _new_req_tot = _new_req_a1 + _new_req_a2 + _new_req_gn + _new_req_sr

            # Automation savings in total hours (for "(-) Automations" display row)
            _scen_auto_hrs = _s4_auto_sav_total[_i] if _i < len(_s4_auto_sav_total) else 0.0
            _new_b_auto    = _scen_auto_hrs
            _new_b_fin     = max(0.0, _b_curr - _scen_auto_hrs + _hrs_total_adj + _s4_add_hrs_total - _s4_red_hrs_total + _s4_dc_adj_hrs)

            # ── Apply Actual HC adjustments ──────────────────────────────────
            _m_tot  = (float(_base_hc_tot) + _net_adj_total) if _base_hc_tot is not None else None
            _m_acc1 = float(_base_hc_by_role.get('Accountant I', 0) or 0)       + _net_adj_by_role.get('Accountant I', 0)
            _m_acc2 = float(_base_hc_by_role.get('Accountant II', 0) or 0)      + _net_adj_by_role.get('Accountant II', 0)
            _m_gen  = float(_base_hc_by_role.get('General Accountant', 0) or 0) + _net_adj_by_role.get('General Accountant', 0)
            _m_sr   = float(_base_hc_by_role.get('Sr. Accountant', 0) or 0)     + _net_adj_by_role.get('Sr. Accountant', 0)
            _m_mgr  = float(_base_hc_mgr) if _base_hc_mgr is not None else None
            _m_mrr  = _b_mrr + _mi_new_mrr - _mi_chrn_mrr

            _d_tot  = round(_m_tot  - _new_req_tot, 2) if _m_tot  is not None else None
            _d_acc1 = round(_m_acc1 - _new_req_a1,  2) if _base_hc_by_role.get('Accountant I')       is not None else None
            _d_acc2 = round(_m_acc2 - _new_req_a2,  2) if _base_hc_by_role.get('Accountant II')      is not None else None
            _d_gen  = round(_m_gen  - _new_req_gn,  2) if _base_hc_by_role.get('General Accountant') is not None else None
            _d_sr   = round(_m_sr   - _new_req_sr,  2) if _base_hc_by_role.get('Sr. Accountant')     is not None else None
            _rev_hc = _m_mrr / _m_tot if (_m_tot and _m_tot > 0) else None
            _tgt    = (_b_prod / _b_base * 100) if _b_base > 0 else 0
            _hol    = holidays_per_month.get(_ms, 0)

            # Capacity Cost = Required FTEs × cost per role (PERF: cached costs)
            _s4_cap_cost = (
                _new_req_a1 * _c_a1 +
                _new_req_a2 * _c_a2 +
                _new_req_gn * _c_gn +
                _new_req_sr * _c_sr
            )
            _s4_cap_margin     = _m_mrr - _s4_cap_cost
            _s4_cap_margin_pct = (_s4_cap_margin / _m_mrr * 100) if _m_mrr and _m_mrr != 0 else None
            # Expected Cost = Actual HC × cost per role (PERF: cached costs)
            _s4_exp_cost = (
                _m_acc1 * _c_a1 +
                _m_acc2 * _c_a2 +
                _m_gen  * _c_gn +
                _m_sr   * _c_sr
            )
            _s4_exp_margin     = _m_mrr - _s4_exp_cost
            _s4_exp_margin_pct = (_s4_exp_margin / _m_mrr * 100) if _m_mrr and _m_mrr != 0 else None

            _s4_shrinkage_hrs = _b_base - _b_prod
            _scen_rows.setdefault("━ Required Hours",            {})[_col] = _fmt(_new_b_fin,  'n')
            _scen_rows.setdefault("  Current Customer Hours",    {})[_col] = _fmt(_b_prod, 'n')
            _scen_rows.setdefault("  Shrinkage (Hrs)",           {})[_col] = _fmt(_s4_shrinkage_hrs if _s4_shrinkage_hrs > 0 else None, 'n')
            _scen_rows.setdefault("  (+) New Customer Hours",    {})[_col] = _fmt(_b_new  if _b_new  else None, 'n')
            _scen_rows.setdefault("  (-) Confirmed Churn (Hrs)", {})[_col] = _fmt(_b_chrn if _b_chrn else None, 'n')
            _scen_rows.setdefault("  (-) Automations",           {})[_col] = _fmt(_new_b_auto if _new_b_auto else None, 'n')
            _scen_rows.setdefault("  (+) Manual Adjustments",    {})[_col] = _fmt(_b_ap - _b_am if (_b_ap - _b_am) != 0 else None, 'n')
            _scen_rows.setdefault("  (+) Add Hours (Scenario)",  {})[_col] = _fmt(_s4_add_hrs_total if _s4_add_hrs_total else None, 'n')
            _scen_rows.setdefault("  (-) Reduce Hours (Scenario)",{})[_col] = _fmt(_s4_red_hrs_total if _s4_red_hrs_total else None, 'n')
            _scen_rows.setdefault("  (+/-) Door Count (Scenario)",{})[_col] = _fmt(_s4_dc_adj_hrs if _s4_dc_adj_hrs else None, 'n')
            _scen_rows.setdefault("(/) Capacity Productivity",  {})[_col] = _fmt(_tgt, '%')
            _scen_rows.setdefault("(/) Shrinkage (%)",          {})[_col] = _fmt(100 - _tgt if _new_b_fin > 0 else None, '%')
            _s4_act_hc_prod = (
                (_m_acc1 * _util_cache['Accountant I']       +
                 _m_acc2 * _util_cache['Accountant II']      +
                 _m_gen  * _util_cache['General Accountant'] +
                 _m_sr   * _util_cache['Sr. Accountant'])
                / _m_tot * 100
            ) if _m_tot and _m_tot > 0 else None
            _scen_rows.setdefault("(/) Actual HC Productivity", {})[_col] = _fmt(_s4_act_hc_prod, '%')
            _scen_rows.setdefault("━ Required HC (FTEs)",        {})[_col] = _fmt(_new_req_tot,'fte')
            _scen_rows.setdefault("  · Accountant I",            {})[_col] = _fmt(_new_req_a1, 'fte')
            _scen_rows.setdefault("  · Accountant II",           {})[_col] = _fmt(_new_req_a2, 'fte')
            _scen_rows.setdefault("  · General Accountant",      {})[_col] = _fmt(_new_req_gn, 'fte')
            _scen_rows.setdefault("  · Sr. Accountant",          {})[_col] = _fmt(_new_req_sr, 'fte')
            _scen_rows.setdefault("━ Actual HC (Report)",        {})[_col] = _fmt(_m_tot,  'fte')
            _scen_rows.setdefault("  · Accountant I (actual)",   {})[_col] = _fmt(_m_acc1, 'fte')
            _scen_rows.setdefault("  · Accountant II (actual)",  {})[_col] = _fmt(_m_acc2, 'fte')
            _scen_rows.setdefault("  · General Acc. (actual)",   {})[_col] = _fmt(_m_gen,  'fte')
            _scen_rows.setdefault("  · Sr. Accountant (actual)", {})[_col] = _fmt(_m_sr,   'fte')
            _scen_rows.setdefault("  · Managers (actual)",       {})[_col] = _fmt(_m_mgr,  'fte')
            _scen_rows.setdefault("━ HC Δ (Actual − Required)",  {})[_col] = _fmt(_d_tot,  'dec')
            _scen_rows.setdefault("  · Δ Accountant I",          {})[_col] = _fmt(_d_acc1, 'dec')
            _scen_rows.setdefault("  · Δ Accountant II",         {})[_col] = _fmt(_d_acc2, 'dec')
            _scen_rows.setdefault("  · Δ General Accountant",    {})[_col] = _fmt(_d_gen,  'dec')
            _scen_rows.setdefault("  · Δ Sr. Accountant",        {})[_col] = _fmt(_d_sr,   'dec')
            _scen_rows.setdefault("━ MRR ($)",                   {})[_col] = _fmt(_m_mrr,  '$')
            _m_new_mrr_disp = _b_newm + _mi_new_mrr
            _m_chrn_mrr_disp= _b_chnm + _mi_chrn_mrr
            _scen_rows.setdefault("  (+) New MRR ($)",           {})[_col] = _fmt(_m_new_mrr_disp  if _m_new_mrr_disp  else None, '$')
            _scen_rows.setdefault("  (-) Churn MRR ($)",         {})[_col] = _fmt(_m_chrn_mrr_disp if _m_chrn_mrr_disp else None, '$')
            _scen_rows.setdefault("  Revenue / HC ($)",          {})[_col] = _fmt(_rev_hc, '$')
            _scen_rows.setdefault("━ Cost & Margin",             {})[_col] = _fmt(_s4_exp_margin_pct, '%')
            _scen_rows.setdefault("  Capacity Cost ($)",         {})[_col] = _fmt(_s4_cap_cost, '$')
            _scen_rows.setdefault("  Capacity Margin ($)",       {})[_col] = _fmt(_s4_cap_margin, '$')
            _scen_rows.setdefault("  Capacity Margin (%)",       {})[_col] = _fmt(_s4_cap_margin_pct, '%')
            _scen_rows.setdefault("  Expected Cost ($)",         {})[_col] = _fmt(_s4_exp_cost, '$')
            _scen_rows.setdefault("  Expected Margin ($)",       {})[_col] = _fmt(_s4_exp_margin, '$')
            _scen_rows.setdefault("  Expected Margin (%)",       {})[_col] = _fmt(_s4_exp_margin_pct, '%')
            # Per-month learning-curve-aware AHT and split ticket counts
            # (PERF: date columns parsed once above the loop; active masks cached.)
            _s4aht_sm, _s4aht_em = _src_sm_em_by_month[_i]
            if not _src_empty:
                _src_m = _src_raw[_src_active_by_month[_i]].copy()
            else:
                _src_m = _src_raw
            if not _src_m.empty and 'Go Live' in _src_m.columns:
                _s4aht_gl  = pd.to_datetime(_src_m['Go Live'], errors='coerce')
                _s4aht_hgl = _s4aht_gl.notna()
                _s4aht_glf = _s4aht_gl.fillna(_s4aht_sm)
                _s4aht_md  = np.where(_s4aht_hgl,
                    (_s4aht_sm.year  - _s4aht_glf.dt.year)  * 12 +
                    (_s4aht_sm.month - _s4aht_glf.dt.month), 999)
                _s4aht_sm0 = _lc_short_m0(_src_m['Go Live'].values)
                _s4aht_lc  = np.select(
                    [~_s4aht_hgl,
                     (_s4aht_md==0),
                     (_s4aht_md==1)&~_s4aht_sm0,
                     (_s4aht_md==1)&_s4aht_sm0,
                     (_s4aht_md==2)&~_s4aht_sm0,
                     (_s4aht_md==2)&_s4aht_sm0,
                     (_s4aht_md==3)&_s4aht_sm0],
                    [1.0, 1.17, 1.03, 1.17, 1.02, 1.03, 1.02], default=1.0)
            else:
                _s4aht_lc = np.ones(len(_src_m)) if not _src_m.empty else np.array([1.0])
            _s4_ptix = _safe_num_s4(_src_m.get('Closed tickets with Proc time', pd.Series(dtype=float))) if not _src_m.empty else pd.Series([0.0])
            _s4_rtix = _safe_num_s4(_src_m.get('Closed tickets with rev time',  pd.Series(dtype=float))) if not _src_m.empty else pd.Series([0.0])
            _s4_paht = _safe_num_s4(_src_m.get('>>> FINAL Capacity Proc AHT',   pd.Series(dtype=float))) if not _src_m.empty else pd.Series([0.0])
            _s4_raht = _safe_num_s4(_src_m.get('>>> FINAL Capacity Rev AHT',    pd.Series(dtype=float))) if not _src_m.empty else pd.Series([0.0])
            _s4_proc_tix = int(_s4_ptix.sum())
            _s4_rev_tix  = int(_s4_rtix.sum())
            _s4_tot_tix  = _s4_proc_tix + _s4_rev_tix
            _s_aht = (
                (_s4_ptix * _s4_paht * _s4aht_lc).sum() +
                (_s4_rtix * _s4_raht * _s4aht_lc).sum()
            ) / _s4_tot_tix if _s4_tot_tix > 0 else 0.0
            # Active client count for this scope this month (PERF: reuse cached masks)
            _s4_cli_count = 0
            if _i in _duc_mrr_by_month and not _duc.empty:
                _sm_c, _em_c, _active_c = _duc_mrr_by_month[_i]
                if _scope == "Overall":
                    _s4_cli_count = int(_active_c.sum())
                elif _pod_clients_lower_set:
                    _s4_cli_count = int((_active_c & _duc_name_lower.isin(_pod_clients_lower_set)).sum())
            # ── Per-month properties/doors/sqft (active clients only) ──────
            if _i in _duc_mrr_by_month and not _duc.empty and 'client_name' in _duc.columns and not _csn.empty:
                _sm_s4p, _em_s4p, _act_s4p = _duc_mrr_by_month[_i]
                _act_names_s4 = set(_duc.loc[_act_s4p, 'client_name'].astype(str).str.strip().str.lower())
                if _pod_clients_lower_set:
                    _act_names_s4 &= _pod_clients_lower_set
                _csn_m = _csn[_csn['client_name'].astype(str).str.strip().str.lower().isin(_act_names_s4)]
                _s_res_prop  = int(_safe_num_s4(_csn_m.get('Res Prop', pd.Series(dtype=float))).sum())
                _s_comm_prop = int(_safe_num_s4(_csn_m.get('Commercial Properties', pd.Series(dtype=float))).sum())
                _s_prop      = _s_res_prop + _s_comm_prop
                _s_res_door  = int(_safe_num_s4(_csn_m.get('Res doors', pd.Series(dtype=float))).sum())
                _s_comm_door = int(_safe_num_s4(_csn_m.get('Commercial Doors', pd.Series(dtype=float))).sum())
                _s_door      = _s_res_door + _s_comm_door
                _s_sqft      = int(_safe_num_s4(_csn_m.get('SQFT Commercial', pd.Series(dtype=float))).sum())
            _scen_rows.setdefault("━ Property Count",            {})[_col] = _fmt(_s_prop, 'n')
            _scen_rows.setdefault("  Res Properties",            {})[_col] = _fmt(_s_res_prop if _s_res_prop else None, 'n')
            _scen_rows.setdefault("  Comm Properties",           {})[_col] = _fmt(_s_comm_prop if _s_comm_prop else None, 'n')
            _scen_rows.setdefault("  Client Count",              {})[_col] = _fmt(_s4_cli_count, 'n')
            _scen_rows.setdefault("  Res Doors",                 {})[_col] = _fmt(_s_res_door if _s_res_door else None, 'n')
            _scen_rows.setdefault("  Comm Doors",                {})[_col] = _fmt(_s_comm_door if _s_comm_door else None, 'n')
            _scen_rows.setdefault("  SQFT (Comm)",               {})[_col] = _fmt(_s_sqft if _s_sqft else None, 'n')
            _scen_rows.setdefault("  Tickets to Process",        {})[_col] = _fmt(_s4_proc_tix, 'n')
            _scen_rows.setdefault("  Tickets to Review",         {})[_col] = _fmt(_s4_rev_tix,  'n')
            _scen_rows.setdefault("  AHT (min)",                 {})[_col] = _fmt(_s_aht,        'dec')
            _scen_rows.setdefault("━ Working Days",              {})[_col] = _fmt(_b_wday, 'n')
            _scen_rows.setdefault("  Holidays",                  {})[_col] = _fmt(_hol,    'n')

            # ── Capture raw numerics for Before vs. After summary ────────────
            _scen_nums.setdefault("Required Hours (Hrs)",        {})[_col] = _new_b_fin
            _scen_nums.setdefault("Required HC (FTEs)",          {})[_col] = _new_req_tot
            _scen_nums.setdefault("  · Accountant I",            {})[_col] = _new_req_a1
            _scen_nums.setdefault("  · Accountant II",           {})[_col] = _new_req_a2
            _scen_nums.setdefault("  · General Accountant",      {})[_col] = _new_req_gn
            _scen_nums.setdefault("  · Sr. Accountant",          {})[_col] = _new_req_sr
            _scen_nums.setdefault("HC Δ (Actual − Required)",    {})[_col] = _d_tot   if _d_tot   is not None else float('nan')
            _scen_nums.setdefault("MRR ($)",                     {})[_col] = _m_mrr
            _scen_nums.setdefault("Expected Margin (%)",         {})[_col] = _s4_exp_margin_pct if _s4_exp_margin_pct is not None else float('nan')
            _scen_nums.setdefault("Expected Cost ($)",           {})[_col] = _s4_exp_cost
            _scen_nums.setdefault("Capacity Cost ($)",           {})[_col] = _s4_cap_cost
            _scen_nums.setdefault("Capacity Margin (%)",         {})[_col] = _s4_cap_margin_pct if _s4_cap_margin_pct is not None else float('nan')
            # Step-3 baseline values for same month (from _exec / _rb_scope)
            # NOTE: FTEs are recomputed from _s4_base_hrs_role / _d_fte_m — the SAME
            # formula the scenario uses (minus Step-4 adjustments). This guarantees
            # baseline ≡ scenario when no Step-4 changes are applied, eliminating
            # rounding-boundary phantom Δs (e.g. 383.91 vs 383.90).
            if _scope == "Overall":
                _b3_fte_a1  = max(0.0, float(_s4_base_hrs_role.get('Accountant I',       [0.0]*7)[_i]) / _d_fte_m)
                _b3_fte_a2  = max(0.0, float(_s4_base_hrs_role.get('Accountant II',      [0.0]*7)[_i]) / _d_fte_m)
                _b3_fte_gn  = max(0.0, float(_s4_base_hrs_role.get('General Accountant', [0.0]*7)[_i]) / _d_fte_m)
                _b3_fte_sr  = max(0.0, float(_s4_base_hrs_role.get('Sr. Accountant',     [0.0]*7)[_i]) / _d_fte_m)
                _b3_fte_tot = _b3_fte_a1 + _b3_fte_a2 + _b3_fte_gn + _b3_fte_sr
                _b3_mrr     = float(_r.get("Total MRR ($)", 0) or 0)
                _base_nums.setdefault("Required Hours (Hrs)",    {})[_col] = float(_r.get("7. Total Required Hours (Final)", 0) or 0)
                _base_nums.setdefault("Required HC (FTEs)",      {})[_col] = _b3_fte_tot
                _base_nums.setdefault("  · Accountant I",        {})[_col] = _b3_fte_a1
                _base_nums.setdefault("  · Accountant II",       {})[_col] = _b3_fte_a2
                _base_nums.setdefault("  · General Accountant",  {})[_col] = _b3_fte_gn
                _base_nums.setdefault("  · Sr. Accountant",      {})[_col] = _b3_fte_sr
                _base_nums.setdefault("MRR ($)",                 {})[_col] = _b3_mrr
                # HC Δ derived from Actual HC minus baseline FTE total (matches scenario's formula)
                _base_hc_tot_b3 = float(_base_hc_tot) if _base_hc_tot is not None else 0.0
                _base_nums.setdefault("HC Δ (Actual − Required)", {})[_col] = round(_base_hc_tot_b3 - _b3_fte_tot, 2)
                # Capacity Cost / Margin using Step-3 Required FTEs × role cost (PERF: cached)
                _b3_cap_cost = (
                    _b3_fte_a1 * _c_a1 +
                    _b3_fte_a2 * _c_a2 +
                    _b3_fte_gn * _c_gn +
                    _b3_fte_sr * _c_sr
                )
                _b3_cap_margin_pct = ((_b3_mrr - _b3_cap_cost) / _b3_mrr * 100) if _b3_mrr else float('nan')
                # Expected Cost / Margin using base Actual HC × role cost (PERF: cached)
                _b3_exp_cost = (
                    float(_base_hc_by_role.get('Accountant I', 0) or 0)       * _c_a1 +
                    float(_base_hc_by_role.get('Accountant II', 0) or 0)      * _c_a2 +
                    float(_base_hc_by_role.get('General Accountant', 0) or 0) * _c_gn +
                    float(_base_hc_by_role.get('Sr. Accountant', 0) or 0)     * _c_sr
                )
                _b3_exp_margin_pct = ((_b3_mrr - _b3_exp_cost) / _b3_mrr * 100) if _b3_mrr else float('nan')
                _base_nums.setdefault("Expected Margin (%)",     {})[_col] = _b3_exp_margin_pct
                _base_nums.setdefault("Expected Cost ($)",       {})[_col] = _b3_exp_cost
                _base_nums.setdefault("Capacity Cost ($)",       {})[_col] = _b3_cap_cost
                _base_nums.setdefault("Capacity Margin (%)",     {})[_col] = _b3_cap_margin_pct
            else:
                _cfin_b3   = f"M{_i+1} ({_ms}) - Final Hours"
                # Baseline FTEs recomputed from _s4_base_hrs_role / _d_fte_m
                # (same formula as scenario → zero phantom Δ when no changes).
                _b3_fte_by_role = {
                    _brl: max(0.0, float(_s4_base_hrs_role.get(_brl, [0.0]*7)[_i]) / _d_fte_m)
                    for _brl in roles_permitidos
                }
                _b3_fte_tot = sum(_b3_fte_by_role.values())
                # Required Hours: mirror scenario's _b_curr exactly.
                # Sr scope → sum of per-role base hours; POD scope → _rb_scope Final Hours sum.
                if _scope_is_sr:
                    _b3_req_hrs = sum(float(_s4_base_hrs_role.get(_rl, [0.0]*7)[_i]) for _rl in roles_permitidos)
                else:
                    _b3_req_hrs = _rb_sum_cache.get(_cfin_b3, 0.0)
                _base_nums.setdefault("Required Hours (Hrs)",    {})[_col] = _b3_req_hrs
                _base_nums.setdefault("Required HC (FTEs)",      {})[_col] = _b3_fte_tot
                for _brl in roles_permitidos:
                    _base_nums.setdefault(f"  · {_brl}", {})[_col] = _b3_fte_by_role[_brl]
                _base_nums.setdefault("HC Δ (Actual − Required)", {})[_col] = float('nan')
                _base_nums.setdefault("MRR ($)",                 {})[_col] = _b_mrr
                # Capacity Cost / Margin using scoped Step-3 Required FTEs × role cost (PERF: cached)
                _b3_cap_cost = (
                    _b3_fte_by_role.get('Accountant I', 0.0)       * _c_a1 +
                    _b3_fte_by_role.get('Accountant II', 0.0)      * _c_a2 +
                    _b3_fte_by_role.get('General Accountant', 0.0) * _c_gn +
                    _b3_fte_by_role.get('Sr. Accountant', 0.0)     * _c_sr
                )
                _b3_cap_margin_pct = ((_b_mrr - _b3_cap_cost) / _b_mrr * 100) if _b_mrr else float('nan')
                # Expected Cost / Margin using base Actual HC × role cost (PERF: cached)
                _b3_exp_cost = (
                    float(_base_hc_by_role.get('Accountant I', 0) or 0)       * _c_a1 +
                    float(_base_hc_by_role.get('Accountant II', 0) or 0)      * _c_a2 +
                    float(_base_hc_by_role.get('General Accountant', 0) or 0) * _c_gn +
                    float(_base_hc_by_role.get('Sr. Accountant', 0) or 0)     * _c_sr
                )
                _b3_exp_margin_pct = ((_b_mrr - _b3_exp_cost) / _b_mrr * 100) if _b_mrr else float('nan')
                _base_nums.setdefault("Expected Margin (%)",     {})[_col] = _b3_exp_margin_pct
                _base_nums.setdefault("Expected Cost ($)",       {})[_col] = _b3_exp_cost
                _base_nums.setdefault("Capacity Cost ($)",       {})[_col] = _b3_cap_cost
                _base_nums.setdefault("Capacity Margin (%)",     {})[_col] = _b3_cap_margin_pct

        if not _months:
            st.info("ℹ️ Run Steps 1–3 first to populate baseline data.")
            return

        _df_scen = pd.DataFrame(_scen_rows, index=_months).T
        _df_scen.index.name = ""

        # ── Collapsible groups (same structure as Capacity Overview) ─────────
        _s4_groups = {
            "━ Required Hours":           ["  Current Customer Hours", "  Shrinkage (Hrs)", "  (+) New Customer Hours", "  (-) Confirmed Churn (Hrs)", "  (-) Automations", "  (+) Manual Adjustments"],
            "━ Required HC (FTEs)":       ["  · Accountant I", "  · Accountant II", "  · General Accountant", "  · General Accountant II", "  · Sr. Accountant"],
            "━ Actual HC (Report)":       ["  · Accountant I (actual)", "  · Accountant II (actual)", "  · General Acc. (actual)", "  · Sr. Accountant (actual)", "  · Managers (actual)"],
            "━ HC Δ (Actual − Required)": ["  · Δ Accountant I", "  · Δ Accountant II", "  · Δ General Accountant", "  · Δ Sr. Accountant"],
            "━ MRR ($)":                  ["  (+) New MRR ($)", "  (-) Churn MRR ($)", "  Revenue / HC ($)"],
            "━ Cost & Margin":            ["  Capacity Cost ($)", "  Capacity Margin ($)", "  Capacity Margin (%)",
                                           "  Expected Cost ($)", "  Expected Margin ($)", "  Expected Margin (%)"],
            "━ Property Count":           ["  Res Properties", "  Comm Properties", "  Client Count", "  Res Doors", "  Comm Doors", "  SQFT (Comm)"],
            "━ Working Days":             ["  Holidays"],
        }
        for _gh in _s4_groups:
            if f"_s4v2_exp_{_gh}" not in st.session_state:
                st.session_state[f"_s4v2_exp_{_gh}"] = False
        _short_s4 = lambda s: s.replace("━ ", "").replace(" (FTEs)", "").replace(" ($)", "").replace(" (Report)", "")
        _ca_c, _ea_c, *_gcols = st.columns([1, 1] + [1] * len(_s4_groups))
        if _ca_c.button("▶ Collapse All", key="_s4v2_ca", use_container_width=True):
            for _gh in _s4_groups: st.session_state[f"_s4v2_exp_{_gh}"] = False
            st.rerun(scope="fragment")
        if _ea_c.button("► Expand All", key="_s4v2_ea", use_container_width=True):
            for _gh in _s4_groups: st.session_state[f"_s4v2_exp_{_gh}"] = True
            st.rerun(scope="fragment")
        for _ci, (_gh, _) in enumerate(_s4_groups.items()):
            _ek  = f"_s4v2_exp_{_gh}"
            _ico = "▼" if st.session_state.get(_ek, False) else "▶"
            if _gcols[_ci].button(f"{_ico} {_short_s4(_gh)}", key=f"_s4v2btn_{_ci}", use_container_width=True):
                st.session_state[_ek] = not st.session_state.get(_ek, False)
                st.rerun(scope="fragment")

        _all_det = {_rr for _drs in _s4_groups.values() for _rr in _drs}
        _vis = []
        for _rr in _df_scen.index:
            if _rr in _all_det:
                for _gh, _drs in _s4_groups.items():
                    if _rr in _drs and st.session_state.get(f"_s4v2_exp_{_gh}", False):
                        _vis.append(_rr); break
            else:
                _vis.append(_rr)
        _h = min(900, len(_vis) * 35 + 42)
        st.dataframe(_df_scen.loc[_vis], use_container_width=True, height=_h)

        # ── Before vs. After Summary ─────────────────────────────────────────
        with st.expander("📊 Before vs. After Summary (Step 3 → Step 4)", expanded=False):
            st.caption(
                "Compares the **Step 3 baseline** (before any Step 4 changes) against the **Step 4 scenario**. "
                "Green Δ = improvement (lower hours/FTEs required or better margin). "
                "Red Δ = higher demand or worse margin."
            )
            if _scen_nums and _base_nums:
                # Build a flat comparison DataFrame:
                # rows = metric, columns = M1 Base / M1 Scen / M1 Δ / M2 Base / ...
                _cmp_rows = {}
                _cmp_months = list(_months)
                # Metrics to display and whether lower delta is better ("lower") or higher ("higher") or neutral ("")
                _cmp_metrics = [
                    ("Required Hours (Hrs)",     "lower",  "{:,.0f}"),
                    ("Required HC (FTEs)",       "lower",  "{:.2f}"),
                    ("  · Accountant I",         "lower",  "{:.2f}"),
                    ("  · Accountant II",        "lower",  "{:.2f}"),
                    ("  · General Accountant",   "lower",  "{:.2f}"),
                    ("  · Sr. Accountant",       "lower",  "{:.2f}"),
                    ("HC Δ (Actual − Required)", "higher", "{:.2f}"),
                    ("MRR ($)",                  "higher", "${:,.0f}"),
                    ("Capacity Cost ($)",        "lower",  "${:,.0f}"),
                    ("Capacity Margin (%)",      "higher", "{:.1f}%"),
                    ("Expected Cost ($)",        "lower",  "${:,.0f}"),
                    ("Expected Margin (%)",      "higher", "{:.1f}%"),
                ]
                def _fmtv(v, fs):
                    if isinstance(v, float) and v != v: return "—"
                    try: return fs.format(v)
                    except Exception: return str(round(v, 2))

                _cmp_cols = []
                for _cm in _cmp_months:
                    _cmp_cols += [f"{_cm} Baseline", f"{_cm} Scenario", f"{_cm} Δ"]

                for _mname, _dir, _fmt_s in _cmp_metrics:
                    _row_vals = []
                    for _cm in _cmp_months:
                        _bv = _base_nums.get(_mname, {}).get(_cm, float('nan'))
                        _sv = _scen_nums.get(_mname, {}).get(_cm, float('nan'))
                        _dv = (_sv - _bv) if (not (isinstance(_bv, float) and _bv != _bv) and
                                               not (isinstance(_sv, float) and _sv != _sv)) else float('nan')
                        _row_vals += [_fmtv(_bv, _fmt_s), _fmtv(_sv, _fmt_s), _fmtv(_dv, _fmt_s)]
                    _cmp_rows[_mname] = _row_vals

                _df_cmp = pd.DataFrame(_cmp_rows, index=_cmp_cols).T
                _df_cmp.index.name = "Metric"

                def _highlight_delta(row):
                    styles = [""] * len(row)
                    # Find which columns are "Δ" columns (every 3rd starting at index 2)
                    for _ci, _cv in enumerate(row):
                        if _ci % 3 == 2:  # Δ column
                            _metric = row.name
                            _dir = next((_d for _mn, _d, _ in _cmp_metrics if _mn == _metric), "")
                            try:
                                _num = float(str(_cv).replace("$", "").replace(",", "").replace("%", ""))
                                if _dir == "lower":
                                    styles[_ci] = "color: green; font-weight: bold" if _num < -0.001 else (
                                        "color: red; font-weight: bold" if _num > 0.001 else "color: gray")
                                elif _dir == "higher":
                                    styles[_ci] = "color: green; font-weight: bold" if _num > 0.001 else (
                                        "color: red; font-weight: bold" if _num < -0.001 else "color: gray")
                            except Exception:
                                pass
                    return styles

                _cmp_h = len(_cmp_metrics) * 35 + 38
                st.dataframe(
                    _df_cmp.style.apply(_highlight_delta, axis=1),
                    use_container_width=True,
                    height=_cmp_h,
                )
            else:
                st.info("Run the scenario to see the Before vs. After comparison.")

        # Persist _df_scen so the separate inputs fragment can use it for downloads
        st.session_state['_s4v2_df_scen'] = _df_scen

        # NOTE: editors (HC / MRR / Hours / Automations / Downloads) are rendered
        # by _s4v2_inputs_frag() below — separated so value-typing never reruns
        # this heavy display fragment.

    # ── END of _s4v2_fragment ────────────────────────────────────────────────────

    # ===========================================================================
    # INPUTS FRAGMENT — editors only; Confirmed checkbox triggers display update
    # ===========================================================================
    @st.fragment
    def _s4v2_inputs_frag():
        # ── Snapshot Confirmed state from PREVIOUS run ───────────────────────────
        # We only trigger a full-page rerun (which refreshes the display fragment)
        # when a Confirmed checkbox changes, NOT when a numeric value is typed.
        def _conf_snap():
            try:
                return hash((
                    tuple(st.session_state.s4v2_hc_adj_df.get("Confirmed",     pd.Series()).tolist()),
                    tuple(st.session_state.s4v2_mrr_adj_df.get("Confirmed",    pd.Series()).tolist()),
                    tuple(st.session_state.s4v2_hrs_role_df.get("Confirmed",   pd.Series()).tolist()),
                    tuple(st.session_state.s4v2_auto_df.get("Confirmed",       pd.Series()).tolist())
                        if not st.session_state.s4v2_auto_df.empty else (),
                    tuple(st.session_state.s4v2_hist_df.get("Confirmed",       pd.Series()).tolist())
                        if not st.session_state.s4v2_hist_df.empty else (),
                    tuple(st.session_state.s4v2_red_df.get("Confirmed",        pd.Series()).tolist())
                        if not st.session_state.s4v2_red_df.empty else (),
                    tuple(st.session_state.s4v2_doorcount_df.get("Confirmed",  pd.Series()).tolist())
                        if not st.session_state.s4v2_doorcount_df.empty else (),
                ))
            except Exception:
                return None

        _conf_before = st.session_state.get('_s4_conf_snap')

        with st.expander("👥 HC · MRR · Hours Adjustments", expanded=False):
            # ── HC Adjustment inputs ─────────────────────────────────────────────
            st.markdown("#### 👥 HC Adjustments — Actual Headcount")
            st.caption(
                "Enter FTEs to **ramp up ↑** or **ramp down ↓** per role. "
                "A value entered in any month forward-fills to all later months. "
                "Changes update the table above in real time."
            )
            st.caption("☑️ Check **Confirmed** on a row to include it in the scenario calculation. Unconfirmed rows are ignored.")
            _hc_cc = {
                "Confirmed":  st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows affect the scenario"),
                "Direction": st.column_config.TextColumn("Direction", disabled=True, width="small"),
                "Role":      st.column_config.TextColumn("Role",      disabled=True, width="medium"),
                **{_mc: st.column_config.NumberColumn(f"M{_mc[1:]}", default=0.0, format="%.2f", min_value=0.0) for _mc in _s4v2_mc},
            }
            st.session_state.s4v2_hc_adj_df = st.data_editor(
                st.session_state.s4v2_hc_adj_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="s4v2_hc_ed",
                column_config=_hc_cc,
            )
            _hc_conf = st.session_state.s4v2_hc_adj_df["Confirmed"].eq(True)
            _hc_num = st.session_state.s4v2_hc_adj_df.loc[_hc_conf, _s4v2_mc].apply(pd.to_numeric, errors='coerce').fillna(0.0) if _hc_conf.any() else pd.DataFrame(columns=_s4v2_mc)
            _hc_ff  = _hc_num.replace(0.0, np.nan).ffill(axis=1).fillna(0.0)
            if not _hc_num.equals(_hc_ff):
                st.session_state.s4v2_hc_adj_df.loc[_hc_conf, _s4v2_mc] = _hc_ff.values
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    st.rerun()

            # ── MRR Adjustment inputs ────────────────────────────────────────────
            st.markdown("#### 💰 MRR Adjustments")
            st.caption(
                "Enter **New MRR ⊕** to add or **Churn MRR ⊖** to subtract each month. "
                "A value entered in any month forward-fills to all later months."
            )
            st.caption("☑️ Check **Confirmed** on a row to include it in the scenario calculation. Unconfirmed rows are ignored.")
            _mrr_cc = {
                "Confirmed":  st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows affect the scenario"),
                "Adjustment": st.column_config.TextColumn("Adjustment", disabled=True, width="medium"),
                **{_mc: st.column_config.NumberColumn(f"M{_mc[1:]}", default=0.0, format="$%.0f", min_value=0.0) for _mc in _s4v2_mc},
            }
            st.session_state.s4v2_mrr_adj_df = st.data_editor(
                st.session_state.s4v2_mrr_adj_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="s4v2_mrr_ed",
                column_config=_mrr_cc,
            )
            _mrr_conf = st.session_state.s4v2_mrr_adj_df["Confirmed"].eq(True)
            _mrr_num = st.session_state.s4v2_mrr_adj_df.loc[_mrr_conf, _s4v2_mc].apply(pd.to_numeric, errors='coerce').fillna(0.0) if _mrr_conf.any() else pd.DataFrame(columns=_s4v2_mc)
            _mrr_ff  = _mrr_num.replace(0.0, np.nan).ffill(axis=1).fillna(0.0)
            if not _mrr_num.equals(_mrr_ff):
                st.session_state.s4v2_mrr_adj_df.loc[_mrr_conf, _s4v2_mc] = _mrr_ff.values
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    st.rerun()

            # ── Required Hours adjustments per Role ──────────────────────────────
            st.markdown("#### ⏱️ Required Hours Adjustments per Role")
            st.caption(
                "Enter **productive hours** to add (+) or reduce (−) per role per month. "
                "Shrinkage is applied automatically — productive hours × (2 − utilization + absenteeism + attrition) — "
                "then converted to FTEs via working-day hours. Values forward-fill to later months."
            )
            st.caption("☑️ Check **Confirmed** on a row to include it in the scenario calculation. Unconfirmed rows are ignored.")
            _hrs_role_cc = {
                "Confirmed": st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows affect the scenario"),
                "Role": st.column_config.TextColumn("Role", disabled=True, width="medium"),
                **{_mc: st.column_config.NumberColumn(f"M{_mc[1:]}", default=0.0, format="%.0f") for _mc in _s4v2_mc},
            }
            st.session_state.s4v2_hrs_role_df = st.data_editor(
                st.session_state.s4v2_hrs_role_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="s4v2_hrs_ed",
                column_config=_hrs_role_cc,
            )
            _hrs_conf = st.session_state.s4v2_hrs_role_df["Confirmed"].eq(True)
            _hrs_num = st.session_state.s4v2_hrs_role_df.loc[_hrs_conf, _s4v2_mc].apply(pd.to_numeric, errors='coerce').fillna(0.0) if _hrs_conf.any() else pd.DataFrame(columns=_s4v2_mc)
            _hrs_ff  = _hrs_num.replace(0.0, np.nan).ffill(axis=1).fillna(0.0)
            if not _hrs_num.equals(_hrs_ff):
                st.session_state.s4v2_hrs_role_df.loc[_hrs_conf, _s4v2_mc] = _hrs_ff.values
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    st.rerun()

        # ── Scenario Automation (full replica of Step 2 Automations tab) ────
        with st.expander("⚙️ Scenario Automations", expanded=False):
            st.markdown(
                "**Choose Client, Task, and the metric(s) this automation reduces (%).** "
                "Use the **Affects** dropdown to select which factors are impacted. "
                "Values are applied from the pre-automation base (independent of Step 2). "
                "Cumulative roll-over: each month's % cannot be less than the previous month."
            )
            _s4a_pods_opts = ["", "All"] + (lista_pods or st.session_state.get('_lista_pods', []))
            _s4a_pms_opts  = _get_pms_opts(include_all=True)
            _s4a_cli_opts  = lista_clientes
            _s4a_tsk_opts  = lista_tareas

            # ── Template download ─────────────────────────────────────────────
            _s4a_tmpl = pd.DataFrame([
                {"Initiative Name": "AP Automation", "Client": "All",
                 "Task (Type - Subtype)": "AP - Invoice Processing",
                 "Affects": "Vol Proc + Vol Rev",
                 "M1 (%)": 10, "M2 (%)": 15, "M3 (%)": 20,
                 "M4 (%)": 20, "M5 (%)": 20, "M6 (%)": 20, "M7 (%)": 20},
                {"Initiative Name": "AI Coding", "Client": "Acme Corp",
                 "Task (Type - Subtype)": "All",
                 "Affects": "AHT Proc",
                 "M1 (%)": 5, "M2 (%)": 5, "M3 (%)": 10,
                 "M4 (%)": 10, "M5 (%)": 10, "M6 (%)": 10, "M7 (%)": 10},
            ])
            _s4a_tmpl_buf = BytesIO()
            _s4a_tmpl.to_excel(_s4a_tmpl_buf, index=False)
            _s4a_dl_col, _s4a_ul_col = st.columns([1, 1])
            with _s4a_dl_col:
                st.download_button(
                    "📄 Download Automations Template",
                    _s4a_tmpl_buf.getvalue(),
                    file_name="S4_Automations_Template.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_s4a_tmpl",
                )
            with _s4a_ul_col:
                _s4a_upload = st.file_uploader(
                    "📂 Load automations from Excel (optional)",
                    type=["xlsx", "xls"],
                    key="s4a_file_load",
                    label_visibility="collapsed",
                )
                st.caption("📂 Load automations from Excel (optional)")
                if _s4a_upload:
                    try:
                        _s4a_loaded = pd.read_excel(_s4a_upload)
                        _s4a_need_cols = [
                            "Initiative Name", "POD", "PMS", "Client",
                            "Task (Type - Subtype)", "Affects",
                            "M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)",
                        ]
                        for _s4nc in _s4a_need_cols:
                            if _s4nc not in _s4a_loaded.columns:
                                _s4a_loaded[_s4nc] = None
                        _s4a_loaded = _s4a_loaded[_s4a_need_cols].copy()
                        # Normalise % columns
                        for _s4pc in ["M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"]:
                            _s4a_loaded[_s4pc] = pd.to_numeric(_s4a_loaded[_s4pc], errors='coerce').fillna(0.0)
                        # All uploaded rows confirmed by default
                        _s4a_loaded.insert(0, "Confirmed", True)
                        st.session_state.s4v2_auto_df = _s4a_loaded
                        st.success(f"✅ Loaded {len(_s4a_loaded)} automation row(s) — all marked Confirmed.")
                    except Exception as _s4ae:
                        st.error(f"❌ Could not load file: {_s4ae}")

            # ── Ensure required columns exist ─────────────────────────────────
            for _s4col, _s4pos, _s4def in [
                ("Confirmed",      0, True),
                ("POD",            2, ""),
                ("PMS",            3, ""),
            ]:
                if _s4col not in st.session_state.s4v2_auto_df.columns:
                    st.session_state.s4v2_auto_df.insert(_s4pos, _s4col, _s4def)

            st.caption("☑️ Check **Confirmed** to include a row. Leave **POD / PMS / Client / Task** blank or 'All' to apply broadly.")
            st.session_state.s4v2_auto_df = st.data_editor(
                st.session_state.s4v2_auto_df,
                num_rows="dynamic",
                use_container_width=True,
                key="s4v2_auto_ed",
                column_config={
                    "Confirmed":             st.column_config.CheckboxColumn("✅", default=True, help="Only confirmed rows are applied"),
                    "Initiative Name":       st.column_config.TextColumn("Initiative Name"),
                    "POD":                   st.column_config.SelectboxColumn("POD",    options=_s4a_pods_opts, default=""),
                    "PMS":                   st.column_config.SelectboxColumn("PMS",    options=_s4a_pms_opts,  default=""),
                    "Client":                st.column_config.SelectboxColumn("Client", options=_s4a_cli_opts,  default="All"),
                    "Task (Type - Subtype)": st.column_config.SelectboxColumn("Task",   options=_s4a_tsk_opts,  default="All"),
                    "Affects":               st.column_config.SelectboxColumn("Affects", options=AFFECTS_OPTIONS, default="All (Vol + AHT)",
                        help="Vol Proc = Processing Volume | Vol Rev = Review Volume | AHT Proc = Processing Handle Time | AHT Rev = Review Handle Time"),
                    "M1 (%)": st.column_config.NumberColumn("M1 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M2 (%)": st.column_config.NumberColumn("M2 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M3 (%)": st.column_config.NumberColumn("M3 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M4 (%)": st.column_config.NumberColumn("M4 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M5 (%)": st.column_config.NumberColumn("M5 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M6 (%)": st.column_config.NumberColumn("M6 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                    "M7 (%)": st.column_config.NumberColumn("M7 (%)", min_value=0.0, max_value=100.0, default=0.0, format="%.1f%%"),
                },
            )
            # Enforce cumulative roll-over (same as Step 2)
            _s4a_pct_cols = ["M1 (%)", "M2 (%)", "M3 (%)", "M4 (%)", "M5 (%)", "M6 (%)", "M7 (%)"]
            if not st.session_state.s4v2_auto_df.empty:
                _s4a_exist = [c for c in _s4a_pct_cols if c in st.session_state.s4v2_auto_df.columns]
                if _s4a_exist:
                    _s4a_before = st.session_state.s4v2_auto_df[_s4a_exist].apply(pd.to_numeric, errors='coerce').fillna(0.0)
                    _s4a_after  = _s4a_before.cummax(axis=1)
                    if not _s4a_before.equals(_s4a_after):
                        st.session_state.s4v2_auto_df[_s4a_exist] = _s4a_after
                        try:
                            st.rerun(scope="fragment")
                        except Exception:
                            st.rerun()

        # ── Add Hours (Scenario) ─────────────────────────────────────────────
        with st.expander("➕ Add Hours (Scenario)", expanded=False):
            st.markdown("**Extra hours to add per client/role per month (e.g. onboarding, historical accounting, new clients).** Include the POD for new clients not yet in the cascade.")
            _s4h_pods_opts = [""] + (lista_pods or st.session_state.get('_lista_pods', []))
            _s4h_cli_opts  = [""] + lista_clientes
            _s4h_rol_opts  = roles_permitidos

            # Template download
            _s4h_tmpl = pd.DataFrame([
                {"POD": "POD A", "Client": "Acme Corp", "Required Role": "Accountant I",
                 "M1 (Hrs)": 20, "M2 (Hrs)": 20, "M3 (Hrs)": 20,
                 "M4 (Hrs)": 0,  "M5 (Hrs)": 0,  "M6 (Hrs)": 0,  "M7 (Hrs)": 0},
            ])
            _s4h_buf = BytesIO()
            _s4h_tmpl.to_excel(_s4h_buf, index=False)
            _s4h_dl_col, _s4h_ul_col = st.columns([1, 1])
            with _s4h_dl_col:
                st.download_button("📄 Download Add Hours Template", _s4h_buf.getvalue(),
                                   file_name="S4_AddHours_Template.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="dl_s4h_tmpl")
            with _s4h_ul_col:
                _s4h_upload = st.file_uploader("📂 Upload Add Hours file", type=["xlsx"],
                                               key="fu_s4h_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Add Hours file (.xlsx)")
                if _s4h_upload is not None:
                    try:
                        _s4h_up_df = pd.read_excel(_s4h_upload)
                        if 'Role' in _s4h_up_df.columns and 'Required Role' not in _s4h_up_df.columns:
                            _s4h_up_df = _s4h_up_df.rename(columns={'Role': 'Required Role'})
                        _s4h_expected = ['Confirmed', 'POD', 'Client', 'Required Role',
                                         'M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']
                        for _s4hc in _s4h_expected:
                            if _s4hc not in _s4h_up_df.columns:
                                _s4h_up_df[_s4hc] = True if _s4hc == 'Confirmed' else (0.0 if '(Hrs)' in _s4hc else '')
                        _s4h_up_df = _s4h_up_df[_s4h_expected]
                        _s4h_up_df['Confirmed'] = True
                        for _s4hc in ['M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']:
                            _s4h_up_df[_s4hc] = pd.to_numeric(_s4h_up_df[_s4hc], errors='coerce').fillna(0.0)
                        st.session_state.s4v2_hist_df = _s4h_up_df
                        st.success(f"✅ Loaded {len(_s4h_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _s4he:
                        st.error(f"❌ Could not load file: {_s4he}")

            if "Confirmed" not in st.session_state.s4v2_hist_df.columns:
                st.session_state.s4v2_hist_df.insert(0, "Confirmed", False)
            if "POD" not in st.session_state.s4v2_hist_df.columns:
                st.session_state.s4v2_hist_df.insert(1, "POD", "")
            st.caption("☑️ **Confirmed** rows are applied in the scenario. All uploaded rows are confirmed by default.")
            st.session_state.s4v2_hist_df = st.data_editor(
                st.session_state.s4v2_hist_df,
                num_rows="dynamic",
                use_container_width=True,
                key="s4v2_hist_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=True, help="Only confirmed rows are applied"),
                    "POD": st.column_config.SelectboxColumn("POD", options=_s4h_pods_opts, default="", help="Required for new clients"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_s4h_cli_opts, required=True),
                    "Required Role": st.column_config.SelectboxColumn("Required Role", options=_s4h_rol_opts, required=True),
                    "M1 (Hrs)": st.column_config.NumberColumn("M1 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M2 (Hrs)": st.column_config.NumberColumn("M2 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M3 (Hrs)": st.column_config.NumberColumn("M3 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M4 (Hrs)": st.column_config.NumberColumn("M4 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M5 (Hrs)": st.column_config.NumberColumn("M5 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M6 (Hrs)": st.column_config.NumberColumn("M6 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M7 (Hrs)": st.column_config.NumberColumn("M7 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                }
            )

        # ── Reduce Hours (Scenario) ──────────────────────────────────────────
        with st.expander("➖ Reduce Hours (Scenario)", expanded=False):
            st.markdown(
                "**Manual hours to subtract from the scenario.** Targeting is hierarchical:\n\n"
                "- **POD only** → prorates across all clients & roles in that POD\n"
                "- **POD + Role** → prorates across all clients in that POD for that role\n"
                "- **POD + Client + Role** → applies to that exact combination\n"
                "- **Client + Role** → applies to that client/role (no POD filter)"
            )
            _s4r_pods_opts = [""] + (lista_pods or st.session_state.get('_lista_pods', []))
            _s4r_cli_opts  = [""] + lista_clientes

            # Template download
            _s4r_tmpl = pd.DataFrame([
                {"Confirmed": True, "POD": "POD A", "Client": "", "Required Role": "",
                 "M1 (Hrs)": 10, "M2 (Hrs)": 10, "M3 (Hrs)": 0, "M4 (Hrs)": 0, "M5 (Hrs)": 0, "M6 (Hrs)": 0, "M7 (Hrs)": 0},
                {"Confirmed": True, "POD": "", "Client": "Acme Corp", "Required Role": "Accountant I",
                 "M1 (Hrs)": 8, "M2 (Hrs)": 0, "M3 (Hrs)": 0, "M4 (Hrs)": 0, "M5 (Hrs)": 0, "M6 (Hrs)": 0, "M7 (Hrs)": 0},
            ])
            _s4r_buf = BytesIO()
            _s4r_tmpl.to_excel(_s4r_buf, index=False)
            _s4r_dl_col, _s4r_ul_col = st.columns([1, 1])
            with _s4r_dl_col:
                st.download_button("📄 Download Reduce Hours Template", _s4r_buf.getvalue(),
                                   file_name="S4_ReduceHours_Template.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="dl_s4r_tmpl")
            with _s4r_ul_col:
                _s4r_upload = st.file_uploader("📂 Upload Reduce Hours file", type=["xlsx"],
                                               key="fu_s4r_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Reduce Hours file (.xlsx)")
                if _s4r_upload is not None:
                    try:
                        _s4r_up_df = pd.read_excel(_s4r_upload)
                        if 'Role' in _s4r_up_df.columns and 'Required Role' not in _s4r_up_df.columns:
                            _s4r_up_df = _s4r_up_df.rename(columns={'Role': 'Required Role'})
                        _s4r_expected = ['Confirmed', 'POD', 'Client', 'Required Role',
                                         'M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']
                        for _s4rc in _s4r_expected:
                            if _s4rc not in _s4r_up_df.columns:
                                _s4r_up_df[_s4rc] = True if _s4rc == 'Confirmed' else (0.0 if '(Hrs)' in _s4rc else '')
                        _s4r_up_df = _s4r_up_df[_s4r_expected]
                        _s4r_up_df['Confirmed'] = True
                        for _s4rc in ['M1 (Hrs)', 'M2 (Hrs)', 'M3 (Hrs)', 'M4 (Hrs)', 'M5 (Hrs)', 'M6 (Hrs)', 'M7 (Hrs)']:
                            _s4r_up_df[_s4rc] = pd.to_numeric(_s4r_up_df[_s4rc], errors='coerce').fillna(0.0)
                        st.session_state.s4v2_red_df = _s4r_up_df
                        st.success(f"✅ Loaded {len(_s4r_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _s4re:
                        st.error(f"❌ Could not load file: {_s4re}")

            if "Confirmed" not in st.session_state.s4v2_red_df.columns:
                st.session_state.s4v2_red_df.insert(0, "Confirmed", False)
            if "POD" not in st.session_state.s4v2_red_df.columns:
                st.session_state.s4v2_red_df.insert(1, "POD", "")
            st.caption("☑️ Check **Confirmed** on each row to include it in the scenario. Unconfirmed rows are ignored.")
            st.session_state.s4v2_red_df = st.data_editor(
                st.session_state.s4v2_red_df,
                num_rows="dynamic",
                use_container_width=True,
                key="s4v2_red_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=False, help="Only confirmed rows are applied"),
                    "POD": st.column_config.SelectboxColumn("POD", options=_s4r_pods_opts, default="", help="Leave blank to target by Client only"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_s4r_cli_opts, default="", help="Leave blank to target entire POD"),
                    "Required Role": st.column_config.SelectboxColumn("Role", options=[""] + roles_permitidos, default="", help="Leave blank to prorate across all roles"),
                    "M1 (Hrs)": st.column_config.NumberColumn("M1 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M2 (Hrs)": st.column_config.NumberColumn("M2 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M3 (Hrs)": st.column_config.NumberColumn("M3 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M4 (Hrs)": st.column_config.NumberColumn("M4 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M5 (Hrs)": st.column_config.NumberColumn("M5 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M6 (Hrs)": st.column_config.NumberColumn("M6 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                    "M7 (Hrs)": st.column_config.NumberColumn("M7 (Hrs)", min_value=0.0, default=0.0, format="%.1f"),
                }
            )

        # ── Door Count Variation (Scenario) ─────────────────────────────────
        with st.expander("🚪 Door Count Variation (Scenario)", expanded=False):
            st.markdown(
                "**Door / property count variation per client.** "
                "Applies a percentage change to that client's capacity hours for the selected months — "
                "positive % = increase (more doors), negative % = decrease. "
                "Only ✅ Confirmed rows are applied in the scenario."
            )
            _s4dc_cli_opts  = [""] + lista_clientes
            _s4dc_pods_opts = [""] + (lista_pods or st.session_state.get('_lista_pods', []))

            # Template download
            _s4dc_tmpl = pd.DataFrame([
                {"Client": "Acme Corp", "POD": "POD A",
                 "M1 (%)": 5.0, "M2 (%)": 5.0, "M3 (%)": 0.0,
                 "M4 (%)": 0.0, "M5 (%)": 0.0, "M6 (%)": 0.0, "M7 (%)": 0.0},
                {"Client": "Beta LLC",  "POD": "",
                 "M1 (%)": -10.0, "M2 (%)": -10.0, "M3 (%)": 0.0,
                 "M4 (%)": 0.0,  "M5 (%)": 0.0,    "M6 (%)": 0.0, "M7 (%)": 0.0},
            ])
            _s4dc_buf = BytesIO()
            _s4dc_tmpl.to_excel(_s4dc_buf, index=False)
            _s4dc_dl_col, _s4dc_ul_col = st.columns([1, 1])
            with _s4dc_dl_col:
                st.download_button(
                    "📄 Download Door Count Template", _s4dc_buf.getvalue(),
                    file_name="S4_DoorCount_Template.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_s4dc_tmpl",
                )
            with _s4dc_ul_col:
                _s4dc_upload = st.file_uploader("📂 Upload Door Count file", type=["xlsx"],
                                                key="fu_s4dc_tmpl", label_visibility="collapsed")
                st.caption("📂 Upload Door Count file (.xlsx)")
                if _s4dc_upload is not None:
                    try:
                        _s4dc_up_df = pd.read_excel(_s4dc_upload)
                        _s4dc_expected = ['Confirmed', 'Client', 'POD'] + meses_pct_cols
                        for _s4dcc in _s4dc_expected:
                            if _s4dcc not in _s4dc_up_df.columns:
                                _s4dc_up_df[_s4dcc] = True if _s4dcc == 'Confirmed' else (0.0 if '(%)' in _s4dcc else '')
                        _s4dc_up_df = _s4dc_up_df[_s4dc_expected]
                        _s4dc_up_df['Confirmed'] = True
                        for _s4dcc in meses_pct_cols:
                            _s4dc_up_df[_s4dcc] = pd.to_numeric(_s4dc_up_df[_s4dcc], errors='coerce').fillna(0.0)
                        st.session_state.s4v2_doorcount_df = _s4dc_up_df
                        st.success(f"✅ Loaded {len(_s4dc_up_df)} row(s) — all marked Confirmed.")
                    except Exception as _s4dce:
                        st.error(f"❌ Could not load file: {_s4dce}")

            if "Confirmed" not in st.session_state.s4v2_doorcount_df.columns:
                st.session_state.s4v2_doorcount_df.insert(0, "Confirmed", True)
            if "POD" not in st.session_state.s4v2_doorcount_df.columns:
                st.session_state.s4v2_doorcount_df.insert(2, "POD", "")

            st.caption("☑️ **Confirmed** rows are applied in the scenario. Positive % = hours increase, negative % = decrease.")
            st.session_state.s4v2_doorcount_df = st.data_editor(
                st.session_state.s4v2_doorcount_df,
                num_rows="dynamic",
                use_container_width=True,
                key="s4v2_dc_ed",
                column_config={
                    "Confirmed": st.column_config.CheckboxColumn("✅", default=True, help="Only confirmed rows are applied"),
                    "Client": st.column_config.SelectboxColumn("Client", options=_s4dc_cli_opts, required=True),
                    "POD": st.column_config.SelectboxColumn("POD", options=_s4dc_pods_opts, default=""),
                    "M1 (%)": st.column_config.NumberColumn("M1 (%)", format="%.1f%%", help="% change for month 1"),
                    "M2 (%)": st.column_config.NumberColumn("M2 (%)", format="%.1f%%"),
                    "M3 (%)": st.column_config.NumberColumn("M3 (%)", format="%.1f%%"),
                    "M4 (%)": st.column_config.NumberColumn("M4 (%)", format="%.1f%%"),
                    "M5 (%)": st.column_config.NumberColumn("M5 (%)", format="%.1f%%"),
                    "M6 (%)": st.column_config.NumberColumn("M6 (%)", format="%.1f%%"),
                    "M7 (%)": st.column_config.NumberColumn("M7 (%)", format="%.1f%%"),
                },
            )

        # ── Confirmed-change detection ───────────────────────────────────────
        # Compare Confirmed state after all editors have rendered.
        # If only numeric values changed → scope="fragment" rerun (fast, display untouched).
        # If any Confirmed checkbox changed → full rerun so display fragment updates.
        _conf_after = _conf_snap()
        st.session_state['_s4_conf_snap'] = _conf_after
        if _conf_before is not None and _conf_after != _conf_before:
            st.rerun()   # full page → display fragment also recalculates

        # ── Downloads ────────────────────────────────────────────────────────
        with st.expander("💾 Downloads & Save / Load Scenario", expanded=False):
            _dl_c1, _dl_c2 = st.columns(2)

            # Scenario-only download (with detailed sheets)
            _dl_buf = BytesIO()
            _fd_s4  = st.session_state.get('final_dashboards', {})
            # Use the latest _df_scen produced by the display fragment
            _df_scen = st.session_state.get('_s4v2_df_scen', pd.DataFrame())
            with pd.ExcelWriter(_dl_buf, engine='openpyxl') as _xw:
                # Scenario waterfall summary
                _df_scen.to_excel(_xw, sheet_name='Scenario')
                # Capacity Overview — Waterfall (from Step 3)
                _wf_s4 = st.session_state.get('_wf_overall_export', pd.DataFrame())
                if not _wf_s4.empty:
                    _wf_s4.to_excel(_xw, sheet_name='Capacity_Overview')
                # Detailed level — Step 3 underlying data
                if not _fd_s4.get('cliente', pd.DataFrame()).empty:
                    _insert_rid_after_client(_fd_s4['cliente']).to_excel(_xw, sheet_name='Client_Role_Detail', index=False)
                if not _fd_s4.get('baseline', pd.DataFrame()).empty:
                    _insert_rid_after_client(_fd_s4['baseline']).to_excel(_xw, sheet_name='Baseline_Audit', index=False)
                _df_resbase_s4 = st.session_state.get('calc_data', {}).get('df_resumen_base', pd.DataFrame())
                if not _df_resbase_s4.empty:
                    _df_resbase_s4.to_excel(_xw, sheet_name='Base_Hours_by_Role', index=False)
                # Sr. Ratios (always from session state — populated by primary export builder)
                _sr_rat_dl = st.session_state.get('_s3_sr_ratios_df', pd.DataFrame())
                if not _sr_rat_dl.empty:
                    _sr_rat_dl.to_excel(_xw, sheet_name='Sr_Ratios', index=False)
                # Client FTEs by Month
                _cli_fte_s4 = _fd_s4.get('cliente', pd.DataFrame())
                if not _cli_fte_s4.empty:
                    _fte_id_s4  = [c for c in ['POD', 'Sr. Accountant', 'Client'] if c in _cli_fte_s4.columns]
                    _fte_mc_s4  = [c for c in _cli_fte_s4.columns if '- Final FTEs' in c]
                    _fte_hc_s4  = [c for c in _cli_fte_s4.columns if '- Final Hours' in c]
                    if _fte_id_s4 and _fte_mc_s4:
                        _cfte_s4 = (_cli_fte_s4[_fte_id_s4 + _fte_mc_s4 + _fte_hc_s4]
                                    .groupby(_fte_id_s4, as_index=False)[_fte_mc_s4 + _fte_hc_s4].sum()
                                    .sort_values(_fte_id_s4).reset_index(drop=True))
                        _cmap_s4 = st.session_state.get('client_master_map', pd.DataFrame())
                        _mrr_s4  = {}
                        if not _cmap_s4.empty and 'client_name' in _cmap_s4.columns and 'mrr' in _cmap_s4.columns:
                            _mrr_s4 = dict(zip(_cmap_s4['client_name'].astype(str).str.lower().str.strip(), pd.to_numeric(_cmap_s4['mrr'], errors='coerce').fillna(0.0)))
                        if 'Client' in _cfte_s4.columns:
                            _cfte_s4.insert(_cfte_s4.columns.get_loc('Client') + 1, 'MRR ($)', _cfte_s4['Client'].astype(str).str.lower().str.strip().map(_mrr_s4).fillna(0.0))
                        _cfte_s4.rename(columns={c: c.replace('- Final FTEs', 'FTEs').replace('- Final Hours', 'Hrs') for c in _fte_mc_s4 + _fte_hc_s4}, inplace=True)
                        _cfte_s4.to_excel(_xw, sheet_name='Client_FTEs_by_Month', index=False)
                # MRR Forecast projection (Step 3) — dedicated clean sheet
                _proj_scen_df = _build_proj_export_df(st.session_state.get('_projection_data', {}))
                if not _proj_scen_df.empty:
                    _proj_scen_df.to_excel(_xw, sheet_name='MRR_Forecast', index=False)
                # MRR Growth % settings (Step 2)
                _mrr_grow_scen = st.session_state.get('s2_mrr_growth_df', pd.DataFrame())
                if not _mrr_grow_scen.empty:
                    _mrr_grow_scen.to_excel(_xw, sheet_name='MRR_Growth_Settings', index=False)
                # Scenario inputs
                st.session_state.s4v2_hc_adj_df.to_excel(_xw, sheet_name='HC_Adjustments', index=False)
                st.session_state.s4v2_mrr_adj_df.to_excel(_xw, sheet_name='MRR_Adjustments', index=False)
                st.session_state.s4v2_hrs_role_df.to_excel(_xw, sheet_name='Hours_Adjustments', index=False)
                st.session_state.s4v2_auto_df.to_excel(_xw, sheet_name='Auto_Savings', index=False)
                st.session_state.s4v2_hist_df.to_excel(_xw, sheet_name='Add_Hours', index=False)
                st.session_state.s4v2_red_df.to_excel(_xw, sheet_name='Reduce_Hours', index=False)
                st.session_state.s4v2_doorcount_df.to_excel(_xw, sheet_name='DoorCount_Variation', index=False)
            _dl_c1.download_button(
                "📥 Download Scenario",
                _dl_buf.getvalue(),
                file_name=f"Step4_Scenario_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="s4v2_dl",
                use_container_width=True,
            )

            # Download ALL — Steps 2 + 3 + 4 in one file (all tabs, full detail)
            _dl_all_buf = BytesIO()
            with pd.ExcelWriter(_dl_all_buf, engine='openpyxl') as _xw_all:
                _fd_all = st.session_state.get('final_dashboards', {})
                # ── Step 3: all tabs ──────────────────────────────────────────
                # Tab: Capacity Overview — Waterfall (transposed view)
                _wf_all = st.session_state.get('_wf_overall_export', pd.DataFrame())
                if not _wf_all.empty:
                    _wf_all.to_excel(_xw_all, sheet_name='3_Capacity_Overview')
                # Tab: General Waterfall Summary (raw month rows)
                if not _fd_all.get('general', pd.DataFrame()).empty:
                    _fd_all['general'].to_excel(_xw_all, sheet_name='3_General_Summary', index=False)
                # Tab: Summary by POD
                if not _fd_all.get('pod', pd.DataFrame()).empty:
                    _fd_all['pod'].to_excel(_xw_all, sheet_name='3_Summary_by_POD', index=False)
                # Tab: POD x Sr. Accountant — aggregated by POD + Sr. (no Client column)
                if not _fd_all.get('cliente', pd.DataFrame()).empty:
                    _pod_sr_all = _fd_all['cliente'].copy()
                    _psr_grp_all = [c for c in ['POD', 'Sr. Accountant', 'Required Role'] if c in _pod_sr_all.columns]
                    _psr_num_all = [c for c in _pod_sr_all.columns if c not in _psr_grp_all and c != 'Client']
                    if _psr_grp_all:
                        _pod_sr_all = _pod_sr_all.groupby(_psr_grp_all, as_index=False)[_psr_num_all].sum()
                        _pod_sr_all = _pod_sr_all.sort_values(_psr_grp_all)
                    _pod_sr_all.to_excel(_xw_all, sheet_name='3_POD_x_SrAccountant', index=False)
                # Tab: Client & Role Summary — full detail
                if not _fd_all.get('cliente', pd.DataFrame()).empty:
                    _insert_rid_after_client(_fd_all['cliente']).to_excel(_xw_all, sheet_name='3_Client_Role_Detail', index=False)
                # Tab: Baseline Audit — most detailed level (drop internal email cols)
                if not _fd_all.get('baseline', pd.DataFrame()).empty:
                    _bl_all = _fd_all['baseline'].copy()
                    _bl_all = _bl_all[[c for c in _bl_all.columns if c not in {'Processor Email', 'Reviewer Email'}]]
                    _insert_rid_after_client(_bl_all).to_excel(_xw_all, sheet_name='3_Baseline_Audit', index=False)
                # Tab: Employee Level
                _el_df_all = st.session_state.get('_s3_emp_level_df', pd.DataFrame())
                if not _el_df_all.empty:
                    _el_df_all.to_excel(_xw_all, sheet_name='3_Employee_Level', index=False)
                # Tab: Sr. Ratios
                _sr_rat_all = st.session_state.get('_s3_sr_ratios_df', pd.DataFrame())
                if not _sr_rat_all.empty:
                    _sr_rat_all.to_excel(_xw_all, sheet_name='3_Sr_Ratios', index=False)
                # Tab: Client FTEs by Month
                _cli_fte_all = _fd_all.get('cliente', pd.DataFrame())
                if not _cli_fte_all.empty:
                    _fte_id_all  = [c for c in ['POD', 'Sr. Accountant', 'Client'] if c in _cli_fte_all.columns]
                    _fte_mc_all  = [c for c in _cli_fte_all.columns if '- Final FTEs' in c]
                    _fte_hc_all  = [c for c in _cli_fte_all.columns if '- Final Hours' in c]
                    if _fte_id_all and _fte_mc_all:
                        _cfte_all = (_cli_fte_all[_fte_id_all + _fte_mc_all + _fte_hc_all]
                                     .groupby(_fte_id_all, as_index=False)[_fte_mc_all + _fte_hc_all].sum()
                                     .sort_values(_fte_id_all).reset_index(drop=True))
                        _cmap_all = st.session_state.get('client_master_map', pd.DataFrame())
                        _mrr_all  = {}
                        if not _cmap_all.empty and 'client_name' in _cmap_all.columns and 'mrr' in _cmap_all.columns:
                            _mrr_all = dict(zip(_cmap_all['client_name'].astype(str).str.lower().str.strip(), pd.to_numeric(_cmap_all['mrr'], errors='coerce').fillna(0.0)))
                        if 'Client' in _cfte_all.columns:
                            _cfte_all.insert(_cfte_all.columns.get_loc('Client') + 1, 'MRR ($)', _cfte_all['Client'].astype(str).str.lower().str.strip().map(_mrr_all).fillna(0.0))
                        _cfte_all.rename(columns={c: c.replace('- Final FTEs', 'FTEs').replace('- Final Hours', 'Hrs') for c in _fte_mc_all + _fte_hc_all}, inplace=True)
                        _cfte_all.to_excel(_xw_all, sheet_name='3_Client_FTEs_by_Month', index=False)
                # Tab: MRR Forecast projection — dedicated clean sheet
                _proj_all_df = _build_proj_export_df(st.session_state.get('_projection_data', {}))
                if not _proj_all_df.empty:
                    _proj_all_df.to_excel(_xw_all, sheet_name='3_MRR_Forecast', index=False)
                # ── Step 2 inputs ─────────────────────────────────────────────
                if not st.session_state.automations_df.empty:
                    st.session_state.automations_df.to_excel(_xw_all, sheet_name='2_Automations', index=False)
                if not st.session_state.historical_df.empty:
                    st.session_state.historical_df.to_excel(_xw_all, sheet_name='2_Add_Hours', index=False)
                if not st.session_state.reductions_df.empty:
                    st.session_state.reductions_df.to_excel(_xw_all, sheet_name='2_Reductions', index=False)
                _dc_exp = st.session_state.get('doorcount_df', pd.DataFrame())
                if not _dc_exp.empty:
                    _dc_exp.to_excel(_xw_all, sheet_name='2_DoorCount_Variation', index=False)
                # MRR Growth % settings (Step 2)
                _mrr_grow_all = st.session_state.get('s2_mrr_growth_df', pd.DataFrame())
                if not _mrr_grow_all.empty:
                    _mrr_grow_all.to_excel(_xw_all, sheet_name='2_MRR_Growth_Settings', index=False)
                # ── Step 4 scenario ───────────────────────────────────────────
                _df_scen.to_excel(_xw_all, sheet_name='4_Scenario')
                st.session_state.s4v2_params_df.to_excel(_xw_all, sheet_name='4_Global_Params', index=False)
                # Detailed level for scenario
                if not _fd_all.get('cliente', pd.DataFrame()).empty:
                    _insert_rid_after_client(_fd_all['cliente']).to_excel(_xw_all, sheet_name='4_Client_Role_Detail', index=False)
                if not _fd_all.get('baseline', pd.DataFrame()).empty:
                    _insert_rid_after_client(_fd_all['baseline']).to_excel(_xw_all, sheet_name='4_Baseline_Audit', index=False)
                _df_resbase_all = st.session_state.get('calc_data', {}).get('df_resumen_base', pd.DataFrame())
                if not _df_resbase_all.empty:
                    _df_resbase_all.to_excel(_xw_all, sheet_name='4_Base_Hours_by_Role', index=False)
                # Scenario inputs
                st.session_state.s4v2_hc_adj_df.to_excel(_xw_all, sheet_name='4_HC_Adjustments', index=False)
                st.session_state.s4v2_mrr_adj_df.to_excel(_xw_all, sheet_name='4_MRR_Adjustments', index=False)
                st.session_state.s4v2_hrs_role_df.to_excel(_xw_all, sheet_name='4_Hours_Adjustments', index=False)
                st.session_state.s4v2_auto_df.to_excel(_xw_all, sheet_name='4_Auto_Savings', index=False)
                st.session_state.s4v2_hist_df.to_excel(_xw_all, sheet_name='4_Add_Hours', index=False)
                st.session_state.s4v2_red_df.to_excel(_xw_all, sheet_name='4_Reduce_Hours', index=False)
                st.session_state.s4v2_doorcount_df.to_excel(_xw_all, sheet_name='4_DoorCount_Variation', index=False)
            _dl_c2.download_button(
                "📥 Download All (Steps 2 + 3 + 4)",
                _dl_all_buf.getvalue(),
                file_name=f"CapacityOnline_Full_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="s4v2_dl_all",
                use_container_width=True,
                type="primary",
            )

            # ── Save & Load Scenario ─────────────────────────────────────────────
            st.divider()
            st.markdown("#### 💾 Save / Load Scenario")
            st.caption(
                "Save the full Step 4 scenario (results + all inputs) to reuse as a starting point later. "
                "Loading a saved scenario restores all inputs so you can continue from where you left off."
            )

            # Save
            _sv_c1, _sv_c2, _sv_c3 = st.columns([2, 3, 1])
            _sv_name = _sv_c1.text_input("Scenario name", value=f"Plan {datetime.now().strftime('%b %Y')}", key="s4v2_sv_name")
            _sv_desc = _sv_c2.text_input("Description (optional)", key="s4v2_sv_desc")
            if _sv_c3.button("💾 Save", key="s4v2_sv_btn", use_container_width=True):
                _sv_payload = {
                    'df_scen':       _df_scen,
                    'params_df':     st.session_state.s4v2_params_df.copy(),
                    'hc_adj_df':     st.session_state.s4v2_hc_adj_df.copy(),
                    'mrr_adj_df':    st.session_state.s4v2_mrr_adj_df.copy(),
                    'hrs_role_df':   st.session_state.s4v2_hrs_role_df.copy(),
                    'auto_df':       st.session_state.s4v2_auto_df.copy(),
                    'hist_df':       st.session_state.s4v2_hist_df.copy(),
                    'red_df':        st.session_state.s4v2_red_df.copy(),
                    'doorcount_df':  st.session_state.s4v2_doorcount_df.copy(),
                    'scope':         st.session_state.get('s4v2_scope', 'Overall'),
                    # Raw pipeline data so the scenario can be reloaded as a base
                    'vol_merged':    st.session_state.get('df_clean', pd.DataFrame()),
                    'new_clients':   st.session_state.get('pipeline_new_clients', pd.DataFrame()),
                    # Step 3 results snapshot
                    'final_dashboards': {k: v.copy() if isinstance(v, pd.DataFrame) else v
                                         for k, v in st.session_state.get('final_dashboards', {}).items()},
                }
                _sv_path = _save_step4_scenario(_sv_name, _sv_desc, _sv_payload)
                st.success(f"Saved: `{os.path.basename(_sv_path)}`")
                st.rerun(scope="fragment")

            # Load
            _s4_saved = _list_step4_scenarios()
            if _s4_saved:
                st.markdown("**Load a saved scenario:**")
                _ld_opts = {f"{s['name']}  ({s['saved_at'][:10]})  — {s['description']}": s for s in _s4_saved}
                _ld_col1, _ld_col2 = st.columns([4, 1])
                _ld_sel  = _ld_col1.selectbox("Select scenario", options=list(_ld_opts.keys()), key="s4v2_ld_sel", label_visibility="collapsed")
                if _ld_col2.button("📂 Load", key="s4v2_ld_btn", use_container_width=True):
                    _ld = _load_scenario(_ld_opts[_ld_sel]['path'])
                    if _ld.get('params_df')    is not None: st.session_state.s4v2_params_df   = _ld['params_df']
                    if _ld.get('hc_adj_df')    is not None: st.session_state.s4v2_hc_adj_df   = _ld['hc_adj_df']
                    if _ld.get('mrr_adj_df')   is not None: st.session_state.s4v2_mrr_adj_df  = _ld['mrr_adj_df']
                    if _ld.get('hrs_role_df')  is not None: st.session_state.s4v2_hrs_role_df = _ld['hrs_role_df']
                    if _ld.get('auto_df')      is not None: st.session_state.s4v2_auto_df      = _ld['auto_df']
                    if _ld.get('hist_df')      is not None: st.session_state.s4v2_hist_df      = _ld['hist_df']
                    if _ld.get('red_df')       is not None: st.session_state.s4v2_red_df       = _ld['red_df']
                    if _ld.get('doorcount_df') is not None: st.session_state.s4v2_doorcount_df = _ld['doorcount_df']
                    st.success(f"Loaded: **{_ld.get('name', '')}**")
                    st.rerun()   # full rerun so display fragment also refreshes

    # ── end of _s4v2_inputs_frag ────────────────────────────────────────────────

    # ── Step 4 progress indicator ────────────────────────────────────────────────
    # Full-screen modal overlay that blocks interaction while Step 4 builds.
    # Injected into the parent document via components.html; auto-dismisses when done.
    if not st.session_state.get('_s4_ready', False):
        import time as _time_s4
        import streamlit.components.v1 as _stc_s4prog
        _stc_s4prog.html("""
<script>
(function(){
    var doc = window.parent.document;
    if (doc.getElementById('cap-s4-overlay')) return;

    // ── Full-screen blocking overlay ──────────────────────────────────────
    var ov = doc.createElement('div');
    ov.id = 'cap-s4-overlay';
    ov.style.cssText = [
        'position:fixed','top:0','left:0','width:100%','height:100%',
        'background:rgba(10,12,20,0.82)',
        'z-index:2147483647',
        'display:flex','align-items:center','justify-content:center',
        'backdrop-filter:blur(3px)',
        '-webkit-backdrop-filter:blur(3px)',
    ].join(';');

    ov.innerHTML = [
        '<div style="background:#1a1e2e;border-radius:18px;padding:48px 64px;',
        'text-align:center;box-shadow:0 16px 48px rgba(0,0,0,0.7);min-width:340px;max-width:90vw;">',
        '<div style="font-size:2.6rem;margin-bottom:14px;">⚙️</div>',
        '<div style="color:#e8ecff;font-size:1.15rem;font-weight:700;margin-bottom:6px;">',
        'Loading Step 4 Scenario Planner</div>',
        '<div style="color:#7a85aa;font-size:0.85rem;margin-bottom:24px;">',
        'Please wait while the scenario is being prepared…</div>',
        '<div style="background:#252a3d;border-radius:100px;height:10px;overflow:hidden;margin-bottom:10px;">',
        '<div id="cap-s4-bar" style="background:linear-gradient(90deg,#ff4b4b,#ff7b5e);',
        'height:100%;width:0%;border-radius:100px;transition:width 80ms linear;"></div>',
        '</div>',
        '<div id="cap-s4-pct" style="color:#9ea8c7;font-size:0.82rem;font-variant-numeric:tabular-nums;">0%</div>',
        '</div>',
    ].join('');
    doc.body.appendChild(ov);

    // ── Animate: 0 → 100% over ~3 s, then fade out ───────────────────────
    var pct = 0;
    var bar = doc.getElementById('cap-s4-bar');
    var lbl = doc.getElementById('cap-s4-pct');
    var iv  = setInterval(function(){
        pct = Math.min(pct + 1.4, 100);
        bar.style.width = pct + '%';
        lbl.textContent = Math.round(pct) + '%';
        if (pct >= 100){
            clearInterval(iv);
            setTimeout(function(){
                ov.style.transition = 'opacity 0.5s ease';
                ov.style.opacity = '0';
                setTimeout(function(){ if (ov.parentNode) ov.remove(); }, 520);
            }, 400);
        }
    }, 42);   // 42 ms × ~72 steps ≈ 3 s total
})();
</script>
""", height=0)
        st.session_state['_s4_ready'] = True

    # ── Pre-populate Step 4 tables from Step 3 projection data ─────────────────
    # Runs on full-page reruns (outside fragments). Uses a hash to detect when
    # _projection_data changed so we don't overwrite intentional user edits.
    _pdata = st.session_state.get('_projection_data', {})
    _pdata_hash = hash(str(_pdata)) if _pdata else None
    _prev_pdata_hash = st.session_state.get('_s4_pdata_hash')
    if _pdata and _pdata_hash != _prev_pdata_hash:
        # --- ⊕ New MRR row in s4v2_mrr_adj_df ---
        if 's4v2_mrr_adj_df' in st.session_state:
            _mrr_pp = st.session_state.s4v2_mrr_adj_df.copy()
            _new_mrr_mask = _mrr_pp["Adjustment"] == "⊕ New MRR"
            if _new_mrr_mask.any():
                for _pmi, _pd in _pdata.items():   # _pmi = 2..5 → M3..M6
                    _pcol = f"M{_pmi + 1}"
                    if _pcol in _mrr_pp.columns:
                        _fmg = _pd.get('forecasted_mrr_growth')
                        _mrr_pp.loc[_new_mrr_mask, _pcol] = float(_fmg) if _fmg is not None else 0.0
                _mrr_pp.loc[_new_mrr_mask, "Confirmed"] = True
            st.session_state.s4v2_mrr_adj_df = _mrr_pp
        # --- ↑ Ramp Up rows per role in s4v2_hc_adj_df ---
        if 's4v2_hc_adj_df' in st.session_state:
            _hc_pp = st.session_state.s4v2_hc_adj_df.copy()
            _ramp_mask = _hc_pp["Direction"] == "↑ Ramp Up"
            for _prl in roles_permitidos:
                _role_mask = _ramp_mask & (_hc_pp["Role"] == _prl)
                if not _role_mask.any():
                    continue
                for _pmi, _pd in _pdata.items():
                    _pcol = f"M{_pmi + 1}"
                    if _pcol in _hc_pp.columns:
                        _rv = (_pd.get('hc_by_role') or {}).get(_prl)
                        _hc_pp.loc[_role_mask, _pcol] = float(_rv) if _rv is not None else 0.0
            _hc_pp.loc[_ramp_mask, "Confirmed"] = True
            st.session_state.s4v2_hc_adj_df = _hc_pp
        # Mark as processed so we don't overwrite user edits on the next rerun
        st.session_state['_s4_pdata_hash'] = _pdata_hash

    _s4v2_fragment()          # display: scope, params, computation, table, comparison
    _s4v2_inputs_frag()       # inputs:  editors + downloads (isolated, fast reruns)

    if "df_clean" in st.session_state and "calc_data" in st.session_state:
        with st.expander("🧠 New Clients AI Prediction", expanded=False):
            _make_ai_prediction_fragment(pfx="s4", add_to_scenario=True)()

# ── Close the Data Load & Filters tab context that was re-entered above
# so the remaining sibling tabs render their own isolated content.
tab1.__exit__(None, None, None)

# ==========================================
with tab_predict:
    st.header("🧠 New Client Prediction")
    if "df_clean" not in st.session_state or "calc_data" not in st.session_state:
        st.info("⬅️ Upload both the capacity data file and the HC Weekly Report in **Data Load & Filters** first.")
    else:
        _make_ai_prediction_fragment(pfx="qt", add_to_scenario=False)()

# ==========================================
# TAB: NEW CLIENT PER VOLUME & AHT
# ==========================================
with tab_vol_aht:
    st.header("📊 New Client per Volume & AHT")

    if "df_clean" not in st.session_state:
        st.info("⬅️ Upload the volume data file in **Data Load & Filters** first.")
    else:
        @st.fragment
        def _vol_aht_fragment():
            # ── Example template download ────────────────────────────────────
            with st.expander("📄 Template — Download / Upload", expanded=False):
                _ex_tasks = _build_vol_aht_task_df(pms_filter=None)
                _tmpl_buf = BytesIO()
                if not _ex_tasks.empty:
                    _tmpl_df = _ex_tasks[['Type', 'Subtype', 'Proc AHT (min)', 'Rev AHT (min)', 'Volume', 'QC %']].copy()
                    _tmpl_df.insert(0, 'Client Name', 'Example Client')
                    _tmpl_df.insert(1, 'PMS', '')
                    _tmpl_df.insert(2, 'MRR', 3000)
                    with pd.ExcelWriter(_tmpl_buf, engine='openpyxl') as _tw:
                        _tmpl_df.to_excel(_tw, sheet_name='Volume Input', index=False)
                    st.download_button(
                        "📥 Download Example Template",
                        _tmpl_buf.getvalue(),
                        file_name="NewClient_VolumeTemplate.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="va_tmpl_dl"
                    )

                _up_file = st.file_uploader("Upload filled template", type=["xlsx", "xls"], key="va_upload")
                if _up_file is not None:
                    try:
                        _up_df = pd.read_excel(_up_file, sheet_name='Volume Input')
                        _up_df.columns = _up_df.columns.str.strip()
                        # Extract client meta from first row
                        if not _up_df.empty:
                            st.session_state['va_client_name'] = str(_up_df.get('Client Name', pd.Series([''])).iloc[0])
                            st.session_state['va_mrr']         = float(pd.to_numeric(_up_df.get('MRR', pd.Series([0])).iloc[0], errors='coerce') or 0)
                            _pms_up = str(_up_df.get('PMS', pd.Series([''])).iloc[0]).strip()
                            if _pms_up and _pms_up.lower() not in ('nan', 'none', ''):
                                st.session_state['va_pms'] = _pms_up
                            # Build task df from upload
                            _task_cols = ['Type', 'Subtype', 'Proc AHT (min)', 'Rev AHT (min)', 'Volume', 'QC %']
                            _up_tasks  = _up_df[[c for c in _task_cols if c in _up_df.columns]].copy()
                            _base_df   = _build_vol_aht_task_df(st.session_state.get('va_pms'))
                            if not _base_df.empty and not _up_tasks.empty:
                                # Merge uploaded volumes/AHTs onto base task list
                                _merged = _base_df.merge(
                                    _up_tasks[['Type', 'Subtype'] + [c for c in ['Volume', 'QC %', 'Proc AHT (min)', 'Rev AHT (min)'] if c in _up_tasks.columns]],
                                    on=['Type', 'Subtype'], how='left', suffixes=('', '_up')
                                )
                                for _uc in ['Volume', 'QC %', 'Proc AHT (min)', 'Rev AHT (min)']:
                                    _uc_up = _uc + '_up'
                                    if _uc_up in _merged.columns:
                                        _merged[_uc] = _merged[_uc_up].fillna(_merged[_uc])
                                        _merged.drop(columns=[_uc_up], inplace=True)
                                st.session_state['va_task_df'] = _merged
                            st.success("✅ Template loaded successfully.")
                            st.rerun(scope="fragment")
                    except Exception as _upe:
                        st.error(f"Upload error: {_upe}")

            # ── General client info ──────────────────────────────────────────
            st.subheader("📋 Client Details")
            _c1, _c2, _c3, _c4 = st.columns([2, 1, 1, 1])

            _va_client = _c1.text_input(
                "Client Name", value=st.session_state.get('va_client_name', ''), key="va_client_name_inp"
            )
            _va_mrr = _c2.number_input(
                "MRR ($)", min_value=0.0, value=float(st.session_state.get('va_mrr', 0.0)),
                format="%.2f", key="va_mrr_inp"
            )
            _pms_list_va = _get_pms_opts(include_unknown=False)
            _va_pms_default = st.session_state.get('va_pms', _pms_list_va[0] if _pms_list_va else '')
            _va_pms_idx     = _pms_list_va.index(_va_pms_default) if _va_pms_default in _pms_list_va else 0
            _va_pms = _c3.selectbox("PMS", options=_pms_list_va, index=_va_pms_idx, key="va_pms_sel")

            # Month selector (for FTE conversion)
            _va_month_idx = _c4.selectbox(
                "Month", options=list(range(7)),
                format_func=lambda i: meses_proyeccion[i],
                key="va_month_sel"
            )

            # Rebuild task df when PMS changes
            _cur_pms = st.session_state.get('_va_last_pms')
            if _cur_pms != _va_pms or 'va_task_df' not in st.session_state:
                st.session_state['va_task_df']    = _build_vol_aht_task_df(_va_pms)
                st.session_state['_va_last_pms']  = _va_pms

            st.session_state['va_client_name'] = _va_client
            st.session_state['va_mrr']         = _va_mrr
            st.session_state['va_pms']         = _va_pms

            # ── Volume & AHT editor ──────────────────────────────────────────
            st.subheader("📝 Volume & AHT per Task")
            st.caption(
                "Enter volumes per task. **Proc AHT**, **Rev AHT**, and **QC %** are editable — "
                "click any cell to modify. Changing the PMS above will refresh AHTs to that PMS's averages."
            )

            _va_df_edit = st.data_editor(
                st.session_state['va_task_df'],
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                disabled=["Type", "Subtype", "Proc Role", "Rev Role"],
                column_config={
                    "Type":           st.column_config.TextColumn("Type"),
                    "Subtype":        st.column_config.TextColumn("Subtype"),
                    "Proc Role":      st.column_config.TextColumn("Proc Role"),
                    "Rev Role":       st.column_config.TextColumn("Rev Role"),
                    "Proc AHT (min)": st.column_config.NumberColumn("Proc AHT (min)", min_value=0.0, format="%.2f",
                                        help="Processing AHT in minutes — editable"),
                    "Rev AHT (min)":  st.column_config.NumberColumn("Rev AHT (min)",  min_value=0.0, format="%.2f",
                                        help="Review/QA AHT in minutes — editable"),
                    "Volume":         st.column_config.NumberColumn("Volume", min_value=0, format="%d"),
                    "QC %":           st.column_config.NumberColumn("QC %", min_value=0.0, max_value=100.0, format="%.1f%%"),
                },
                key="va_task_editor"
            )
            # Persist edits
            st.session_state['va_task_df'] = _va_df_edit

            # ── Live calculation ─────────────────────────────────────────────
            _active_rows = _va_df_edit[pd.to_numeric(_va_df_edit['Volume'], errors='coerce').fillna(0) > 0].copy()

            if _active_rows.empty:
                st.info("Enter volumes above to see the staffing summary.")
                return

            st.divider()
            st.subheader("📊 Staffing & Cost Summary")

            _hrs_fte = (
                st.session_state.get('calc_data', {})
                .get('dict_hrs_per_fte', {})
                .get(_va_month_idx, 157.5)
            )

            # ── Compute productive & full hours per row ───────────────────────
            _res_rows = []
            for _, row in _active_rows.iterrows():
                _vol    = float(pd.to_numeric(row['Volume'],        errors='coerce') or 0)
                _qc_pct = float(pd.to_numeric(row['QC %'],          errors='coerce') or 100) / 100.0
                _p_aht  = float(pd.to_numeric(row['Proc AHT (min)'],errors='coerce') or 0)
                _r_aht  = float(pd.to_numeric(row['Rev AHT (min)'], errors='coerce') or 0)
                _p_role = str(row.get('Proc Role', 'Accountant I'))
                _r_role = str(row.get('Rev Role',  'Sr. Accountant'))

                _prod_p = (_vol * _p_aht) / 60.0
                _prod_r = (_vol * _r_aht * _qc_pct) / 60.0

                _util_p = utilization_map.get(_p_role, 0.85)
                _util_r = utilization_map.get(_r_role, 0.50)

                _full_p = _prod_p * (1 + (1 - _util_p) + absenteeism + attrition)
                _full_r = _prod_r * (1 + (1 - _util_r) + absenteeism + attrition)

                _cost_p_hr = cost_map.get(_p_role, cost_acc1) / _hrs_fte if _hrs_fte > 0 else 0
                _cost_r_hr = cost_map.get(_r_role, cost_sr)   / _hrs_fte if _hrs_fte > 0 else 0

                _res_rows.append({
                    'Type':        row['Type'],
                    'Subtype':     row['Subtype'],
                    'Proc Role':   _p_role,
                    'Rev Role':    _r_role,
                    'Volume':      _vol,
                    'QC %':        _qc_pct * 100,
                    'Prod Proc Hrs':  round(_prod_p, 2),
                    'Prod Rev Hrs':   round(_prod_r, 2),
                    'Full Proc Hrs':  round(_full_p, 2),
                    'Full Rev Hrs':   round(_full_r, 2),
                    'Prod Proc Cost': round(_prod_p * _cost_p_hr, 2),
                    'Prod Rev Cost':  round(_prod_r * _cost_r_hr, 2),
                    'Full Proc Cost': round(_full_p * _cost_p_hr, 2),
                    'Full Rev Cost':  round(_full_r * _cost_r_hr, 2),
                })
            _res_df = pd.DataFrame(_res_rows)

            # ── Per-Role Summary ─────────────────────────────────────────────
            # Aggregate by role (proc + rev sides)
            _role_summary = {}
            for _, row in _res_df.iterrows():
                for side, role_key, prod_hrs_key, full_hrs_key, prod_cost_key, full_cost_key in [
                    ('proc', 'Proc Role', 'Prod Proc Hrs', 'Full Proc Hrs', 'Prod Proc Cost', 'Full Proc Cost'),
                    ('rev',  'Rev Role',  'Prod Rev Hrs',  'Full Rev Hrs',  'Prod Rev Cost',  'Full Rev Cost'),
                ]:
                    _role = row[role_key]
                    if _role not in _role_summary:
                        _role_summary[_role] = {'Productive Hrs': 0, 'Full Hrs': 0, 'Productive Cost': 0, 'Full Cost': 0}
                    _role_summary[_role]['Productive Hrs']  += row[prod_hrs_key]
                    _role_summary[_role]['Full Hrs']         += row[full_hrs_key]
                    _role_summary[_role]['Productive Cost']  += row[prod_cost_key]
                    _role_summary[_role]['Full Cost']         += row[full_cost_key]

            _summary_rows = []
            for _role in roles_permitidos:
                if _role in _role_summary:
                    d = _role_summary[_role]
                    _prod_fte = d['Productive Hrs'] / _hrs_fte if _hrs_fte > 0 else 0
                    _full_fte = d['Full Hrs']        / _hrs_fte if _hrs_fte > 0 else 0
                    _summary_rows.append({
                        'Role':              _role,
                        'Productive Hrs':    round(d['Productive Hrs'], 2),
                        'Productive FTE':    round(_prod_fte, 3),
                        'Required FTE':      round(_full_fte, 3),
                        'Productive Cost':   round(d['Productive Cost'], 2),
                        'Required Cost':     round(d['Full Cost'], 2),
                    })

            _sum_df = pd.DataFrame(_summary_rows) if _summary_rows else pd.DataFrame()

            # Totals
            _total_prod_hrs  = _res_df['Prod Proc Hrs'].sum() + _res_df['Prod Rev Hrs'].sum()
            _total_full_hrs  = _res_df['Full Proc Hrs'].sum() + _res_df['Full Rev Hrs'].sum()
            _total_prod_cost = _res_df['Prod Proc Cost'].sum() + _res_df['Prod Rev Cost'].sum()
            _total_full_cost = _res_df['Full Proc Cost'].sum() + _res_df['Full Rev Cost'].sum()
            _total_prod_fte  = _total_prod_hrs / _hrs_fte if _hrs_fte > 0 else 0
            _total_req_fte   = _total_full_hrs / _hrs_fte if _hrs_fte > 0 else 0
            _mrr_val         = float(_va_mrr or 0)
            _prod_margin     = _mrr_val - _total_prod_cost
            _req_margin      = _mrr_val - _total_full_cost
            _prod_margin_pct = (_prod_margin / _mrr_val * 100) if _mrr_val > 0 else None
            _req_margin_pct  = (_req_margin  / _mrr_val * 100) if _mrr_val > 0 else None

            # ── Display ──────────────────────────────────────────────────────
            # KPI strip
            _k1, _k2, _k3, _k4, _k5, _k6 = st.columns(6)
            _k1.metric("Prod. Hours",    f"{_total_prod_hrs:,.1f}")
            _k2.metric("Prod. FTE",      f"{_total_prod_fte:.2f}")
            _k3.metric("Required FTE",   f"{_total_req_fte:.2f}")
            _k4.metric("Prod. Cost",     f"${_total_prod_cost:,.0f}")
            _k5.metric("Required Cost",  f"${_total_full_cost:,.0f}")
            if _mrr_val > 0:
                _k6.metric(
                    "Expected Margin",
                    f"${_req_margin:,.0f}",
                    delta=f"{_req_margin_pct:.1f}%" if _req_margin_pct is not None else None
                )

            st.divider()

            # Per-role table
            if not _sum_df.empty:
                st.markdown("#### Per-Role Breakdown")
                st.dataframe(
                    _sum_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Productive Cost":  st.column_config.NumberColumn("Productive Cost",  format="$%.2f"),
                        "Required Cost":    st.column_config.NumberColumn("Required Cost",    format="$%.2f"),
                        "Productive FTE":   st.column_config.NumberColumn("Productive FTE",   format="%.3f"),
                        "Required FTE":     st.column_config.NumberColumn("Required FTE",     format="%.3f"),
                        "Productive Hrs":   st.column_config.NumberColumn("Productive Hrs",   format="%.2f"),
                    }
                )

            # Margin summary
            if _mrr_val > 0:
                st.markdown("#### Margin Summary")
                _mg1, _mg2, _mg3 = st.columns(3)
                _mg1.metric("MRR",                  f"${_mrr_val:,.2f}")
                _mg2.metric("Productive Margin",
                             f"${_prod_margin:,.2f}",
                             delta=f"{_prod_margin_pct:.1f}%" if _prod_margin_pct is not None else None)
                _mg3.metric("Expected Margin (req.)",
                             f"${_req_margin:,.2f}",
                             delta=f"{_req_margin_pct:.1f}%" if _req_margin_pct is not None else None)

            # Task detail expander
            with st.expander("🔍 Task Detail", expanded=False):
                st.dataframe(
                    _res_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        c: st.column_config.NumberColumn(c, format="$%.2f")
                        for c in ['Prod Proc Cost', 'Prod Rev Cost', 'Full Proc Cost', 'Full Rev Cost']
                    }
                )

            # Download
            _va_dl_buf = BytesIO()
            with pd.ExcelWriter(_va_dl_buf, engine='openpyxl') as _va_xw:
                _sum_df.to_excel(_va_xw, sheet_name='Role Summary', index=False)
                _res_df.to_excel(_va_xw, sheet_name='Task Detail', index=False)
                pd.DataFrame([{
                    'Client': _va_client, 'PMS': _va_pms, 'MRR': _mrr_val,
                    'Month': meses_proyeccion[_va_month_idx],
                    'Productive Hours': round(_total_prod_hrs, 2),
                    'Productive FTE': round(_total_prod_fte, 3),
                    'Required FTE': round(_total_req_fte, 3),
                    'Productive Cost': round(_total_prod_cost, 2),
                    'Required Cost': round(_total_full_cost, 2),
                    'Productive Margin': round(_prod_margin, 2),
                    'Expected Margin': round(_req_margin, 2),
                    'Prod Margin %': round(_prod_margin_pct, 2) if _prod_margin_pct else None,
                    'Req Margin %': round(_req_margin_pct, 2) if _req_margin_pct else None,
                }]).to_excel(_va_xw, sheet_name='Client Summary', index=False)
            st.download_button(
                "📥 Download Summary",
                _va_dl_buf.getvalue(),
                file_name=f"VolumeAHT_{_va_client.replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="va_dl_btn"
            )

        _vol_aht_fragment()

# ==========================================
# TAB: RECON
# ==========================================
with tab_recon:
    st.header("🔄 Recon")
    st.caption("Upload two versions of a Final Dashboards export or a Volume Input export to reconcile differences.")

    @st.fragment
    def _recon_fragment():
        # ── Mode selector ────────────────────────────────────────────────────
        _recon_mode = st.radio(
            "Reconciliation source",
            ["📊 Final Dashboards (V1 vs V2)", "📋 Volume Input (V1 vs V2)"],
            horizontal=True,
            key="recon_mode_radio",
        )

        _rc1, _rc2 = st.columns(2)
        with _rc1:
            _rv1 = st.file_uploader("📂 Upload V1 (baseline)", type=["xlsx"], key="recon_v1")
        with _rc2:
            _rv2 = st.file_uploader("📂 Upload V2 (updated)", type=["xlsx"], key="recon_v2")

        if st.button("▶ Run Reconciliation", key="recon_run_btn", type="primary",
                     disabled=(_rv1 is None or _rv2 is None)):
            try:
                # ── Helper: outer-join + delta (interleaved column layout) ──
                def _merge_delta(df1, df2, key_cols, val_cols):
                    _d1 = df1[[c for c in key_cols + val_cols if c in df1.columns]].copy()
                    _d2 = df2[[c for c in key_cols + val_cols if c in df2.columns]].copy()
                    for _vc in val_cols:
                        if _vc not in _d1.columns:
                            _d1[_vc] = 0.0
                        if _vc not in _d2.columns:
                            _d2[_vc] = 0.0
                        _d1[_vc] = pd.to_numeric(_d1[_vc], errors='coerce').fillna(0.0)
                        _d2[_vc] = pd.to_numeric(_d2[_vc], errors='coerce').fillna(0.0)
                    _merged = pd.merge(_d1, _d2, on=key_cols, how='outer', suffixes=(' [V1]', ' [V2]'))
                    for _vc in val_cols:
                        _c1 = f'{_vc} [V1]'
                        _c2 = f'{_vc} [V2]'
                        if _c1 not in _merged.columns:
                            _merged[_c1] = 0.0
                        if _c2 not in _merged.columns:
                            _merged[_c2] = 0.0
                        _merged[_c1] = _merged[_c1].fillna(0.0)
                        _merged[_c2] = _merged[_c2].fillna(0.0)
                        _merged[f'Δ {_vc}'] = _merged[_c2] - _merged[_c1]

                    # Status flag
                    def _status(row):
                        _in1 = any(row.get(f'{vc} [V1]', 0) != 0 for vc in val_cols)
                        _in2 = any(row.get(f'{vc} [V2]', 0) != 0 for vc in val_cols)
                        if _in1 and not _in2:
                            return 'Removed'
                        if not _in1 and _in2:
                            return 'New'
                        _changed = any(abs(row.get(f'Δ {vc}', 0)) > 0.001 for vc in val_cols)
                        return 'Changed' if _changed else 'Same'

                    _merged['Status'] = _merged.apply(_status, axis=1)

                    # Interleaved column order: keys | metric [V1] | metric [V2] | Δ metric | ... | Status
                    _col_order = list(key_cols)
                    for _vc in val_cols:
                        _col_order += [f'{_vc} [V1]', f'{_vc} [V2]', f'Δ {_vc}']
                    _col_order += ['Status']
                    _col_order = [c for c in _col_order if c in _merged.columns]
                    return _merged[_col_order]

                # ── Load files ───────────────────────────────────────────────
                _is_fd = _recon_mode.startswith("📊")

                if _is_fd:
                    # ── FINAL DASHBOARDS mode ─────────────────────────────────
                    try:
                        _fd1 = pd.read_excel(_rv1, sheet_name='Client_Role_Detail')
                    except Exception:
                        _fd1 = pd.read_excel(_rv1, sheet_name=0)
                    try:
                        _fd2 = pd.read_excel(_rv2, sheet_name='Client_Role_Detail')
                    except Exception:
                        _fd2 = pd.read_excel(_rv2, sheet_name=0)

                    _fd1.columns = _fd1.columns.str.strip()
                    _fd2.columns = _fd2.columns.str.strip()

                    # Read MRR from Baseline_Audit sheet — Client_Role_Detail has no MRR column.
                    # MRR is stored per-row in Baseline_Audit as 'MRR ($)'; deduplicate by Client.
                    def _extract_mrr(file_obj, fd_df):
                        try:
                            _ba = pd.read_excel(file_obj, sheet_name='Baseline_Audit')
                            _ba.columns = _ba.columns.str.strip()
                            # Find MRR column (could be 'MRR ($)' or 'MRR')
                            _mcol = next((c for c in _ba.columns if c.strip().upper().startswith('MRR')), None)
                            if _mcol and 'Client' in _ba.columns and 'Client' in fd_df.columns:
                                _mrr_lkp = (
                                    _ba.drop_duplicates('Client')[['Client', _mcol]]
                                    .rename(columns={_mcol: 'MRR'})
                                )
                                return pd.merge(fd_df, _mrr_lkp, on='Client', how='left')
                        except Exception:
                            pass
                        return fd_df

                    _fd1 = _extract_mrr(_rv1, _fd1)
                    _fd2 = _extract_mrr(_rv2, _fd2)

                    # Non-metric / key columns
                    _fd_non_metric = {'POD', 'Sr. Accountant', 'Client', 'Required Role',
                                      'Type', 'Sub-Type', 'Subtype', 'Sub Type', 'MRR'}

                    # Month columns = numeric cols that are not metadata
                    _month_cols_1 = [c for c in _fd1.columns if c not in _fd_non_metric
                                     and pd.api.types.is_numeric_dtype(_fd1[c])]
                    _month_cols_2 = [c for c in _fd2.columns if c not in _fd_non_metric
                                     and pd.api.types.is_numeric_dtype(_fd2[c])]
                    _all_month_cols = list(dict.fromkeys(_month_cols_1 + _month_cols_2))

                    # MRR now joined from Baseline_Audit
                    _has_mrr_fd = 'MRR' in _fd1.columns or 'MRR' in _fd2.columns
                    # Val cols: MRR first (scalar per client), then month hours
                    _val_cols_hrs = (['MRR'] if _has_mrr_fd else []) + _all_month_cols

                    def _safe_cols(df, wanted):
                        return [c for c in wanted if c in df.columns]

                    def _agg_fd(df, key_cols):
                        _kc = [c for c in key_cols if c in df.columns]
                        _vc_months = [c for c in _all_month_cols if c in df.columns]
                        if not _kc:
                            return pd.DataFrame()
                        # Hours cols — simple sum
                        _base = df.groupby(_kc, as_index=False, dropna=False)[_vc_months].sum() if _vc_months else \
                                df[_kc].drop_duplicates().reset_index(drop=True)
                        # MRR — deduplicate per client within each group, then sum
                        if _has_mrr_fd and 'MRR' in df.columns and 'Client' in df.columns:
                            _cli_key = list(dict.fromkeys(_kc + (['Client'] if 'Client' not in _kc else [])))
                            _cli_key = [c for c in _cli_key if c in df.columns]
                            _mrr_cli = df.groupby(_cli_key, dropna=False)['MRR'].first().reset_index()
                            _mrr_grp_key = [c for c in _kc if c in _mrr_cli.columns]
                            _mrr_sum = _mrr_cli.groupby(_mrr_grp_key, as_index=False, dropna=False)['MRR'].sum()
                            _base = pd.merge(_base, _mrr_sum, on=_mrr_grp_key, how='left')
                        return _base

                    def _client_count_fd(df, grp_cols):
                        _kc = [c for c in grp_cols if c in df.columns and c != 'Required Role' and c != 'Client']
                        if not _kc or 'Client' not in df.columns:
                            return pd.DataFrame()
                        _cnt = df.groupby(_kc, as_index=False, dropna=False)['Client'].nunique()
                        return _cnt.rename(columns={'Client': 'Client Count'})

                    _levels = {}

                    # — Overall —
                    _ov1_d = {'Level': ['Overall']}
                    _ov2_d = {'Level': ['Overall']}
                    for _vc in _val_cols_hrs:
                        if _vc == 'MRR' and 'Client' in _fd1.columns and 'MRR' in _fd1.columns:
                            _ov1_d[_vc] = [_fd1.drop_duplicates('Client')['MRR'].sum()]
                            _ov2_d[_vc] = [_fd2.drop_duplicates('Client')['MRR'].sum() if 'MRR' in _fd2.columns else 0]
                        else:
                            _ov1_d[_vc] = [_fd1[_vc].sum() if _vc in _fd1.columns else 0]
                            _ov2_d[_vc] = [_fd2[_vc].sum() if _vc in _fd2.columns else 0]
                    _ov_merged = _merge_delta(pd.DataFrame(_ov1_d), pd.DataFrame(_ov2_d), ['Level'], _val_cols_hrs)
                    _cli_col_fd = 'Client' if 'Client' in _fd1.columns else None
                    _ov_merged.insert(1, 'Clients V1', _fd1[_cli_col_fd].nunique() if _cli_col_fd else 0)
                    _ov_merged.insert(2, 'Clients V2', _fd2[_cli_col_fd].nunique() if _cli_col_fd else 0)
                    _ov_merged.insert(3, 'Δ Clients', _ov_merged['Clients V2'] - _ov_merged['Clients V1'])
                    _levels['Overall'] = _ov_merged

                    # — By POD —
                    _p1 = _agg_fd(_fd1, ['POD'])
                    _p2 = _agg_fd(_fd2, ['POD'])
                    if not _p1.empty and not _p2.empty:
                        _vc_pod = [c for c in _val_cols_hrs if c in _p1.columns or c in _p2.columns]
                        _pod_m = _merge_delta(_p1, _p2, ['POD'], _vc_pod)
                        _pc1 = _client_count_fd(_fd1, ['POD'])
                        _pc2 = _client_count_fd(_fd2, ['POD'])
                        if not _pc1.empty and not _pc2.empty:
                            _pc_m = pd.merge(_pc1, _pc2, on=['POD'], how='outer', suffixes=(' V1', ' V2')).fillna(0)
                            _pc_m['Δ Clients'] = _pc_m['Client Count V2'] - _pc_m['Client Count V1']
                            _pod_m = pd.merge(_pod_m, _pc_m, on=['POD'], how='left')
                        _levels['By_POD'] = _pod_m

                    # — By Sr. Accountant —
                    _sr_key_fd = _safe_cols(_fd1, ['POD', 'Sr. Accountant'])
                    if _sr_key_fd:
                        _s1 = _agg_fd(_fd1, _sr_key_fd)
                        _s2 = _agg_fd(_fd2, _sr_key_fd)
                        if not _s1.empty and not _s2.empty:
                            _vc_sr = [c for c in _val_cols_hrs if c in _s1.columns or c in _s2.columns]
                            _sr_m = _merge_delta(_s1, _s2, _sr_key_fd, _vc_sr)
                            _sc1 = _client_count_fd(_fd1, _sr_key_fd)
                            _sc2 = _client_count_fd(_fd2, _sr_key_fd)
                            if not _sc1.empty and not _sc2.empty:
                                _sc_m = pd.merge(_sc1, _sc2, on=_sr_key_fd, how='outer', suffixes=(' V1', ' V2')).fillna(0)
                                _sc_m['Δ Clients'] = _sc_m['Client Count V2'] - _sc_m['Client Count V1']
                                _sr_m = pd.merge(_sr_m, _sc_m, on=_sr_key_fd, how='left')
                            _levels['By_Sr_Accountant'] = _sr_m

                    # — By Client —
                    _cli_key_fd = [c for c in ['POD', 'Sr. Accountant', 'Record ID', 'Client']
                                   if c in _fd1.columns and c in _fd2.columns]
                    if _cli_key_fd:
                        _c1 = _agg_fd(_fd1, _cli_key_fd)
                        _c2 = _agg_fd(_fd2, _cli_key_fd)
                        if not _c1.empty and not _c2.empty:
                            _ck = [c for c in _cli_key_fd if c in _c1.columns and c in _c2.columns]
                            _vc_cli = [c for c in _val_cols_hrs if c in _c1.columns or c in _c2.columns]
                            _levels['By_Client'] = _merge_delta(_c1, _c2, _ck, _vc_cli)

                    # — By Type & Subtype —
                    _type_key_fd = _safe_cols(_fd1, ['POD', 'Sr. Accountant', 'Client',
                                                      'Type', 'Sub-Type', 'Subtype', 'Sub Type'])
                    if _type_key_fd:
                        _t1 = _agg_fd(_fd1, _type_key_fd)
                        _t2 = _agg_fd(_fd2, _type_key_fd)
                        if not _t1.empty and not _t2.empty:
                            _tk = [c for c in _type_key_fd if c in _t1.columns and c in _t2.columns]
                            _vc_typ = [c for c in _val_cols_hrs if c in _t1.columns or c in _t2.columns]
                            _levels['By_Type_Subtype'] = _merge_delta(_t1, _t2, _tk, _vc_typ)

                    # — MRR Forecast (optional sheet — present only in new-format exports) —
                    try:
                        _mf1 = pd.read_excel(_rv1, sheet_name='MRR_Forecast')
                        _mf2 = pd.read_excel(_rv2, sheet_name='MRR_Forecast')
                        _mf1.columns = _mf1.columns.str.strip()
                        _mf2.columns = _mf2.columns.str.strip()
                        if 'Month' in _mf1.columns and 'Month' in _mf2.columns:
                            _mf_val = [c for c in _mf1.columns if c != 'Month']
                            # ensure all val cols exist in both
                            for _mvc in _mf_val:
                                if _mvc not in _mf2.columns:
                                    _mf2[_mvc] = None
                            _mf_val2 = [c for c in _mf2.columns if c != 'Month' and c not in _mf_val]
                            _mf_all_val = _mf_val + _mf_val2
                            _levels['MRR_Forecast'] = _merge_delta(_mf1, _mf2, ['Month'], _mf_all_val)
                    except Exception:
                        pass  # sheet absent in one or both files — skip silently

                    # — MRR Growth Settings (optional sheet) —
                    try:
                        _mgs1 = pd.read_excel(_rv1, sheet_name='MRR_Growth_Settings')
                        _mgs2 = pd.read_excel(_rv2, sheet_name='MRR_Growth_Settings')
                        _mgs1.columns = _mgs1.columns.str.strip()
                        _mgs2.columns = _mgs2.columns.str.strip()
                        _mgs_cols = [c for c in _mgs1.columns if c in _mgs2.columns]
                        _mgs_r1 = _mgs1.iloc[0] if not _mgs1.empty else pd.Series(dtype=float)
                        _mgs_r2 = _mgs2.iloc[0] if not _mgs2.empty else pd.Series(dtype=float)
                        _mgs_rows = []
                        for _mgc in _mgs_cols:
                            _mgv1 = pd.to_numeric(_mgs_r1.get(_mgc, 0), errors='coerce') or 0.0
                            _mgv2 = pd.to_numeric(_mgs_r2.get(_mgc, 0), errors='coerce') or 0.0
                            _mgs_rows.append({'Month': _mgc, 'V1 (%)': _mgv1, 'V2 (%)': _mgv2, 'Δ (%)': round(_mgv2 - _mgv1, 4)})
                        if _mgs_rows:
                            _levels['MRR_Growth_Settings'] = pd.DataFrame(_mgs_rows)
                    except Exception:
                        pass

                else:
                    # ── VOLUME INPUT mode ─────────────────────────────────────
                    _vi1 = pd.read_excel(_rv1, sheet_name=0)
                    _vi2 = pd.read_excel(_rv2, sheet_name=0)
                    _vi1.columns = _vi1.columns.str.strip()
                    _vi2.columns = _vi2.columns.str.strip()

                    # Normalise column names to standard form
                    _vi_col_map = {
                        'client_name': 'Client',
                        'type':        'Type',
                        'subtype':     'Subtype',
                    }
                    _vi1 = _vi1.rename(columns={k: v for k, v in _vi_col_map.items() if k in _vi1.columns})
                    _vi2 = _vi2.rename(columns={k: v for k, v in _vi_col_map.items() if k in _vi2.columns})

                    # Non-summed / identity columns
                    _vi_id_cols = {'POD', 'Sr. Accountant', 'Client', 'Type', 'Subtype',
                                   'processor', 'Proc Role', 'reviewer', 'Rev Role',
                                   'PMS', 'Status', 'Go Live', 'Final Service Date'}

                    # Explicit value columns (ordered for readability)
                    _vi_val_priority = [
                        'Capacity Hours spent',
                        'Capacity Processing Hours',
                        'Capacity reviewing hours',
                        'MRR',
                        'Closed tickets with Proc time',
                        'Closed tickets with rev time',
                        '>>> FINAL Capacity Proc AHT',
                        '>>> FINAL Capacity Rev AHT',
                        'Res doors', 'Res Prop',
                        'Commercial Properties', 'Commercial Doors',
                    ]
                    _vi_vals = [c for c in _vi_val_priority if c in _vi1.columns or c in _vi2.columns]

                    def _agg_vi(df, key_cols):
                        _kc = [c for c in key_cols if c in df.columns]
                        _vc = [c for c in _vi_vals if c in df.columns]
                        if not _kc or not _vc:
                            return pd.DataFrame()
                        # MRR: deduplicate per client before summing
                        _vc_no_mrr = [c for c in _vc if c != 'MRR']
                        _base = df.groupby(_kc, as_index=False, dropna=False)[_vc_no_mrr].sum() if _vc_no_mrr else \
                                df[_kc].drop_duplicates().reset_index(drop=True)
                        if 'MRR' in _vc and 'Client' in df.columns:
                            _mrr_key = list(dict.fromkeys(_kc + (['Client'] if 'Client' not in _kc else [])))
                            _mrr_key = [c for c in _mrr_key if c in df.columns]
                            _mrr_cli = df.groupby(_mrr_key, dropna=False)['MRR'].first().reset_index()
                            _mrr_grp_key = [c for c in _kc if c in _mrr_cli.columns]
                            _mrr_sum = _mrr_cli.groupby(_mrr_grp_key, as_index=False, dropna=False)['MRR'].sum()
                            _base = pd.merge(_base, _mrr_sum, on=[c for c in _kc if c in _mrr_sum.columns], how='left')
                        return _base

                    _client_col_vi = 'Client' if 'Client' in _vi1.columns else None

                    _levels = {}

                    # — Overall —
                    _ov1_d = {'Level': ['Overall']}
                    _ov2_d = {'Level': ['Overall']}
                    for _vc in _vi_vals:
                        if _vc == 'MRR' and _client_col_vi:
                            _ov1_d[_vc] = [_vi1.drop_duplicates(_client_col_vi)['MRR'].sum() if 'MRR' in _vi1.columns else 0]
                            _ov2_d[_vc] = [_vi2.drop_duplicates(_client_col_vi)['MRR'].sum() if 'MRR' in _vi2.columns else 0]
                        else:
                            _ov1_d[_vc] = [_vi1[_vc].sum() if _vc in _vi1.columns else 0]
                            _ov2_d[_vc] = [_vi2[_vc].sum() if _vc in _vi2.columns else 0]
                    _ov_m = _merge_delta(pd.DataFrame(_ov1_d), pd.DataFrame(_ov2_d), ['Level'], _vi_vals)
                    _ov_m.insert(1, 'Clients V1', _vi1[_client_col_vi].nunique() if _client_col_vi and _client_col_vi in _vi1.columns else 0)
                    _ov_m.insert(2, 'Clients V2', _vi2[_client_col_vi].nunique() if _client_col_vi and _client_col_vi in _vi2.columns else 0)
                    _ov_m.insert(3, 'Δ Clients', _ov_m['Clients V2'] - _ov_m['Clients V1'])
                    _levels['Overall'] = _ov_m

                    # — By POD —
                    if 'POD' in _vi1.columns:
                        _p1 = _agg_vi(_vi1, ['POD'])
                        _p2 = _agg_vi(_vi2, ['POD'])
                        if not _p1.empty and not _p2.empty:
                            _vc_p = [c for c in _vi_vals if c in _p1.columns or c in _p2.columns]
                            _pod_vm = _merge_delta(_p1, _p2, ['POD'], _vc_p)
                            if _client_col_vi and _client_col_vi in _vi1.columns:
                                _pc1 = _vi1.groupby('POD', dropna=False)[_client_col_vi].nunique().reset_index(name='Client Count V1')
                                _pc2 = _vi2.groupby('POD', dropna=False)[_client_col_vi].nunique().reset_index(name='Client Count V2')
                                _pc_m = pd.merge(_pc1, _pc2, on='POD', how='outer').fillna(0)
                                _pc_m['Δ Clients'] = _pc_m['Client Count V2'] - _pc_m['Client Count V1']
                                _pod_vm = pd.merge(_pod_vm, _pc_m, on='POD', how='left')
                            _levels['By_POD'] = _pod_vm

                    # — By Sr. Accountant —
                    _vi_sr_key = [c for c in ['POD', 'Sr. Accountant'] if c in _vi1.columns]
                    if _vi_sr_key:
                        _s1 = _agg_vi(_vi1, _vi_sr_key)
                        _s2 = _agg_vi(_vi2, _vi_sr_key)
                        if not _s1.empty and not _s2.empty:
                            _vc_s = [c for c in _vi_vals if c in _s1.columns or c in _s2.columns]
                            _sr_vm = _merge_delta(_s1, _s2, _vi_sr_key, _vc_s)
                            if _client_col_vi and _client_col_vi in _vi1.columns:
                                _sc1 = _vi1.groupby(_vi_sr_key, dropna=False)[_client_col_vi].nunique().reset_index(name='Client Count V1')
                                _sc2 = _vi2.groupby(_vi_sr_key, dropna=False)[_client_col_vi].nunique().reset_index(name='Client Count V2')
                                _sc_m = pd.merge(_sc1, _sc2, on=_vi_sr_key, how='outer').fillna(0)
                                _sc_m['Δ Clients'] = _sc_m['Client Count V2'] - _sc_m['Client Count V1']
                                _sr_vm = pd.merge(_sr_vm, _sc_m, on=_vi_sr_key, how='left')
                            _levels['By_Sr_Accountant'] = _sr_vm

                    # — By Client —
                    _vi_cli_key = [c for c in ['POD', 'Sr. Accountant', 'Record ID', 'Client']
                                   if c in _vi1.columns and c in _vi2.columns]
                    if _vi_cli_key:
                        _c1 = _agg_vi(_vi1, _vi_cli_key)
                        _c2 = _agg_vi(_vi2, _vi_cli_key)
                        if not _c1.empty and not _c2.empty:
                            _ck = [c for c in _vi_cli_key if c in _c1.columns and c in _c2.columns]
                            _vc_c = [c for c in _vi_vals if c in _c1.columns or c in _c2.columns]
                            _levels['By_Client'] = _merge_delta(_c1, _c2, _ck, _vc_c)

                    # — By Type & Subtype per Client —
                    _vi_type_key = [c for c in ['POD', 'Sr. Accountant', 'Client', 'Type', 'Subtype',
                                                 'Sub-Type', 'Sub Type'] if c in _vi1.columns]
                    if _vi_type_key:
                        _t1 = _agg_vi(_vi1, _vi_type_key)
                        _t2 = _agg_vi(_vi2, _vi_type_key)
                        if not _t1.empty and not _t2.empty:
                            _tk = [c for c in _vi_type_key if c in _t1.columns and c in _t2.columns]
                            _vc_t = [c for c in _vi_vals if c in _t1.columns or c in _t2.columns]
                            _levels['By_Type_Subtype'] = _merge_delta(_t1, _t2, _tk, _vc_t)

                # ── Build Excel export ───────────────────────────────────────
                _recon_buf = BytesIO()
                with pd.ExcelWriter(_recon_buf, engine='openpyxl') as _rw:
                    from openpyxl.styles import PatternFill, Font, Alignment
                    from openpyxl.utils import get_column_letter

                    _green_fill  = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
                    _red_fill    = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
                    _yellow_fill = PatternFill(start_color='FFEB9C', end_color='FFEB9C', fill_type='solid')
                    _hdr_font    = Font(bold=True)

                    _sheet_order = ['Overall', 'By_POD', 'By_Sr_Accountant', 'By_Client', 'By_Type_Subtype',
                                    'MRR_Forecast', 'MRR_Growth_Settings']
                    for _sname in _sheet_order:
                        if _sname not in _levels:
                            continue
                        _df_sh = _levels[_sname]
                        if _df_sh is None or _df_sh.empty:
                            continue
                        _df_sh.to_excel(_rw, sheet_name=_sname, index=False)
                        _ws = _rw.sheets[_sname]
                        # Bold + centre header row
                        for _cell in _ws[1]:
                            _cell.font = _hdr_font
                            _cell.alignment = Alignment(horizontal='center')
                        # Colour delta columns
                        for _ci, _col_hdr in enumerate(_df_sh.columns, start=1):
                            if str(_col_hdr).startswith('Δ'):
                                for _ri in range(2, _ws.max_row + 1):
                                    _cell = _ws.cell(row=_ri, column=_ci)
                                    try:
                                        _v = float(_cell.value) if _cell.value not in (None, '') else 0.0
                                        if _v > 0.001:
                                            _cell.fill = _green_fill
                                        elif _v < -0.001:
                                            _cell.fill = _red_fill
                                    except (TypeError, ValueError):
                                        pass
                        # Colour Status column
                        _status_col_idx = None
                        for _ci, _col_hdr in enumerate(_df_sh.columns, start=1):
                            if str(_col_hdr) == 'Status':
                                _status_col_idx = _ci
                                break
                        if _status_col_idx:
                            _status_fill_map = {
                                'New':     _green_fill,
                                'Removed': _red_fill,
                                'Changed': _yellow_fill,
                            }
                            for _ri in range(2, _ws.max_row + 1):
                                _cell = _ws.cell(row=_ri, column=_status_col_idx)
                                _sf = _status_fill_map.get(str(_cell.value))
                                if _sf:
                                    _cell.fill = _sf
                        # Auto-width columns
                        for _ci_w, _col_cells in enumerate(_ws.columns, start=1):
                            _max_w = max(
                                (len(str(c.value)) if c.value is not None else 0) for c in _col_cells
                            )
                            _ws.column_dimensions[get_column_letter(_ci_w)].width = min(max(_max_w + 2, 10), 50)

                # ── Show overall on page ─────────────────────────────────────
                st.success("✅ Reconciliation complete!")
                st.subheader("Overall Summary")
                if 'Overall' in _levels and not _levels['Overall'].empty:
                    st.dataframe(_levels['Overall'], use_container_width=True)

                    _ov_display = _levels['Overall']
                    _delta_cols = [c for c in _ov_display.columns if c.startswith('Δ')]
                    _pos_parts, _neg_parts = [], []
                    for _dc in _delta_cols:
                        try:
                            _dv = float(_ov_display[_dc].iloc[0])
                            if _dv > 0.001:
                                _pos_parts.append(f'**{_dc}**: +{_dv:,.2f}')
                            elif _dv < -0.001:
                                _neg_parts.append(f'**{_dc}**: {_dv:,.2f}')
                        except Exception:
                            pass
                    if _pos_parts:
                        st.markdown('🟢 ' + '  |  '.join(_pos_parts))
                    if _neg_parts:
                        st.markdown('🔴 ' + '  |  '.join(_neg_parts))

                # MRR Forecast comparison (on-page)
                if 'MRR_Forecast' in _levels and not _levels['MRR_Forecast'].empty:
                    st.subheader("📈 MRR Forecast Comparison")
                    st.caption("Forecasted MRR Growth and HC projections (M3–M7) — V1 vs V2")
                    st.dataframe(_levels['MRR_Forecast'], use_container_width=True)

                if 'MRR_Growth_Settings' in _levels and not _levels['MRR_Growth_Settings'].empty:
                    st.subheader("🔢 MRR Growth Settings Comparison")
                    st.caption("Monthly growth % used in each version")
                    st.dataframe(_levels['MRR_Growth_Settings'], use_container_width=True)

                # Download button
                st.download_button(
                    "📥 Download Full Reconciliation",
                    _recon_buf.getvalue(),
                    file_name=f"Reconciliation_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="recon_dl_btn",
                )

            except Exception as _recon_err:
                st.error(f"❌ Reconciliation failed: {_recon_err}")
                import traceback
                st.code(traceback.format_exc())

    _recon_fragment()

# ==========================================
# TAB: ACTUAL HOURS DISTRIBUTION
# ==========================================
with tab_actual_hours:
    st.header("📊 Actual Hours Distribution")
    st.caption(
        "Upload a Volume Input file to see actual capacity hours distributed by role, "
        "based on **Proc Role** (processing hours) and **Rev Role** (reviewing hours)."
    )

    @st.fragment
    def _actual_hours_fragment():
        _ah_file = st.file_uploader(
            "📂 Upload Volume Input file (.xlsx)",
            type=["xlsx"],
            key="ah_vi_upload",
            label_visibility="collapsed",
        )
        st.caption("📂 Upload Volume Input file (.xlsx)")

        if _ah_file is None:
            st.info("Upload a Volume Input file above to generate the hours distribution.")
            return

        try:
            _ah_raw = pd.read_excel(_ah_file, sheet_name=0)
        except Exception as _ae:
            st.error(f"❌ Could not read file: {_ae}")
            return

        _ah_raw.columns = _ah_raw.columns.str.strip()

        # Normalise column names to standard form
        _ah_raw = _ah_raw.rename(columns={
            'client_name': 'Client',
            'type':        'Type',
            'subtype':     'Subtype',
        })

        # Validate required columns
        _ah_required = ['Proc Role', 'Rev Role', 'Capacity Processing Hours', 'Capacity reviewing hours']
        _ah_missing = [c for c in _ah_required if c not in _ah_raw.columns]
        if _ah_missing:
            st.error(f"❌ Missing required columns: {_ah_missing}")
            return

        # Coerce numeric
        for _nc in ['Capacity Processing Hours', 'Capacity reviewing hours', 'MRR']:
            if _nc in _ah_raw.columns:
                _ah_raw[_nc] = pd.to_numeric(_ah_raw[_nc], errors='coerce').fillna(0.0)

        _ah_key_cols = [c for c in ['POD', 'Sr. Accountant', 'Client'] if c in _ah_raw.columns]
        _ah_has_mrr  = 'MRR' in _ah_raw.columns and 'Client' in _ah_raw.columns

        # ── Build attribution: split each row into two — one for proc, one for rev ──
        # Proc side: role = Proc Role, hours = Capacity Processing Hours
        _proc_cols = _ah_key_cols + ['Proc Role', 'Capacity Processing Hours']
        _proc_side = _ah_raw[[c for c in _proc_cols if c in _ah_raw.columns]].copy()
        _proc_side = _proc_side.rename(columns={
            'Proc Role': 'Role',
            'Capacity Processing Hours': 'Hours',
        })
        _proc_side['Source'] = 'Processing'

        # Rev side: role = Rev Role, hours = Capacity reviewing hours (zero-rev rows still included)
        _rev_cols = _ah_key_cols + ['Rev Role', 'Capacity reviewing hours']
        _rev_side = _ah_raw[[c for c in _rev_cols if c in _ah_raw.columns]].copy()
        _rev_side  = _rev_side.rename(columns={
            'Rev Role': 'Role',
            'Capacity reviewing hours': 'Hours',
        })
        _rev_side['Source'] = 'Reviewing'

        _combined = pd.concat([_proc_side, _rev_side], ignore_index=True)
        _combined['Hours'] = pd.to_numeric(_combined['Hours'], errors='coerce').fillna(0.0)
        # Drop zero-hour rows to keep aggregations clean
        _combined = _combined[_combined['Hours'] > 0].copy()

        # Role order
        _all_roles = sorted(_combined['Role'].dropna().unique().tolist())

        # MRR lookup: one MRR per client (not duplicated across rows)
        if _ah_has_mrr:
            _mrr_lkp = (
                _ah_raw
                .drop_duplicates('Client')
                [[c for c in _ah_key_cols + ['MRR'] if c in _ah_raw.columns]]
                .copy()
            )
        else:
            _mrr_lkp = pd.DataFrame()

        # FTE base hours / month
        _fte_base = 160.0

        # ── Helper: build pivot (group_cols × Role) with totals ─────────────────
        def _build_role_pivot(df, group_cols):
            _gc = [c for c in group_cols if c in df.columns]
            if not _gc:
                return pd.DataFrame()

            # If a role value shares a name with a group key (e.g. 'Sr. Accountant' is both
            # a key column and a role type), rename the role value to 'X (Role)' to avoid
            # duplicate columns after pivot_table + reset_index.
            _colliding = set(df['Role'].dropna().unique()) & set(_gc)
            _role_rename = {r: f'{r} (Role)' for r in _colliding}
            _df_piv = df.copy()
            if _role_rename:
                _df_piv['Role'] = _df_piv['Role'].replace(_role_rename)

            # Updated role list for this pivot
            _all_roles_piv = [_role_rename.get(r, r) for r in _all_roles]

            _grp = (
                _df_piv.groupby(_gc + ['Role'], as_index=False, dropna=False)['Hours']
                .sum()
            )
            _piv = _grp.pivot_table(
                index=_gc, columns='Role', values='Hours',
                aggfunc='sum', fill_value=0,
            ).reset_index()
            _piv.columns.name = None

            _role_cols_piv = [c for c in _piv.columns if c not in _gc]
            # Ensure every known role has a column (fill absent ones with 0)
            for _r in _all_roles_piv:
                if _r not in _piv.columns:
                    _piv[_r] = 0.0
            _role_cols_piv = [c for c in _all_roles_piv if c in _piv.columns]

            _piv['Total Hours'] = _piv[_role_cols_piv].sum(axis=1)
            _piv['Total FTEs']  = (_piv['Total Hours'] / _fte_base).round(3)
            for _r in _role_cols_piv:
                _piv[f'{_r} FTE'] = (_piv[_r] / _fte_base).round(3)

            # Column order: group keys | role hours | Total Hours | Total FTEs | role FTEs
            _col_order = (
                _gc
                + _role_cols_piv
                + ['Total Hours', 'Total FTEs']
                + [f'{_r} FTE' for _r in _role_cols_piv]
            )
            _piv = _piv[[c for c in _col_order if c in _piv.columns]]

            # Append a TOTAL row
            _tot = {c: '' for c in _piv.columns}
            for _nc in _piv.columns:
                if _nc not in _gc:
                    try:
                        _tot[_nc] = round(_piv[_nc].sum(), 3)
                    except Exception:
                        _tot[_nc] = ''
            if _gc:
                _tot[_gc[0]] = '>>> TOTAL'
            _piv = pd.concat([_piv, pd.DataFrame([_tot])], ignore_index=True)
            return _piv

        # ── Top-level metrics ────────────────────────────────────────────────────
        _total_hrs      = _combined['Hours'].sum()
        _total_clients  = _ah_raw['Client'].nunique() if 'Client' in _ah_raw.columns else 0
        _total_mrr      = _mrr_lkp['MRR'].sum() if not _mrr_lkp.empty else 0
        _total_fte      = _total_hrs / _fte_base

        _cm1, _cm2, _cm3, _cm4 = st.columns(4)
        _cm1.metric("Total Hours",     f"{_total_hrs:,.1f}")
        _cm2.metric("Total FTEs",      f"{_total_fte:,.2f}")
        _cm3.metric("Unique Clients",  f"{_total_clients:,}")
        if _ah_has_mrr:
            _cm4.metric("Total MRR",   f"${_total_mrr:,.0f}")

        st.divider()

        # ── Sub-tabs ─────────────────────────────────────────────────────────────
        _ah_t_overall, _ah_t_pod, _ah_t_cli = st.tabs([
            "🌎 Overall", "🏷️ By POD", "🏢 By Client",
        ])

        # ── Overall ──────────────────────────────────────────────────────────────
        with _ah_t_overall:
            st.write("### Hours & FTEs by Role")

            _ov_role = (
                _combined.groupby('Role', as_index=False, dropna=False)['Hours']
                .sum()
                .sort_values('Hours', ascending=False)
            )
            _ov_role['FTEs']       = (_ov_role['Hours'] / _fte_base).round(3)
            _ov_role['% of Total'] = (_ov_role['Hours'] / _ov_role['Hours'].sum() * 100).round(1)

            _ov_total_row = pd.DataFrame([{
                'Role':        '>>> TOTAL',
                'Hours':       round(_ov_role['Hours'].sum(), 2),
                'FTEs':        round(_ov_role['FTEs'].sum(), 3),
                '% of Total':  100.0,
            }])
            _ov_display = pd.concat([_ov_role, _ov_total_row], ignore_index=True)
            st.dataframe(_ov_display, use_container_width=True, hide_index=True)

            st.write("### Processing vs Reviewing Split by Role")
            _src_grp = (
                _combined.groupby(['Source', 'Role'], as_index=False, dropna=False)['Hours']
                .sum()
            )
            _src_piv = _src_grp.pivot_table(
                index='Role', columns='Source', values='Hours',
                aggfunc='sum', fill_value=0,
            ).reset_index()
            _src_piv.columns.name = None
            _proc_c = 'Processing' if 'Processing' in _src_piv.columns else None
            _rev_c  = 'Reviewing'  if 'Reviewing'  in _src_piv.columns else None
            _src_piv['Total'] = (
                (_src_piv[_proc_c] if _proc_c else 0)
                + (_src_piv[_rev_c] if _rev_c else 0)
            )
            _src_piv = _src_piv.sort_values('Total', ascending=False)
            _src_tot = {c: '' for c in _src_piv.columns}
            _src_tot['Role'] = '>>> TOTAL'
            for _sc in ([_proc_c] if _proc_c else []) + ([_rev_c] if _rev_c else []) + ['Total']:
                try:
                    _src_tot[_sc] = round(_src_piv[_sc].sum(), 2)
                except Exception:
                    pass
            _src_piv = pd.concat([_src_piv, pd.DataFrame([_src_tot])], ignore_index=True)
            st.dataframe(_src_piv, use_container_width=True, hide_index=True)

        # ── By POD ───────────────────────────────────────────────────────────────
        with _ah_t_pod:
            if 'POD' not in _combined.columns:
                st.info("No POD column found in the file.")
            else:
                st.write("### Hours by POD × Role")
                _pod_piv = _build_role_pivot(_combined, ['POD'])
                if not _pod_piv.empty:
                    st.dataframe(_pod_piv, use_container_width=True, hide_index=True)

        # ── By Client ─────────────────────────────────────────────────────────────
        with _ah_t_cli:
            _cli_key_ah = [c for c in ['POD', 'Sr. Accountant', 'Client'] if c in _combined.columns]
            if not _cli_key_ah:
                st.info("No Client column found in the file.")
            else:
                st.write("### Hours by Client × Role")
                _cli_piv = _build_role_pivot(_combined, _cli_key_ah)

                # Join MRR at client level
                if not _mrr_lkp.empty and not _cli_piv.empty:
                    _mrr_join_key = [c for c in _cli_key_ah if c in _mrr_lkp.columns]
                    _cli_piv = pd.merge(_cli_piv, _mrr_lkp[_mrr_join_key + ['MRR']], on=_mrr_join_key, how='left')

                # Reorder columns using actual pivot output — avoids duplicate-column issues
                # when a role name (e.g. 'Sr. Accountant') matches a group key column name.
                if not _cli_piv.empty:
                    _fixed = set(_cli_key_ah) | {'MRR', 'Total Hours', 'Total FTEs'}
                    _cli_role_hrs = [c for c in _cli_piv.columns if c not in _fixed and not c.endswith(' FTE')]
                    _cli_fte_cols = [c for c in _cli_piv.columns if c.endswith(' FTE') and c not in _fixed]
                    _cli_col_ord  = (
                        _cli_key_ah
                        + (['MRR'] if 'MRR' in _cli_piv.columns else [])
                        + _cli_role_hrs
                        + ['Total Hours', 'Total FTEs']
                        + _cli_fte_cols
                    )
                    _cli_piv = _cli_piv[[c for c in _cli_col_ord if c in _cli_piv.columns]]

                if not _cli_piv.empty:
                    st.dataframe(_cli_piv, use_container_width=True, hide_index=True,
                                 height=min(800, len(_cli_piv) * 35 + 38))

        # ── Export ────────────────────────────────────────────────────────────────
        st.divider()
        if st.button("📥 Export to Excel", key="ah_export_btn", type="secondary"):
            _ah_exp_buf = BytesIO()
            with pd.ExcelWriter(_ah_exp_buf, engine='openpyxl') as _ah_xw:
                from openpyxl.styles import PatternFill, Font, Alignment
                from openpyxl.utils import get_column_letter

                _hdr_font   = Font(bold=True)
                _total_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')
                _fte_fill   = PatternFill(start_color='EBF1DE', end_color='EBF1DE', fill_type='solid')

                def _write_sheet(df, sheet_name):
                    if df is None or df.empty:
                        return
                    df.to_excel(_ah_xw, sheet_name=sheet_name, index=False)
                    _ws = _ah_xw.sheets[sheet_name]
                    # Bold header
                    for _cell in _ws[1]:
                        _cell.font = _hdr_font
                        _cell.alignment = Alignment(horizontal='center')
                    # Highlight TOTAL rows
                    for _ri in range(2, _ws.max_row + 1):
                        _cv = _ws.cell(row=_ri, column=1).value
                        if str(_cv).startswith('>>>'):
                            for _ci in range(1, _ws.max_column + 1):
                                _ws.cell(row=_ri, column=_ci).fill = _total_fill
                                _ws.cell(row=_ri, column=_ci).font = Font(bold=True)
                    # Highlight FTE columns
                    for _ci, _ch in enumerate(df.columns, start=1):
                        if 'FTE' in str(_ch):
                            for _ri in range(1, _ws.max_row + 1):
                                _ws.cell(row=_ri, column=_ci).fill = _fte_fill
                    # Auto-width
                    for _ci_w, _col_cells in enumerate(_ws.columns, start=1):
                        _max_w = max((len(str(c.value)) if c.value is not None else 0) for c in _col_cells)
                        _ws.column_dimensions[get_column_letter(_ci_w)].width = min(max(_max_w + 2, 10), 40)

                # Overall role summary
                _write_sheet(_ov_display, 'Overall_by_Role')

                # Proc vs Rev split
                _write_sheet(_src_piv, 'Proc_vs_Rev_Split')

                # By POD
                if 'POD' in _combined.columns:
                    _write_sheet(_build_role_pivot(_combined, ['POD']), 'By_POD')

                # By Client (with MRR)
                _cli_k2 = [c for c in ['POD', 'Sr. Accountant', 'Client'] if c in _combined.columns]
                if _cli_k2:
                    _cli_exp = _build_role_pivot(_combined, _cli_k2)
                    if not _mrr_lkp.empty and not _cli_exp.empty:
                        _mj2 = [c for c in _cli_k2 if c in _mrr_lkp.columns]
                        _cli_exp = pd.merge(_cli_exp, _mrr_lkp[_mj2 + ['MRR']], on=_mj2, how='left')
                    _write_sheet(_cli_exp, 'By_Client')

                # Raw attribution (proc + rev rows)
                _raw_export = _combined.copy()
                _write_sheet(_raw_export, 'Raw_Attribution')

            st.download_button(
                "📥 Download Hours Distribution",
                _ah_exp_buf.getvalue(),
                file_name=f"ActualHoursDistribution_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="ah_dl_btn",
            )

    _actual_hours_fragment()
