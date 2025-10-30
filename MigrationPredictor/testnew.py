# appcode.py
# Full integrated stacked migration predictor + delta-based training + dynamic macro↔migration coupling + Dash UI
# Save and run: python appcode.py
# Requirements:
# pip install pandas numpy scikit-learn xgboost lightgbm plotly dash pycountry

import os
import math
import pickle
import time
from pathlib import Path
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
import pycountry

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import StackingRegressor

import xgboost as xgb

# optional LightGBM
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

# Dash / Plotly
from dash import Dash, dcc, html, Input, Output, State
import plotly.graph_objects as go

# -------------------------
# USER PATHS - update if needed
# -------------------------
BILAT_FILE = r"C:\Users\Tsar Aster17\Downloads\bilat_mig.csv"
COUNTRIES_FILE = r"C:\Users\Tsar Aster17\Downloads\countries.csv"

# Optional cleaned macro CSVs (provide cleaned World Bank or OWID style files)
CLEANED_DIR = r"C:\Users\Tsar Aster17\PycharmProjects\MigrationPredictor\cleaned"
CLEAN_GDP = os.path.join(CLEANED_DIR, "gdp_clean.csv")
CLEAN_GDP_PC = os.path.join(CLEANED_DIR, "gdp_percap_clean.csv")
CLEAN_POP = os.path.join(CLEANED_DIR, "population_clean.csv")
CLEAN_EDU = os.path.join(CLEANED_DIR, "education_clean.csv")
CLEAN_UNEMP = os.path.join(CLEANED_DIR, "unemployment_clean.csv")
CLEAN_EMP_SECTOR = os.path.join(CLEANED_DIR, "employment_clean.csv")

# Cache / artifacts
CACHE_DIR = Path(".cache_migration")
CACHE_DIR.mkdir(exist_ok=True)
STACKED_MODEL_FILE = CACHE_DIR / "stacked_migration_model.pkl"
MODEL_META_FILE = CACHE_DIR / "stacked_model_meta.pkl"   # metadata (feature names + target scale)
MACRO_MODELS_FILE = CACHE_DIR / "macro_models.pkl"
MACRO_FUTURE_FILE = CACHE_DIR / "macro_future_preds.pkl"
QUARTERLY_PRED_FILE = CACHE_DIR / "predictions_quarterly_2026_2050.pkl"

# Simulation horizon
START_YEAR = 2026
END_YEAR = 2050
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# UI / behavior
TOP_K_ARROWS = 5

# Stacking
STACK_CV = 3

# -------------------------
# Utilities
# -------------------------
def safe_print(*args, **kwargs):
    print(*args, **kwargs, flush=True)

def iso2_to_iso3(iso2):
    if pd.isna(iso2): return None
    try:
        return pycountry.countries.get(alpha_2=str(iso2).strip()).alpha_3
    except Exception:
        return None

def normalize_macro_df(df):
    """
    Normalize macro DataFrame into (ISO3, year, value) if possible.
    Returns DataFrame with columns ['ISO3','year','value'] or None
    """
    dfc = df.copy()
    cols = list(dfc.columns)
    cols_low = [c.lower() for c in cols]
    # World Bank wide format detection
    if "country code" in cols_low or "countrycode" in cols_low:
        code_col = None
        for c in cols:
            if c.lower() in ("country code","countrycode"):
                code_col = c
                break
        yearcols = [c for c in cols if str(c).strip().isdigit()]
        if code_col and yearcols:
            long = dfc.melt(id_vars=[code_col], value_vars=yearcols, var_name="year", value_name="value")
            long = long.rename(columns={code_col:"ISO3"})
            long['year'] = pd.to_numeric(long['year'], errors='coerce')
            return long[['ISO3','year','value']].dropna(subset=['ISO3','year'])
    # OWID / long
    iso_candidates = [c for c in cols if c.lower() in ("iso3","iso","code","country code","country_code")]
    year_candidate = next((c for c in cols if c.lower()=='year'), None)
    if iso_candidates and year_candidate:
        iso_col = iso_candidates[0]
        # find numeric value column
        value_col = next((c for c in cols if c not in (iso_col, year_candidate) and pd.api.types.is_numeric_dtype(dfc[c])), None)
        if value_col:
            out = dfc[[iso_col, year_candidate, value_col]].rename(columns={iso_col:'ISO3', year_candidate:'year', value_col:'value'})
            out['ISO3'] = out['ISO3'].astype(str)
            return out[['ISO3','year','value']].dropna(subset=['ISO3','year'])
    # fallback wide: pick non-year column as ISO, year columns are digit strings
    yearcols = [c for c in cols if str(c).strip().isdigit()]
    if yearcols and len(dfc.columns) > len(yearcols):
        id_col = [c for c in cols if c not in yearcols][0]
        long = dfc.melt(id_vars=[id_col], value_vars=yearcols, var_name='year', value_name='value')
        long = long.rename(columns={id_col:'ISO3'})
        long['year'] = pd.to_numeric(long['year'], errors='coerce')
        return long[['ISO3','year','value']].dropna(subset=['ISO3','year'])
    return None

# -------------------------
# 1) Load base datasets
# -------------------------
safe_print("Loading countries/centroids...")
if not os.path.exists(COUNTRIES_FILE):
    raise FileNotFoundError(f"countries file missing at {COUNTRIES_FILE}")
centroids = pd.read_csv(COUNTRIES_FILE)
safe_print("centroids columns:", list(centroids.columns))

if 'ISO' not in centroids.columns:
    raise ValueError("countries.csv must include 'ISO' column (alpha-2).")
if 'latitude' not in centroids.columns or 'longitude' not in centroids.columns:
    raise ValueError("countries.csv must include 'latitude' and 'longitude' columns.")

centroids['ISO3'] = centroids['ISO'].apply(iso2_to_iso3)
centroids = centroids.dropna(subset=['ISO3']).copy()
centroids['ISO3'] = centroids['ISO3'].astype(str)

# map ISO3 -> (lat, lon) (also keep a DataFrame lookup)
country_coords = {}
for _, r in centroids.iterrows():
    iso3 = str(r['ISO3'])
    try:
        country_coords[iso3] = (float(r['latitude']), float(r['longitude']))
    except Exception:
        continue
safe_print(f"Mapped {len(country_coords)} countries with coords")

# bilateral migration
safe_print("Loading bilateral migration data...")
if not os.path.exists(BILAT_FILE):
    raise FileNotFoundError(f"bilat file missing at {BILAT_FILE}")
bilat = pd.read_csv(BILAT_FILE)
safe_print("bilat columns:", list(bilat.columns))
safe_print("bilat rows:", len(bilat))

if 'orig' not in bilat.columns or 'dest' not in bilat.columns:
    raise ValueError("bilat CSV must include 'orig' and 'dest' columns.")
bilat['orig'] = bilat['orig'].astype(str).str.upper().str.strip()
bilat['dest'] = bilat['dest'].astype(str).str.upper().str.strip()

# -------------------------
# 2) Load cleaned macro CSVs (if present) and normalize
# -------------------------
safe_print("Loading cleaned macros (if available)...")
macro_paths = {
    'gdp': CLEAN_GDP,
    'gdp_percap': CLEAN_GDP_PC,
    'population': CLEAN_POP,
    'education': CLEAN_EDU,
    'unemployment': CLEAN_UNEMP,
    'employment_sector': CLEAN_EMP_SECTOR
}
macro_dfs = {}
for name, path in macro_paths.items():
    if path and os.path.exists(path):
        try:
            df = pd.read_csv(path, low_memory=False)
            norm = normalize_macro_df(df)
            if norm is None:
                safe_print(f"Warning: Could not normalize {path}; skipping {name}")
                continue
            norm['ISO3'] = norm['ISO3'].astype(str).str.upper().str.strip()
            norm['year'] = pd.to_numeric(norm['year'], errors='coerce').astype(int)
            norm = norm.dropna(subset=['ISO3','year']).copy()
            macro_dfs[name] = norm
            safe_print(f"Loaded macro '{name}' rows: {len(norm)}")
        except Exception as e:
            safe_print(f"Failed to load macro {name} from {path}: {e}")
    else:
        safe_print(f"Macro file not found for {name}: {path}")

# -------------------------
# Helper: build delta-series for a numeric time series DataFrame
# -------------------------
def build_deltas_from_series(df_series, key_col='ISO3', year_col='year', value_col='value'):
    """
    df_series: DataFrame with columns [key_col, year_col, value_col]
    Returns: DataFrame of deltas with columns [key_col, year_col, value_col, delta, delta_year_prev]
    where delta = value(t) - value(t-1), and year_col keeps the 't' year.
    Rows where predecessor missing are dropped.
    """
    out_rows = []
    for key, g in df_series.groupby(key_col):
        g = g.sort_values(year_col).reset_index(drop=True)
        if len(g) < 2:
            continue
        for i in range(1, len(g)):
            prev = g.loc[i-1]
            cur = g.loc[i]
            if pd.isna(prev[value_col]) or pd.isna(cur[value_col]):
                continue
            delta = float(cur[value_col]) - float(prev[value_col])
            out_rows.append({key_col: key, year_col: int(cur[year_col]), value_col: float(cur[value_col]), 'prev_year': int(prev[year_col]), 'prev_value': float(prev[value_col]), 'delta': delta})
    if len(out_rows)==0:
        return pd.DataFrame(columns=[key_col, year_col, value_col, 'prev_year', 'prev_value', 'delta'])
    return pd.DataFrame(out_rows)

# -------------------------
# 3) Train macro forecasters using deltas (per-country RF) and build future baseline forecasts (cached)
# -------------------------
if MACRO_FUTURE_FILE.exists() and MACRO_MODELS_FILE.exists():
    safe_print("Loading cached macro models & future preds...")
    with open(MACRO_MODELS_FILE, "rb") as f:
        macro_models = pickle.load(f)
    with open(MACRO_FUTURE_FILE, "rb") as f:
        macro_future_preds = pickle.load(f)
else:
    safe_print("Training macro per-country forecasters (delta-based) and building future baseline forecasts (this may take a while)...")
    macro_models = {}
    macro_future_preds = {}

    for name, df in macro_dfs.items():
        safe_print("Processing macro:", name)
        macro_models[name] = {}
        preds = {}
        # build delta series for this macro (per country)
        delta_df = build_deltas_from_series(df, key_col='ISO3', year_col='year', value_col='value')
        # For each ISO, train a delta predictor if enough deltas (>=2 deltas)
        for iso, grp in delta_df.groupby('ISO3'):
            grp = grp.sort_values('year')
            if len(grp) >= 2:
                # features: year (predict delta for that year based on year & optionally prev_value)
                # We'll use [year, prev_value] as features for delta prediction
                X = grp[['year', 'prev_value']].values
                y = grp['delta'].values
                years = grp['year'].values
                # recency weight: more recent year -> higher weight (scale 0.5..1.5)
                w = 0.5 + (years - years.min()) / max(1, (years.max() - years.min()))  # 0.5..1.5
                # To apply weighting robustly, we resample with probabilities proportional to w
                probs = w / w.sum()
                # produce a weighted-sampled dataset of same size
                rng = np.random.default_rng(42)
                idxs = rng.choice(np.arange(len(X)), size=len(X), replace=True, p=probs)
                X_res = X[idxs]
                y_res = y[idxs]
                rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                try:
                    rf.fit(X_res, y_res)
                    macro_models[name][iso] = rf
                except Exception:
                    # fallback to unweighted fit on original
                    try:
                        rf.fit(X, y)
                        macro_models[name][iso] = rf
                    except Exception:
                        continue
        # Now produce baseline forecasts for each iso and year in horizon by predicting deltas and accumulating from last observed
        for iso in list(centroids['ISO3'].unique()):
            # get last observed value for iso in df if present
            sub = df[df['ISO3']==iso].sort_values('year', ascending=False)
            if len(sub) > 0:
                last_year = int(sub.iloc[0]['year'])
                last_value = float(sub.iloc[0]['value'])
            else:
                last_year = None
                last_value = np.nan

            # If we have a trained delta model for iso, we forecast year-by-year deltas from last_year+1 to END_YEAR,
            # else fallback to last observed value (carry forward)
            if iso in macro_models[name] and last_year is not None:
                cur_val = last_value
                for year in range(last_year+1, END_YEAR+1):
                    # feature for delta model: year and prev_value
                    Xf = np.array([[year, cur_val]])
                    try:
                        pred_delta = float(macro_models[name][iso].predict(Xf)[0])
                    except Exception:
                        pred_delta = 0.0
                    cur_val = cur_val + pred_delta
                    if year >= START_YEAR:
                        preds[(iso, year)] = cur_val
                # also ensure we fill START_YEAR if last_year >= START_YEAR
                for year in range(START_YEAR, min(last_year+1, END_YEAR+1)):
                    # if last observed covers START_YEAR or beyond, take observed or expected
                    if (iso, year) not in preds:
                        if len(sub)>0 and int(sub.iloc[0]['year']) >= year:
                            v = df[(df['ISO3']==iso) & (df['year']==year)]['value']
                            if len(v)>0:
                                preds[(iso, year)] = float(v.iloc[0])
                            else:
                                # fallback to last_value
                                preds[(iso, year)] = last_value
            else:
                # fallback: for all years in horizon use last observed if available, else NaN
                for year in range(START_YEAR, END_YEAR+1):
                    if not np.isnan(last_value):
                        preds[(iso, year)] = last_value
                    else:
                        preds[(iso, year)] = np.nan

        macro_future_preds[name] = preds
        safe_print(f"Macro {name} baseline preds created (models for {len(macro_models[name])} countries).")

    # cache them
    with open(MACRO_MODELS_FILE, "wb") as f:
        pickle.dump(macro_models, f)
    with open(MACRO_FUTURE_FILE, "wb") as f:
        pickle.dump(macro_future_preds, f)
    safe_print("Saved macro models & future preds.")

# -------------------------
# 4) Prepare migration model features & delta-based training dataset
# -------------------------
safe_print("Preparing migration model features and delta training set...")
base_candidates = ['year0','sd_drop_neg','sd_rev_neg','da_min_open','da_min_closed','da_pb_closed']
base_feats = [c for c in base_candidates if c in bilat.columns]
safe_print("Base features used:", base_feats)

# ensure numeric columns are numeric where possible
for c in base_feats + ['mig_rate']:
    if c in bilat.columns:
        bilat[c] = pd.to_numeric(bilat[c], errors='coerce')

# create categorical codes for origin/destination (stable codes)
bilat['orig_code'] = bilat['orig'].astype('category').cat.codes
bilat['dest_code'] = bilat['dest'].astype('category').cat.codes

# Add seasonal placeholder columns for historic rows (neutral)
if 'quarter_sin' not in bilat.columns:
    bilat['quarter_sin'] = 0.0
if 'quarter_cos' not in bilat.columns:
    bilat['quarter_cos'] = 1.0

# Build delta dataset for migration rate and supporting features:
# For each (orig,dest) sorted by year0, compute delta of target and delta of numeric supporting stats.
delta_rows = []
pair_groups = bilat.groupby(['orig','dest'])
for (orig, dest), grp in pair_groups:
    g = grp.sort_values('year0').reset_index(drop=True)
    if len(g) < 2:
        continue
    for i in range(1, len(g)):
        prev = g.loc[i-1]
        cur = g.loc[i]
        # require mig_rate for both
        if pd.isna(prev.get('mig_rate')) or pd.isna(cur.get('mig_rate')):
            continue
        row = {}
        row['orig'] = orig
        row['dest'] = dest
        row['year'] = int(cur['year0'])
        row['prev_year'] = int(prev['year0'])
        # delta target
        row['delta_mig_rate'] = float(cur['mig_rate']) - float(prev['mig_rate'])
        # include delta of supporting features where numeric and available
        for f in base_feats:
            a = prev.get(f, np.nan)
            b = cur.get(f, np.nan)
            if pd.isna(a) or pd.isna(b):
                row[f"_delta_{f}"] = np.nan
            else:
                row[f"_delta_{f}"] = float(b) - float(a)
        # include categorical codes from current row (we keep orig_code/dest_code for identification)
        row['orig_code'] = int(cur['orig_code']) if 'orig_code' in cur else -1
        row['dest_code'] = int(cur['dest_code']) if 'dest_code' in cur else -1
        # attach historical macro values for prev and cur where possible (use macro_dfs)
        good = True
        for mname, df_macro in macro_dfs.items():
            # get value for prev year and cur year
            val_prev = df_macro[(df_macro['ISO3']==orig) & (df_macro['year']==int(prev['year0']))]['value']
            val_cur = df_macro[(df_macro['ISO3']==orig) & (df_macro['year']==int(cur['year0']))]['value']
            if len(val_prev)>0 and len(val_cur)>0:
                row[f"_delta_macro_{mname}"] = float(val_cur.iloc[0]) - float(val_prev.iloc[0])
            else:
                # If either missing, drop this delta row (user wanted missing-data-dropped behavior)
                good = False
                break
        if not good:
            continue
        delta_rows.append(row)

delta_df = pd.DataFrame(delta_rows)
safe_print("Constructed delta training rows:", len(delta_df))

# Build training X,y from delta_df
# Drop rows with any NaN in feature columns
if len(delta_df) == 0:
    raise RuntimeError("After building deltas there are no training rows. Check input data.")

# choose features: delta of base_feats, delta of macros, plus orig_code/dest_code (categorical)
feat_cols = []
for f in base_feats:
    feat_cols.append(f"_delta_{f}")
for mname in macro_dfs.keys():
    feat_cols.append(f"_delta_macro_{mname}")
feat_cols += ['orig_code','dest_code']

# drop rows with NaN in any of the features
delta_df = delta_df.dropna(subset=feat_cols + ['delta_mig_rate']).reset_index(drop=True)
safe_print("Delta training rows after dropping missing:", len(delta_df))

# create X,y
X_delta = delta_df[feat_cols].astype(float).fillna(0.0)
y_delta = delta_df['delta_mig_rate'].astype(float)

# recency weighting: weight deltas closer to present heavier
years = delta_df['year'].values
yr_min = years.min()
yr_max = years.max()
if yr_max == yr_min:
    weights = np.ones(len(years))
else:
    # linear mapping to 0.5..1.5 (recent years -> closer to 1.5)
    weights = 0.5 + (years - yr_min) / (yr_max - yr_min)
# normalize to probabilities
probs = weights / weights.sum()

# To incorporate weighting robustly for stacking, resample training rows according to probs
rng = np.random.default_rng(42)
resample_idxs = rng.choice(np.arange(len(X_delta)), size=len(X_delta), replace=True, p=probs)
X_resampled = X_delta.iloc[resample_idxs].reset_index(drop=True)
y_resampled = y_delta.iloc[resample_idxs].reset_index(drop=True)

# Now build stacked model (we predict delta_mig_rate)
def load_model_and_meta():
    if STACKED_MODEL_FILE.exists() and MODEL_META_FILE.exists():
        try:
            with open(STACKED_MODEL_FILE, "rb") as f:
                mdl = pickle.load(f)
            with open(MODEL_META_FILE, "rb") as f:
                meta = pickle.load(f)
            return mdl, meta
        except Exception as e:
            safe_print("Warning: failed to load cached model or meta:", e)
            return None, None
    return None, None

def save_model_and_meta(mdl, feature_list, target_scale_flag):
    with open(STACKED_MODEL_FILE, "wb") as f:
        pickle.dump(mdl, f)
    feature_list_unique = list(dict.fromkeys(list(feature_list)))
    meta = {'feature_cols': feature_list_unique, 'target_scale': int(target_scale_flag)}
    with open(MODEL_META_FILE, "wb") as f:
        pickle.dump(meta, f)

stack_model, model_meta = load_model_and_meta()

need_retrain = False
if stack_model is not None and model_meta is not None:
    trained_cols = model_meta.get('feature_cols', [])
    set_trained = set([str(c) for c in trained_cols])
    set_current = set([str(c) for c in X_resampled.columns.tolist()])
    if set_trained != set_current:
        safe_print("Cached stacked model feature set differs from current feature set. Will retrain.")
        need_retrain = True
else:
    need_retrain = True

if need_retrain:
    safe_print("Building stacked ensemble (RF, XGB, HistGB, optional LGB) and training on deltas — this may be slow...")
    estimators = []
    rf_pipe = make_pipeline(SimpleImputer(strategy='mean'), RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    estimators.append(('rf', rf_pipe))
    xgb_pipe = make_pipeline(SimpleImputer(strategy='mean'), xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0))
    estimators.append(('xgb', xgb_pipe))
    hgb_pipe = make_pipeline(SimpleImputer(strategy='mean'), HistGradientBoostingRegressor(max_iter=200, random_state=42))
    estimators.append(('hgb', hgb_pipe))
    if HAS_LGB:
        lgb_pipe = make_pipeline(SimpleImputer(strategy='mean'), lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42))
        estimators.append(('lgb', lgb_pipe))
        safe_print("LightGBM included in stack.")
    else:
        safe_print("LightGBM not available; skipped.")

    final_est = make_pipeline(SimpleImputer(strategy='mean'), xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0))
    stack_model = StackingRegressor(estimators=estimators, final_estimator=final_est, cv=STACK_CV, n_jobs=-1, passthrough=False)

    safe_print("Fitting stacked model on delta dataset rows:", X_resampled.shape)
    stack_model.fit(X_resampled.fillna(0.0), y_resampled.fillna(0.0))

    # target_scale logic: our stacked model predicts deltas (same units as mig_rate),
    # infer whether mig_rate historically was percent-based by median absolute mig_rate magnitude
    median_abs_y_orig = float(np.median(np.abs(bilat['mig_rate'].dropna().values))) if 'mig_rate' in bilat.columns else 0.0
    if median_abs_y_orig > 1.5:
        target_scale = 100
    else:
        target_scale = 1

    save_model_and_meta(stack_model, X_resampled.columns.tolist(), target_scale)
    model_meta = {'feature_cols': X_resampled.columns.tolist(), 'target_scale': target_scale}
    safe_print("Saved stacked delta model to", STACKED_MODEL_FILE, "(target_scale=", target_scale, ")")
else:
    safe_print("Loaded cached stacked migration delta model and metadata.")

# convenience: trained_feature_order and target_scale
trained_feature_order = None
target_scale = 1
if MODEL_META_FILE.exists():
    try:
        with open(MODEL_META_FILE, "rb") as f:
            meta = pickle.load(f)
        trained_feature_order = meta.get('feature_cols', None)
        if trained_feature_order is not None:
            trained_feature_order = list(dict.fromkeys(trained_feature_order))
        target_scale = int(meta.get('target_scale', 1))
    except Exception:
        trained_feature_order = None
        target_scale = 1

safe_print("Model target_scale:", target_scale)

# -------------------------
# 6) Coupled dynamic simulation across quarters (with quarterly interpolation of macro series)
# -------------------------
expected_keys = [f"{q} {y}" for y in range(START_YEAR, END_YEAR+1) for q in QUARTERS]
regen = False
if QUARTERLY_PRED_FILE.exists():
    safe_print("Found cached quarterly predictions; loading...")
    with open(QUARTERLY_PRED_FILE, "rb") as f:
        all_predictions = pickle.load(f)
    missing = [k for k in expected_keys if k not in all_predictions]
    if missing:
        safe_print("Cached predictions incomplete; regenerating all forecasts.")
        regen = True
else:
    regen = True

def interp_quarterly(value_year, value_next_year, quarter_index):
    """
    Interpolate quarterly value inside a year.
    quarter_index: 1..4 (Q1..Q4)
    We'll place Q1 as 0.0 of the year start (year), and Q4 close to end.
    Use linear interpolation between value_year and value_next_year.
    """
    if quarter_index not in (1,2,3,4):
        quarter_index = 1
    # fraction from year's start to this quarter center: (q-1)/4
    frac = (quarter_index - 1) / 4.0
    if pd.isna(value_year) and pd.isna(value_next_year):
        return np.nan
    if pd.isna(value_year):
        return value_next_year
    if pd.isna(value_next_year):
        return value_year
    return float(value_year * (1-frac) + value_next_year * frac)

if regen:
    safe_print("Starting dynamic coupled simulation and generating quarterly predictions — this may take significant time...")
    all_predictions = {}
    # initialize per-country current macro state from last observed values or baseline macro_future_preds for START_YEAR
    state = {}
    # Helper to get baseline macro for iso/year (annual value)
    def macro_baseline(mname, iso, year):
        val = macro_future_preds.get(mname, {}).get((iso, year), np.nan) if isinstance(macro_future_preds, dict) else np.nan
        return val

    # initialize using last observed historical value if available, else baseline for START_YEAR
    for iso in centroids['ISO3'].unique():
        iso = str(iso)
        s = {}
        # population
        pop_val = None
        if 'population' in macro_dfs:
            last = macro_dfs['population'][macro_dfs['population']['ISO3']==iso].sort_values('year', ascending=False)
            if len(last)>0: pop_val = float(last.iloc[0]['value'])
        if pop_val is None:
            pop_val = macro_baseline('population', iso, START_YEAR) or 1_000_000.0
        s['population'] = float(pop_val)
        # gdp
        gdp_val = None
        if 'gdp' in macro_dfs:
            last = macro_dfs['gdp'][macro_dfs['gdp']['ISO3']==iso].sort_values('year', ascending=False)
            if len(last)>0: gdp_val = float(last.iloc[0]['value'])
        if gdp_val is None:
            gdp_val = macro_baseline('gdp', iso, START_YEAR) or 1e9
        s['gdp'] = float(gdp_val)
        # gdp_percap
        if 'gdp_percap' in macro_dfs:
            last = macro_dfs['gdp_percap'][macro_dfs['gdp_percap']['ISO3']==iso].sort_values('year', ascending=False)
            if len(last)>0:
                s['gdp_percap'] = float(last.iloc[0]['value'])
            else:
                s['gdp_percap'] = s['gdp'] / max(1, s['population'])
        else:
            s['gdp_percap'] = s['gdp'] / max(1, s['population'])
        # other macros
        s['education'] = float(macro_baseline('education', iso, START_YEAR) or 0.0)
        s['unemployment'] = float(macro_baseline('unemployment', iso, START_YEAR) or 0.0)
        s['employment_sector'] = float(macro_baseline('employment_sector', iso, START_YEAR) or 0.0)
        state[iso] = s

    # We'll iterate year by year, quarter by quarter
    total_steps = (END_YEAR - START_YEAR + 1) * 4
    step_idx = 0
    t0 = time.time()
    # Precompute row-level static features that never change per-row except year0/quarter and macro columns
    static_columns = ['orig','dest','orig_code','dest_code']
    for col in static_columns:
        if col not in bilat.columns:
            bilat[col] = ""
    bilat_static = bilat[static_columns].copy()

    # For faster repeated lookup, prepare annual macro values per iso from macro_future_preds (annual)
    # macro_future_preds mapping: macro_name -> dict((iso,year)->value)
    # We'll access baseline and also next-year baseline for interpolation
    for year in range(START_YEAR, END_YEAR+1):
        for qidx, quarter in enumerate(QUARTERS, start=1):
            step_idx += 1
            key = f"{quarter} {year}"
            safe_print(f"Simulating {key} ({step_idx}/{total_steps}) ...")
            # Build df_future from static template
            df_future = bilat_static.copy()
            # add base numeric features if present in original bilat
            for feat in base_feats:
                if feat in bilat.columns:
                    df_future[feat] = bilat[feat]
                else:
                    df_future[feat] = 0.0
            # year/quarter features
            df_future['year0'] = year
            df_future['quarter'] = qidx
            df_future['quarter_sin'] = math.sin(2*math.pi*(qidx/4.0))
            df_future['quarter_cos'] = math.cos(2*math.pi*(qidx/4.0))

            # attach per-origin macro current state for this quarter (interpolate between year and next year annual baselines)
            for mname in macro_future_preds.keys():
                col_future = f"{mname}_orig_future"
                col_baseline = f"{mname}_orig_baseline"
                vals_f = []
                vals_b = []
                for iso in df_future['orig'].values:
                    iso = str(iso)
                    # baseline annual prediction for this year and next year
                    baseline_val = macro_future_preds.get(mname, {}).get((iso, year), np.nan)
                    next_baseline = macro_future_preds.get(mname, {}).get((iso, year+1), np.nan) if year+1 <= END_YEAR else np.nan
                    # for baseline column we store the annual baseline for the year
                    vals_b.append(baseline_val)
                    # current dynamic state value (if present) — use state (e.g., population, gdp) else baseline
                    s = state.get(iso, {})
                    v = s.get(mname)
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        # interpolate quarterly between baseline_val and next_baseline
                        v = interp_quarterly(baseline_val, next_baseline, qidx)
                    vals_f.append(v)
                df_future[col_future] = vals_f
                df_future[col_baseline] = vals_b

            # Build Xf with feature_cols plus macro future columns + quarter sin/cos
            macro_cols_this = [c for c in df_future.columns if c.endswith('_orig_future')]
            combined_cols = []  # preserve feature_cols order but only include those present
            # build feature_cols as in training (delta-based training used delta columns, but for prediction we need actual features for achieving predicted delta)
            # We'll use the historic macro values differences approach to create same feature names used in training for delta prediction:
            # For prediction time, we approximate per-row deltas by comparing current state's macro to baseline previous-year state: use zero deltas if unavailable.
            # But since we trained on delta features, we will construct delta-like features by using (current_quarter_value - last_observed_value_for_that_iso_and_feature)
            # To make this robust, create a function to generate the same feature list as training.
            # First assemble simple features we can provide: orig_code, dest_code
            df_future['orig_code'] = bilat['orig_code'].values
            df_future['dest_code'] = bilat['dest_code'].values

            # For each base feat, create _delta_{feat} column by approximating difference between "current quarter (from bilat's current row if available) and last observed previous five-year value"
            for f in base_feats:
                delta_col = f"_delta_{f}"
                if f in bilat.columns:
                    # bilat contains historic values per row - but for future we don't have current f; use 0.0 for stability
                    # However, better approach: if bilat has historic for same orig/dest and a row where year0==year-5 exists, use difference
                    # We'll attempt to find last historic row for the same orig,dest with year0 == year-5 (previous period)
                    vals = []
                    for orig,dest in zip(df_future['orig'].values, df_future['dest'].values):
                        prev_row = bilat[(bilat['orig']==orig) & (bilat['dest']==dest) & (bilat['year0']==(year-5))]
                        cur_row = bilat[(bilat['orig']==orig) & (bilat['dest']==dest) & (bilat['year0']==year)]
                        if len(prev_row)>0 and len(cur_row)>0 and not pd.isna(prev_row.iloc[0].get(f)) and not pd.isna(cur_row.iloc[0].get(f)):
                            vals.append(float(cur_row.iloc[0][f]) - float(prev_row.iloc[0][f]))
                        else:
                            # fallback to 0.0 (we'll allow model imputers to handle)
                            vals.append(0.0)
                    df_future[delta_col] = vals
                else:
                    df_future[delta_col] = 0.0

            # For macro delta features (those used in delta training), we can use current state's macro value minus baseline previous-year (approx)
            for mname in macro_dfs.keys():
                delta_col = f"_delta_macro_{mname}"
                vals = []
                for iso in df_future['orig'].values:
                    iso = str(iso)
                    # current dynamic state for this quarter
                    cur_val = state.get(iso, {}).get(mname, np.nan)
                    # last observed (previous 5-year period) annual baseline: use macro_future_preds for year-1 if available else previous observed
                    prev_annual = macro_future_preds.get(mname, {}).get((iso, year-1), np.nan) if year-1 >= START_YEAR else np.nan
                    if pd.isna(cur_val) or pd.isna(prev_annual):
                        # fallback 0.0
                        vals.append(0.0)
                    else:
                        vals.append(float(cur_val) - float(prev_annual))
                df_future[delta_col] = vals

            # Now assemble combined_cols consistent with feat_cols used at training time
            combined_cols = [c for c in feat_cols if c in df_future.columns]
            # add orig_code/dest_code explicitly if missing
            if 'orig_code' not in combined_cols:
                combined_cols.append('orig_code')
            if 'dest_code' not in combined_cols:
                combined_cols.append('dest_code')

            # ensure all combined_cols present
            for c in combined_cols:
                if c not in df_future.columns:
                    df_future[c] = 0.0

            Xf = df_future[combined_cols].fillna(0.0)

            # Reindex Xf to trained feature order if available
            if trained_feature_order is not None:
                # ensure all trained feature cols exist in Xf; if not, create with 0
                missing_in_Xf = [c for c in trained_feature_order if c not in Xf.columns]
                for c in missing_in_Xf:
                    Xf[c] = 0.0
                trained_order_dedup = list(dict.fromkeys(trained_feature_order))
                try:
                    Xf = Xf.reindex(columns=trained_order_dedup, fill_value=0.0)
                except Exception as e:
                    safe_print("Warning: reindex failed; doing best-effort ordering:", e)
                    cols_int = [c for c in trained_order_dedup if c in Xf.columns]
                    Xf = Xf[cols_int].copy()

            # Predict delta_mig_rate for each row
            preds_delta = stack_model.predict(Xf.fillna(0.0))
            # If original mig_rate training indicated percent units, ensure we convert; but our delta model predicts same units as mig_rate
            # If target_scale indicates percent historically, convert predicted delta if needed (we stored target_scale earlier)
            if target_scale == 100:
                preds_delta = np.array(preds_delta, dtype=float) / 100.0  # convert percent-deltas to fraction-deltas
            else:
                preds_delta = np.array(preds_delta, dtype=float)

            # To get predicted_mig_rate for this quarter we need a baseline mig_rate for the origin->dest for previous period (year-5)
            # We'll attempt to find mig_rate for previous period in bilat (prev year0). If none, fallback to 0.0
            # We'll treat mig_rate as annual (5-year-period) and assign predicted rate as prev + delta
            baseline_rates = []
            for orig,dest in zip(df_future['orig'].values, df_future['dest'].values):
                prev_val = bilat[(bilat['orig']==orig) & (bilat['dest']==dest) & (bilat['year0']==(year-5))]
                if len(prev_val)>0 and not pd.isna(prev_val.iloc[0].get('mig_rate')):
                    baseline_rates.append(float(prev_val.iloc[0]['mig_rate']))
                else:
                    # fallback: try last observed for pair
                    last_obs = bilat[(bilat['orig']==orig) & (bilat['dest']==dest)].sort_values('year0', ascending=False)
                    if len(last_obs)>0 and not pd.isna(last_obs.iloc[0].get('mig_rate')):
                        baseline_rates.append(float(last_obs.iloc[0]['mig_rate']))
                    else:
                        baseline_rates.append(0.0)
            baseline_rates = np.array(baseline_rates, dtype=float)

            # predicted rate = baseline + predicted delta (we treat both as fraction if target_scale was 1, or percent; consistent conversion above handled)
            pred_rates = baseline_rates + preds_delta
            # season adjust (tiny)
            season_adj = 1.0 + 0.02 * df_future['quarter_sin']
            pred_rates = pred_rates * season_adj
            df_future['predicted_mig_rate'] = pred_rates

            # Convert to predicted counts using origin population state for this quarter (interpolated)
            counts = []
            for iso, rate in zip(df_future['orig'].values, df_future['predicted_mig_rate'].values):
                iso = str(iso)
                pop = state.get(iso, {}).get('population', 1_000_000.0)
                cnt = rate * pop
                counts.append(max(0.0, cnt))
            df_future['predicted_mig_count'] = counts

            # Aggregate flows per origin to compute net change in population (outflows reduce origin population; inflows increase dest)
            outflow = df_future.groupby('orig')['predicted_mig_count'].sum().to_dict()
            inflow = df_future.groupby('dest')['predicted_mig_count'].sum().to_dict()

            # Update dynamic state: population, then derive gdp_percap and adjust GDP baseline with some sensitivity
            POP_TO_GDP_ELASTICITY = 0.2   # how population change proportionally affects GDP baseline
            MIGRATION_TO_POP_SCALER = 1.0 # direct addition/subtraction scaling
            for iso in list(state.keys()):
                iso = str(iso)
                prev_pop = state[iso]['population']
                out = outflow.get(iso, 0.0)
                inc = inflow.get(iso, 0.0)
                # net migration in this quarter (incoming - outgoing)
                net_mig = inc - out
                # update population (quarterly)
                new_pop = max(1.0, prev_pop + MIGRATION_TO_POP_SCALER * net_mig)
                state[iso]['population'] = new_pop
                # baseline macro predicted gdp for this year
                baseline_gdp = macro_future_preds.get('gdp', {}).get((iso, year), np.nan) if 'gdp' in macro_future_preds else state[iso].get('gdp', np.nan)
                if math.isnan(baseline_gdp):
                    baseline_gdp = state[iso].get('gdp', 0.0)
                # adjust GDP by population change proportionally (simple heuristic)
                pop_change_frac = (new_pop - prev_pop) / prev_pop if prev_pop>0 else 0.0
                adjusted_gdp = baseline_gdp * (1.0 + POP_TO_GDP_ELASTICITY * pop_change_frac)
                state[iso]['gdp'] = adjusted_gdp
                # recompute gdp_percap (note: state stores annual but we update quarterly for continuity)
                state[iso]['gdp_percap'] = (adjusted_gdp / new_pop) if new_pop>0 else 0.0
                # adjust other macros crudely: unemployment, education affected by migration/pop changes slightly
                if 'unemployment' in state[iso]:
                    base_unemp = macro_future_preds.get('unemployment', {}).get((iso, year), np.nan)
                    if math.isnan(base_unemp): base_unemp = state[iso].get('unemployment', 0.0)
                    # if big inflow, unemployment may increase slightly; if outflow, decrease slightly
                    state[iso]['unemployment'] = base_unemp + 0.1 * (-net_mig / (new_pop+1e-9))
                if 'education' in state[iso]:
                    base_edu = macro_future_preds.get('education', {}).get((iso, year), np.nan)
                    if math.isnan(base_edu): base_edu = state[iso].get('education', 0.0)
                    state[iso]['education'] = base_edu  # keep baseline
                if 'employment_sector' in state[iso]:
                    base_emp = macro_future_preds.get('employment_sector', {}).get((iso, year), np.nan)
                    if math.isnan(base_emp): base_emp = state[iso].get('employment_sector', 0.0)
                    state[iso]['employment_sector'] = base_emp

            # Save outdf compact form (ensure macro_cols_this defined)
            outdf = df_future[['orig','dest','predicted_mig_rate','predicted_mig_count'] + macro_cols_this].copy()
            all_predictions[key] = outdf
            elapsed = time.time() - t0
            safe_print(f"  -> Completed {key}. elapsed {elapsed:.1f}s")
    # cache
    with open(QUARTERLY_PRED_FILE, "wb") as f:
        pickle.dump(all_predictions, f)
    safe_print("Saved all quarterly predictions to", QUARTERLY_PRED_FILE)

# -------------------------
# 7) Aggregation for display helper
# -------------------------
def aggregate_for_display(df_future):
    # mean predicted_mig_rate per origin
    agg = df_future.groupby('orig')['predicted_mig_rate'].mean().reset_index()
    agg.columns = ['ISO3','predicted_mig_rate']
    if len(agg) == 0:
        return agg.set_index('ISO3')
    # convert to percent for display (predicted_mig_rate is fraction)
    agg['predicted_mig_pct'] = agg['predicted_mig_rate'] * 100.0
    # Clip extreme values to reasonable bounds to avoid crazy tooltip numbers
    agg['predicted_mig_pct'] = agg['predicted_mig_pct'].clip(lower=-100.0, upper=100.0)
    mn = agg['predicted_mig_pct'].min()
    mx = agg['predicted_mig_pct'].max()
    if math.isclose(mn, mx):
        agg['norm'] = 0.0
    else:
        agg['norm'] = (agg['predicted_mig_pct'] - mn) / (mx - mn)
    return agg.set_index('ISO3')

# -------------------------
# 8) Dash app & callbacks
# -------------------------
safe_print("Starting Dash app (UI)...")
app = Dash(__name__)
app.title = "Global Migration Predictor (Stacked, Dynamic)"

quarter_options = list(all_predictions.keys())

app.layout = html.Div([
    html.H2("Global Migration Predictor — Stacked Ensemble (Delta-based, Dynamic Macro↔Migration)", style={'textAlign':'center'}),
    html.Div("Slide through quarters 2026→2050. Hover a country to show top outgoing flows; click to lock/unlock arrows.", style={'textAlign':'center'}),
    dcc.Slider(
        id='quarter-slider',
        min=0, max=len(quarter_options)-1, value=0,
        marks={i: quarter_options[i] for i in range(0, len(quarter_options), max(1, len(quarter_options)//12))},
        step=1
    ),
    dcc.Store(id='clicked-countries', data=[]),
    dcc.Graph(id='migration-map', style={'height':'85vh'})
], style={'margin':'8px'})

@app.callback(
    Output('clicked-countries', 'data'),
    Input('migration-map', 'clickData'),
    State('clicked-countries', 'data')
)
def toggle_click(clickData, clicked):
    if clickData is None:
        return clicked
    try:
        pt = clickData['points'][0]
        country_iso = pt.get('location') or pt.get('text')
        if not country_iso:
            return clicked
        country_iso = str(country_iso).strip()
        if country_iso in clicked:
            clicked.remove(country_iso)
        else:
            clicked.append(country_iso)
        return clicked
    except Exception:
        return clicked

def find_country_coords(code_or_name):
    # Try multiple fallback lookups to maximize chance of getting coords
    if pd.isna(code_or_name) or code_or_name is None:
        return None
    c = str(code_or_name).strip()
    # direct ISO3
    if c in country_coords:
        return country_coords[c]
    # try ISO2 -> convert
    try:
        iso3 = iso2_to_iso3(c)
        if iso3 and iso3 in country_coords:
            return country_coords[iso3]
    except Exception:
        pass
    # centroids DataFrame match on ISO3
    matches = centroids[centroids['ISO3']==c]
    if len(matches)>0:
        r = matches.iloc[0]
        return (float(r['latitude']), float(r['longitude']))
    # match COUNTRY name
    matches = centroids[centroids.apply(lambda r: str(r.get('COUNTRY','')).strip().upper()==c.upper(), axis=1)]
    if len(matches)>0:
        r = matches.iloc[0]
        return (float(r['latitude']), float(r['longitude']))
    return None

@app.callback(
    Output('migration-map', 'figure'),
    Input('quarter-slider', 'value'),
    Input('migration-map', 'hoverData'),
    State('clicked-countries', 'data')
)
def update_map(slider_index, hoverData, clicked_countries):
    quarter_key = quarter_options[slider_index]
    df_future = all_predictions[quarter_key]
    agg = aggregate_for_display(df_future)
    merged = centroids.set_index('ISO3').join(agg[['predicted_mig_pct','norm']], how='left').reset_index()
    locations = merged['ISO3'].tolist()
    # replace NaN with 0 for choropleth
    zvals = merged['predicted_mig_pct'].fillna(0).tolist()
    textvals = merged.get('COUNTRY', merged.get('country', merged.get('name', merged['ISO3']))).tolist()

    fig = go.Figure()
    # Choropleth — color by predicted outflow percent
    # custom two-color gradient from low (#52B4FF) to high (#00233D)
    colorscale_custom = [[0, '#52B4FF'], [1, '#00233D']]
    fig.add_trace(go.Choropleth(
        locations=locations,
        z=zvals,
        text=textvals,
        colorscale=colorscale_custom,
        colorbar_title='Predicted outflow (%)',
        marker_line_color='black',
        locationmode='ISO-3',
        hovertemplate="%{text}<br>Outflow: %{z:.3f}%<extra></extra>"
    ))

    # determine active origins: clicked + hovered
    active = set(clicked_countries or [])
    if hoverData and 'points' in hoverData and len(hoverData['points'])>0:
        try:
            hp = hoverData['points'][0]
            hover_iso = hp.get('location') or None
            if hover_iso:
                active.add(str(hover_iso))
        except Exception:
            pass

    # add arrows for each active origin
    for origin, group in df_future.groupby('orig'):
        if origin not in active:
            continue
        origin_coords = find_country_coords(origin)
        if not origin_coords:
            continue
        lat0, lon0 = origin_coords
        normv = float(agg['norm'].get(origin, 0.0)) if origin in agg.index else 0.0
        color_alpha = 0.25 + 0.6*normv

        # sort by predicted_mig_count (descending) to pick top destinations by absolute migrants
        sorted_group = group.sort_values('predicted_mig_count', ascending=False).reset_index(drop=True)

        # Draw up to TOP_K_ARROWS arrows; skip dests without coords until we have TOP_K_ARROWS or run out
        drawn = 0
        idx = 0
        max_count = sorted_group['predicted_mig_count'].max() if len(sorted_group)>0 else 1.0
        while drawn < TOP_K_ARROWS and idx < len(sorted_group):
            row = sorted_group.iloc[idx]
            idx += 1
            dest = row['dest']
            dest_coords = find_country_coords(dest)
            if dest_coords is None:
                continue
            lat1, lon1 = dest_coords
            rate = row['predicted_mig_rate']
            # display_rate should be percent (we maintain preds as fractions)
            display_rate = float(rate * 100.0)
            migrants = int(max(0.0, row.get('predicted_mig_count', 0)))
            # Clip display values sensibly
            display_rate = float(np.clip(display_rate, -100.0, 100.0))
            hover_text = f"{origin} → {dest}<br>Rate: {display_rate:.3f}%<br>Migrants (est): {migrants:,}"
            # linewidth scaled from 0.6 to 4.0 based on count
            width = 0.6
            if max_count > 0:
                width = 0.6 + 3.4 * (row['predicted_mig_count'] / max_count)
            fig.add_trace(go.Scattergeo(
                lon=[lon0, lon1],
                lat=[lat0, lat1],
                mode='lines',
                line=dict(width=width, color=f"rgba(0,0,255,{color_alpha:.3f})"),
                hoverinfo='text',
                text=hover_text,
                showlegend=False
            ))
            drawn += 1

    fig.update_geos(showcoastlines=True, showcountries=True, showframe=False)
    fig.update_layout(title=f"Predicted Migration — {quarter_key}",
                      geo=dict(projection_type='natural earth'),
                      margin=dict(l=0,r=0,t=40,b=0))
    return fig

# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    safe_print("App ready. Launching Dash (http://127.0.0.1:8050)...")
    try:
        app.run_server(debug=True, port=8050)
    except Exception:
        app.run(debug=True)
