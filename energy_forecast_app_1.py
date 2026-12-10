"""
energy_forecast_app.py  -  ALL-IN-ONE
Sustainability Demand Forecasting for 45 Drammen (Norway) buildings

One file contains:
  1. DATA      parse the 45 raw files -> clean weekly series (gaps, outliers, holidays)
  2. ENGINE    Seasonal naive, ETS, SARIMAX-Fourier, Prophet, ML lag-features
               rolling-origin backtest, best model per segment, 80/95% intervals,
               reconciliation (categories add up to total), scenarios, planning table
  3. WEBSITE   Streamlit dashboard + animated energy simulation + memo download

Run the website:
    pip install -r requirements.txt
    streamlit run energy_forecast_app.py

Build everything without the website (writes outputs/ folder, incl. forecast CSV + memo):
    python energy_forecast_app.py --build
Put Cofactor_Drammen_Buildings_45_v3.zip in the same folder (or use --source).
"""
import argparse
import glob
import importlib.util
import io
import json
import os
import sys
import warnings
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DEFAULT_ZIP = "Cofactor_Drammen_Buildings_45_v3.zip"

HAS_STATSMODELS = importlib.util.find_spec("statsmodels") is not None
HAS_PROPHET = importlib.util.find_spec("prophet") is not None

# ----------------------------------------------------------------- settings
H = 13                         # forecast horizon (weeks)
M = 52                         # seasonal period (weeks)
EF_DEFAULT = 0.03              # ASSUMPTION: kg CO2e per kWh, low-carbon Norwegian grid
MAX_HOURLY_GAP = 6             # hours interpolated linearly
MIN_WEEK_COVERAGE = 0.90
MAX_MISSING_SHARE = 0.25       # buildings above this are excluded from scoring
CATS = ["Kdg", "Sch", "Nsh", "Off"]
CAT_NAMES = {"Kdg": "Kindergarten", "Sch": "School", "Nsh": "Nursing home",
             "Off": "Office", "TOTAL": "Total"}
CAT_COLORS = {"Kdg": "#2a9d8f", "Sch": "#e76f51", "Nsh": "#457b9d", "Off": "#e9c46a",
              "TOTAL": "#6d597a"}
SNAIVE = "Seasonal naive"
WNAIVE = "Weather-adj. naive"
AVG = "Model average"
POOLED = "Pooled ML (all buildings)"
SMEAN = "Seasonal mean (multi-year)"
BOTTOMUP = "Bottom-up (pooled ML)"


# =========================================================================
# 1. DATA
# =========================================================================
def read_building(text):
    lines = text.replace("\r", "").lstrip("\ufeff").split("\n")
    hi = next(i for i, l in enumerate(lines[:60]) if l.startswith("TimeStamp"))
    meta = {}
    for l in lines[1:hi]:
        if not l.strip():
            break
        k, *v = l.split(";")
        meta[k] = v[0] if v else ""
    cols = lines[hi].split(";")
    df = pd.read_csv(io.StringIO("\n".join(lines[hi:])), sep=";", usecols=range(len(cols)))
    df["ts"] = pd.to_datetime(df["TimeStamp"].str[:19])   # fixed +01:00 offset, no DST
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    return meta, df[["ElImp", "Tout", "SolGlob"]]


def iter_sources(source):
    if str(source).lower().endswith(".zip"):
        with zipfile.ZipFile(source) as z:
            for n in sorted(n for n in z.namelist() if n.endswith(".txt")):
                yield n, z.read(n).decode("utf-8-sig")
    else:
        for p in sorted(glob.glob(os.path.join(source, "*.txt"))):
            with open(p, encoding="utf-8-sig") as f:
                yield os.path.basename(p), f.read()


def norwegian_holidays(years):
    days = set()
    for y in years:
        e = easter(y)
        for d in [date(y, 1, 1), date(y, 5, 1), date(y, 5, 17), date(y, 12, 25),
                  date(y, 12, 26), e - timedelta(3), e - timedelta(2), e,
                  e + timedelta(1), e + timedelta(39), e + timedelta(49), e + timedelta(50)]:
            days.add(pd.Timestamp(d))
    return days


def hourly_to_weekly(h):
    full = pd.date_range(h.index.min(), h.index.max(), freq="h")
    h = h.reindex(full)
    raw_missing = int(h["ElImp"].isna().sum())
    h["ElImp"] = h["ElImp"].interpolate(limit=MAX_HOURLY_GAP, limit_area="inside")
    kwh = h["ElImp"] / 1000.0
    rs = dict(rule="W-MON", closed="left", label="left")
    w = pd.DataFrame({
        "valid_hours": kwh.resample(**rs).count(),
        "hours_in_week": kwh.resample(**rs).size(),
        "kwh_sum": kwh.resample(**rs).sum(min_count=1),
        "tout_c": h["Tout"].resample(**rs).mean(),
    })
    w.index.name = "week_start"                      # weeks run Monday -> Sunday
    w = w[w["hours_in_week"] == 168].copy()          # drop partial first/last week
    w["coverage"] = w["valid_hours"] / 168
    w["kwh"] = np.where(w["coverage"] >= MIN_WEEK_COVERAGE,
                        w["kwh_sum"] / w["valid_hours"].clip(lower=1) * 168, np.nan)
    return w, raw_missing


def impute_weeks(s):
    seasonal = pd.concat([s.shift(52), s.shift(-52)], axis=1).mean(axis=1)
    return s.fillna(seasonal).interpolate(limit_direction="both")


def flag_outliers(s):
    med = s.rolling(9, center=True, min_periods=3).median()
    r = s / med.replace(0, np.nan)
    return (r > 2.5) | (r < 0.3)


def build_weekly(source, ef=EF_DEFAULT, log=print):
    parts, report = [], []
    for _, text in iter_sources(source):
        meta, hourly = read_building(text)
        bid = int(meta["building_id"])
        w, raw_missing = hourly_to_weekly(hourly)
        share = float(w["kwh"].isna().mean())
        w["is_imputed"] = w["kwh"].isna()
        w["kwh_clean"] = impute_weeks(w["kwh"])
        w["is_outlier"] = flag_outliers(w["kwh_clean"])
        excl = share > MAX_MISSING_SHARE
        w["building_id"] = bid
        w["category"] = meta.get("building_category", "")
        w["floor_area_m2"] = float(meta.get("floor_area", np.nan))
        w["excluded_from_scoring"] = excl
        parts.append(w.reset_index())
        report.append(dict(building_id=bid, category=meta.get("building_category", ""),
                           floor_area_m2=meta.get("floor_area", ""), weeks=len(w),
                           raw_missing_hours=raw_missing, imputed_weeks=int(w["is_imputed"].sum()),
                           imputed_share=round(share, 3), outlier_weeks_flagged=int(w["is_outlier"].sum()),
                           excluded_from_scoring=excl, notes=meta.get("notes", "")))
    wk = pd.concat(parts, ignore_index=True)
    hol = norwegian_holidays(range(2017, 2025))
    wk["holiday_days"] = wk["week_start"].apply(
        lambda d: sum((d + pd.Timedelta(days=i)) in hol for i in range(7)))
    wk["iso_week"] = wk["week_start"].dt.isocalendar().week.astype(int)
    wk["emissions_kg"] = wk["kwh_clean"] * ef
    wk["kwh_per_m2"] = wk["kwh_clean"] / wk["floor_area_m2"]
    wk = wk[["building_id", "category", "floor_area_m2", "week_start", "iso_week", "kwh", "kwh_clean",
             "emissions_kg", "kwh_per_m2", "tout_c", "holiday_days", "coverage", "is_imputed",
             "is_outlier", "excluded_from_scoring"]].sort_values(["building_id", "week_start"])

    ok = wk[~wk["excluded_from_scoring"]]
    seg = (ok.groupby(["category", "week_start"])
             .agg(kwh=("kwh_clean", "sum"), n=("building_id", "nunique")).reset_index())
    seg = seg[seg["n"] == seg.groupby("category")["n"].transform("max")].drop(columns="n")
    complete = seg.groupby("week_start")["category"].transform("nunique") == seg["category"].nunique()
    tot = seg[complete].groupby("week_start")["kwh"].sum().reset_index()
    tot["category"] = "TOTAL"
    seg = pd.concat([seg, tot], ignore_index=True)
    return wk, seg, pd.DataFrame(report)


# =========================================================================
# 2. ENGINE
# =========================================================================
def make_ctx(wk):
    temp = wk.groupby("week_start")["tout_c"].mean()
    iso = temp.index.isocalendar().week.astype(int).values
    clim = pd.Series(temp.values).groupby(iso).mean()
    clim = clim.reindex(range(1, 54)).interpolate().bfill().ffill()
    return {"temp": temp, "clim": clim, "hol": norwegian_holidays(range(2017, 2025))}


def calendar(idx, ctx):
    """Columns: holiday days, sin, cos, summer break, christmas."""
    iso = idx.isocalendar().week.astype(int).values
    hd = np.array([sum((d + pd.Timedelta(days=i)) in ctx["hol"] for i in range(7)) for d in idx])
    ang = 2 * np.pi * iso / 52.18
    return np.column_stack([hd, np.sin(ang), np.cos(ang),
                            ((iso >= 27) & (iso <= 32)).astype(float),
                            np.isin(iso, [52, 53, 1]).astype(float)])


def fourier(idx, K=4):
    t = np.asarray((idx - pd.Timestamp("2018-01-01")).days, dtype=float) / 7.0
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / 52.1786), np.cos(2 * np.pi * k * t / 52.1786)]
    return np.column_stack(cols)


# ---- models: each returns an array of H forecasts ------------------------
def f_snaive(y, idx, fidx, ctx):
    n = len(y)
    return np.array([y[n - M + i] for i in range(len(fidx))])


def f_ets(y, idx, fidx, ctx):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    res = ExponentialSmoothing(np.asarray(y, float), trend=None, seasonal="add",
                               seasonal_periods=M, initialization_method="estimated").fit()
    return np.asarray(res.forecast(len(fidx)))


def f_sarimax(y, idx, fidx, ctx):
    """ARIMA(1,0,1) errors + Fourier yearly seasonality + holiday regressor (SARIMAX)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    sc = float(np.mean(y))
    xtr = np.column_stack([fourier(idx), calendar(idx, ctx)[:, 0]])
    xf = np.column_stack([fourier(fidx), calendar(fidx, ctx)[:, 0]])
    res = SARIMAX(np.asarray(y, float) / sc, exog=xtr, order=(1, 0, 1), trend="c").fit(disp=False, maxiter=200)
    return np.asarray(res.forecast(len(fidx), exog=xf)) * sc


def f_prophet(y, idx, fidx, ctx):
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    from prophet import Prophet
    df = pd.DataFrame({"ds": idx, "y": np.asarray(y, float), "hd": calendar(idx, ctx)[:, 0]})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                uncertainty_samples=0)
    m.add_regressor("hd")
    m.fit(df)
    fut = pd.DataFrame({"ds": fidx, "hd": calendar(fidx, ctx)[:, 0]})
    return m.predict(fut)["yhat"].values


def _ml_feat(y, o, t, h, cal, sc):
    anc = (y[t - 53] + y[t - 52] + y[t - 51]) / 3.0
    lvl = y[o - 12:o + 1].mean()
    lvl_ly = y[o - 12 - 52:o + 1 - 52].mean()
    row = [y[o] / sc, y[o - 3:o + 1].mean() / sc, lvl / sc,
           float(np.clip(lvl / (lvl_ly + 1e-9), 0.3, 3.0)), anc / sc, y[t - 52] / sc, h]
    return row + list(cal[t]), anc


def f_ml(y, idx, fidx, ctx):
    """Direct multi-horizon gradient boosting on lag features (no recursion)."""
    y = np.asarray(y, float)
    n = len(y)
    sc = float(y.mean()) + 1e-9
    cal = calendar(idx.append(fidx), ctx)
    X, T = [], []
    for o in range(64, n - 1):
        for h in range(1, H + 1):
            t = o + h
            if t > n - 1:
                break
            row, anc = _ml_feat(y, o, t, h, cal, sc)
            X.append(row)
            T.append((y[t] - anc) / sc)
    mdl = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.06,
                                        max_depth=3, min_samples_leaf=15, random_state=0)
    mdl.fit(np.array(X), np.array(T))
    Xf, anchors = [], []
    for h in range(1, len(fidx) + 1):
        row, anc = _ml_feat(y, n - 1, n - 1 + h, h, cal, sc)
        Xf.append(row)
        anchors.append(anc)
    return np.array(anchors) + sc * mdl.predict(np.array(Xf))


def f_smean(y, idx, fidx, ctx):
    """Average of the same week (+-1 week) over up to 3 previous years. Input is weather-normalised,
    so one cold or warm year does not dominate (the weakness of last-year-only seasonal naive)."""
    y = np.asarray(y, float)
    n = len(y)
    ks = [k for k in (1, 2, 3) if n - 52 * k >= 1]
    out = []
    for i in range(len(fidx)):
        v = []
        for k in ks:
            c = n + i - 52 * k
            nb = [y[j] for j in (c - 1, c, c + 1) if 0 <= j < n]
            if nb:
                v.append(np.mean(nb))
        out.append(np.mean(v))
    return np.array(out)


def model_registry(level):
    reg = {SNAIVE: f_snaive, WNAIVE: f_snaive, SMEAN: f_smean}   # non-baseline models get weather-normalised input via prep()
    if HAS_STATSMODELS:
        reg["ETS"] = f_ets
        if level == "category":
            reg["SARIMAX-Fourier"] = f_sarimax
    if HAS_PROPHET and level == "category":
        reg["Prophet"] = f_prophet
    reg["ML lag-features"] = f_ml
    return reg


COVID_WINDOW = (pd.Timestamp("2020-03-09"), pd.Timestamp("2020-06-15"))


def covid_adjust(y, idx):
    """Model INPUT only: replace Mar-Jun 2020 weeks by the mean of the same week in other years.
    The seasonal naive baseline and all scoring use the unadjusted actuals."""
    y = np.asarray(y, float).copy()
    inw = np.asarray((idx >= COVID_WINDOW[0]) & (idx <= COVID_WINDOW[1]))
    ref = y.copy()
    for i in np.where(inw)[0]:
        c = [i + 52 * k for k in (-2, -1, 1, 2, 3)
             if 0 <= i + 52 * k < len(y) and not inw[i + 52 * k]]
        if c:
            ref[i] = np.mean(y[c])
    return ref


def slice_anomaly(idx, ctx):
    """Temperature anomaly per week, relative to the climatology of THIS slice only (no look-ahead)."""
    iso = idx.isocalendar().week.astype(int).values
    t = ctx["temp"].reindex(idx).values.astype(float)
    clim = pd.Series(t).groupby(iso).transform("mean").values
    return np.nan_to_num(t - clim), iso


def est_slope(y, anom, iso):
    """Log-demand change per +1 degC anomaly (negative = heating-driven)."""
    y = np.asarray(y, float)
    ly = pd.Series(np.log(y + 0.01 * y.mean()))
    ly = (ly - ly.groupby(iso).transform("mean")).values
    if np.std(anom) < 1e-6:
        return 0.0
    return float(np.clip(np.polyfit(anom, ly, 1)[0], -0.2, 0.05))


def prep(model, y, idx, ctx):
    """Model INPUT. Baseline = raw actuals. Everything else: COVID weeks replaced, then weather-normalised
    with a slope learned on the training slice only. Scoring always uses raw actuals."""
    if model == SNAIVE:
        return np.asarray(y, float)
    y = covid_adjust(y, idx)
    anom, iso = slice_anomaly(idx, ctx)
    return y * np.exp(-est_slope(y, anom, iso) * anom)


def safe_forecast(fn, y, idx, fidx, ctx):
    try:
        out = np.asarray(fn(y, idx, fidx, ctx), float)
        if out.shape[0] != len(fidx) or not np.all(np.isfinite(out)):
            return None
        return np.clip(out, 0, None)
    except Exception:
        return None


# ---- backtest -------------------------------------------------------------
def run_backtest(name, level, y, ctx, models):
    """Rolling-origin: 4 origins x 13 weeks. Folds 0-2 = model selection, fold 3 = hold-out."""
    n, yv, idx = len(y), y.values.astype(float), y.index
    ends = [n - H * k for k in (4, 3, 2, 1)]
    rows = []
    for mname, fn in models.items():
        fcs = []
        for e in ends:
            fc = safe_forecast(fn, prep(mname, yv[:e], idx[:e], ctx), idx[:e], idx[e:e + H], ctx)
            if fc is None:
                break
            fcs.append(fc)
        else:
            for k, (e, fc) in enumerate(zip(ends, fcs)):
                for j in range(H):
                    rows.append((name, level, mname, k, idx[e + j], yv[e + j], fc[j]))
    return rows


def pooled_ml(bseries, catof, ctx, e):
    """ONE gradient-boosting model trained on ALL buildings (data before index e);
    forecasts H weeks for every building. Cross-building learning helps short, noisy series."""
    first = next(iter(bseries.values()))
    idx_full = first.index
    if e + H <= len(idx_full):
        fidx = idx_full[e:e + H]
    else:
        fidx = pd.date_range(idx_full[-1] + pd.Timedelta(weeks=1), periods=H, freq="W-MON")
    idx_tr = idx_full[:e]
    cal = calendar(idx_tr.append(fidx), ctx)
    X, T, info = [], [], {}
    for name, ser in bseries.items():
        y = prep(POOLED, ser.values[:e], idx_tr, ctx)
        sc = float(y.mean()) + 1e-9
        oh = [1.0 if catof[name] == c else 0.0 for c in CATS]
        for o in range(64, e - 1):
            for h in range(1, H + 1):
                t = o + h
                if t > e - 1:
                    break
                row, anc = _ml_feat(y, o, t, h, cal, sc)
                X.append(row + oh)
                T.append((y[t] - anc) / sc)
        info[name] = (y, sc, oh)
    mdl = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.06,
                                        max_depth=4, min_samples_leaf=30, random_state=0)
    mdl.fit(np.array(X), np.array(T))
    out = {}
    for name, (y, sc, oh) in info.items():
        Xf, anch = [], []
        for h in range(1, H + 1):
            row, anc = _ml_feat(y, e - 1, e - 1 + h, h, cal, sc)
            Xf.append(row + oh)
            anch.append(anc)
        out[name] = np.clip(np.array(anch) + sc * mdl.predict(np.array(Xf)), 0, None)
    return out, fidx


def pooled_rows(bser, cser, catof, ctx, ends):
    """Backtest rows for the pooled model (buildings) and its bottom-up sums (categories + total)."""
    rows = []
    idx = next(iter(bser.values())).index
    for k, e in enumerate(ends):
        out, _ = pooled_ml(bser, catof, ctx, e)
        for name, fc in out.items():
            av = bser[name].values
            for j in range(H):
                rows.append((name, "building", POOLED, k, idx[e + j], float(av[e + j]), float(fc[j])))
        for c in CATS + ["TOTAL"]:
            mem = [b for b in out if c == "TOTAL" or catof[b] == c]
            if not mem:
                continue
            fsum = np.sum([out[b] for b in mem], axis=0)
            av = cser[c].values
            for j in range(H):
                rows.append((c, "category", BOTTOMUP, k, idx[e + j], float(av[e + j]), float(fsum[j])))
    return rows


def add_average(bt):
    """Forecast combination: mean of all non-baseline models (needs >= 2 members)."""
    bt = bt[bt.model != AVG]
    members = bt[bt.model != SNAIVE]
    cnt = members.groupby(["segment", "level"])["model"].nunique().reset_index(name="n")
    cnt = cnt[cnt.n >= 2][["segment", "level"]]
    avg = (members.merge(cnt, on=["segment", "level"])
                  .groupby(["segment", "level", "fold", "week", "actual"], as_index=False)["forecast"].mean())
    avg["model"] = AVG
    return pd.concat([bt, avg[bt.columns]], ignore_index=True)


def nested_cv(bt):
    """Leave-one-fold-out selection over all 4 rolling origins (52 weeks of out-of-sample evidence).
    For each fold, the model is picked on the OTHER three folds, then scored on the held-out fold.
    Compared with seasonal naive on the same 52 weeks. (Every forecast itself uses past data only.)"""
    rows = []
    for (seg, level), g in bt.groupby(["segment", "level"]):
        models = list(g.model.unique())
        folds = sorted(g.fold.unique())
        if SNAIVE not in models or len(folds) < 4:
            continue
        pm = {m: {k: _mape(x.actual.values, x.forecast.values) for k, x in g[g.model == m].groupby("fold")}
              for m in models}
        pa, pf, chosen = [], [], []
        for j in folds:
            others = [k for k in folds if k != j]
            best = min(models, key=lambda m: np.nanmean([pm[m][k] for k in others]))
            x = g[(g.model == best) & (g.fold == j)]
            pa += list(x.actual)
            pf += list(x.forecast)
            chosen.append(best)
        cv = _mape(np.array(pa), np.array(pf))
        sn = g[g.model == SNAIVE]
        snm = _mape(sn.actual.values, sn.forecast.values)
        rows.append(dict(segment=seg, level=level, cv_mape=cv, snaive_mape_52w=snm,
                         beats_cv=bool(cv < snm), cv_models=", ".join(sorted(set(chosen)))))
    return pd.DataFrame(rows)


def _mape(a, f):
    m = a > 1e-6
    return float(np.mean(np.abs(a[m] - f[m]) / a[m]) * 100) if m.any() else np.nan


def _bias(a, f):
    return float((f.sum() - a.sum()) / max(a.sum(), 1e-9) * 100)


def compute_metrics(bt):
    rows = []
    for (seg, level, model), g in bt.groupby(["segment", "level", "model"]):
        s, h = g[g.fold < 3], g[g.fold == 3]
        a, f = h.actual.values, h.forecast.values
        rows.append(dict(segment=seg, level=level, model=model,
                         mape_sel=_mape(s.actual.values, s.forecast.values),
                         bias_sel=_bias(s.actual.values, s.forecast.values),
                         mape_hold=_mape(a, f), bias_hold=_bias(a, f),
                         wape_hold=float(np.abs(a - f).sum() / max(a.sum(), 1e-9) * 100)))
    m = pd.DataFrame(rows)
    m["chosen"] = False
    m["snaive_mape_hold"] = np.nan
    m["beats_snaive"] = False
    for (seg, level), g in m.groupby(["segment", "level"]):
        best = g["mape_sel"].idxmin()           # selection uses folds 0-2 only
        m.loc[best, "chosen"] = True
        sn = g.loc[g.model == SNAIVE, "mape_hold"]
        if len(sn):
            m.loc[best, "snaive_mape_hold"] = float(sn.iloc[0])
            m.loc[best, "beats_snaive"] = bool(m.loc[best, "mape_hold"] < sn.iloc[0])
    return m


def temp_sensitivity(y, ctx):
    """Log-slope of weekly demand per +1 degC of temperature anomaly (used by the scenario sliders)."""
    anom, iso = slice_anomaly(y.index, ctx)
    return est_slope(y.values, anom, iso)


def final_forecast(name, level, y, ctx, model, bt_g, pre=None):
    n, idx = len(y), y.index
    fidx = pd.date_range(idx[-1] + pd.Timedelta(weeks=1), periods=H, freq="W-MON")
    reg = model_registry(level)
    pre = pre or {}

    def get(m):
        if m in pre:
            return pre[m]
        if m in reg:
            return safe_forecast(reg[m], prep(m, y.values, idx, ctx), idx, fidx, ctx)
        return None

    if model == AVG:
        members = [m for m in bt_g.model.unique() if m not in (SNAIVE, AVG)]
        fcs = [get(m) for m in members]
        fcs = [f for f in fcs if f is not None]
        fc = np.mean(fcs, axis=0) if fcs else None
    else:
        fc = get(model)
    used = model
    if fc is None:
        fc, used = safe_forecast(f_snaive, y.values.astype(float), idx, fidx, ctx), SNAIVE
    g = bt_g[bt_g.model == model]
    r = np.clip(g.actual.values / np.clip(g.forecast.values, 1e-6, None) - 1, -0.8, 1.5)
    q = np.quantile(r, [0.025, 0.10, 0.90, 0.975]) if len(r) else np.array([-.3, -.15, .15, .3])
    out = pd.DataFrame({"week": fidx, "point": fc})
    out["lo95"] = np.clip(np.minimum(fc * (1 + q[0]), fc), 0, None)
    out["lo80"] = np.clip(np.minimum(fc * (1 + q[1]), fc), 0, None)
    out["hi80"] = np.maximum(fc * (1 + q[2]), fc)
    out["hi95"] = np.maximum(fc * (1 + q[3]), fc)
    out["segment"], out["level"], out["model"] = name, level, used
    return out


def reconcile(fc):
    """OLS reconciliation so that the 4 category forecasts add up to TOTAL."""
    S = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1]], float)
    P = S @ np.linalg.inv(S.T @ S) @ S.T
    order = CATS + ["TOTAL"]
    fc = fc.copy()
    fc["point_unreconciled"] = fc["point"]
    sub = fc[(fc.level == "category")]
    for wkd in sub.week.unique():
        mask = (fc.level == "category") & (fc.week == wkd)
        part = fc[mask].set_index("segment").reindex(order)
        rec = P @ part["point"].values
        ratio = rec / np.clip(part["point"].values, 1e-9, None)
        for seg, rr in zip(order, ratio):
            m2 = mask & (fc.segment == seg)
            for c in ["point", "lo80", "hi80", "lo95", "hi95"]:
                fc.loc[m2, c] = fc.loc[m2, c] * rr
    return fc


# ---- scenarios ------------------------------------------------------------
def scenario_apply(fc, sens, p):
    """p: dT (degC), price (%), elast, eff (%), eff_cats (list of category codes)."""
    d = fc.copy()
    s = d["segment"].map(sens).fillna(0.0).values
    f = np.exp(s * p["dT"]) * (1 + p["price"] / 100.0) ** p["elast"]
    f = f * np.where(d["category"].isin(p["eff_cats"]) & (d["level"] != "total"), 1 - p["eff"] / 100.0, 1.0)
    for c in ["point", "lo80", "hi80", "lo95", "hi95"]:
        d[c] = d[c] * f
    cats = (d.level == "category") & (d.segment != "TOTAL")
    new_w = d[cats].groupby("week")["point"].sum()
    old_w = fc[cats].groupby("week")["point"].sum()
    ratio = (new_w / old_w)
    tm = (d.segment == "TOTAL")
    # TOTAL: baseline TOTAL scaled by the weekly ratio of scenario / baseline category sums
    for c in ["point", "lo80", "hi80", "lo95", "hi95"]:
        d.loc[tm, c] = fc.loc[tm, c].values * ratio.reindex(d.loc[tm, "week"]).values
    return d


# ---- planning table ---------------------------------------------------------
def make_plan(fc_b, wk, metrics, report, ef):
    info = (wk.groupby("building_id").agg(category=("category", "first"),
                                          area=("floor_area_m2", "first")).reset_index())
    g = fc_b.groupby("segment").agg(f13=("point", "sum"), hi80=("hi80", "sum")).reset_index()
    g["building_id"] = g["segment"].astype(int)
    pk = fc_b.loc[fc_b.groupby("segment")["point"].idxmax()][["segment", "week", "point"]]
    pk.columns = ["segment", "peak_week", "peak_kwh"]
    g = g.merge(pk, on="segment")
    mm = metrics[(metrics.level == "building") & metrics.chosen][["segment", "model", "mape_hold"]]
    g = g.merge(mm, on="segment", how="left")
    plan = info.merge(g.drop(columns="segment"), on="building_id", how="left")
    plan["intensity"] = plan["f13"] / plan["area"]
    med = plan.groupby("category")["intensity"].transform("median")
    plan["category_median_intensity"] = med
    plan["excess_kwh"] = np.clip(plan["f13"] - med * plan["area"], 0, None)
    plan["saving_potential_pct"] = 100 * plan["excess_kwh"] / plan["f13"]
    plan["co2_saving_kg"] = plan["excess_kwh"] * ef
    ranked = plan["excess_kwh"].rank(ascending=False, method="first")
    plan["priority_rank"] = np.where(plan["f13"].notna(), ranked, np.nan)
    plan["action"] = np.select(
        [plan["f13"].isna(), plan["priority_rank"] <= 8, plan["priority_rank"] <= 20, plan["excess_kwh"] > 0],
        ["Excluded - data quality", "Priority 1 - energy audit", "Priority 2 - targeted measures",
         "Monitor"], default="Benchmark (efficient)")
    plan = plan.rename(columns={"area": "floor_area_m2", "f13": "forecast_kwh_13w",
                                "hi80": "upper80_kwh_13w", "intensity": "intensity_kwh_m2_13w",
                                "mape_hold": "holdout_mape_pct", "model": "model"})
    return plan.sort_values("priority_rank").reset_index(drop=True)


# ---- reliability -----------------------------------------------------------
def reliability(bt, metrics, report):
    ch = metrics[metrics.chosen][["segment", "level", "model"]]
    b = bt.merge(ch, on=["segment", "level", "model"])
    b["ape"] = (b.actual - b.forecast).abs() / b.actual.clip(lower=1e-6) * 100
    b["month"] = b.week.dt.month
    cat = b[b.level == "category"]
    res = {
        "by_month": cat.groupby("month")["ape"].mean(),
        "by_cat": metrics[metrics.chosen & (metrics.level == "category")].set_index("segment")["mape_hold"],
        "bld_over25": int((metrics[metrics.chosen & (metrics.level == "building")]["mape_hold"] > 25).sum()),
        "bld_n": int((metrics.chosen & (metrics.level == "building")).sum()),
        "worst_bld": metrics[metrics.chosen & (metrics.level == "building")]
                     .sort_values("mape_hold", ascending=False).head(5),
        "imputed_total": int(report.loc[~report["excluded_from_scoring"], "imputed_weeks"].sum()),
    }
    return res


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def make_summary(metrics, fc, ef, rel, cv):
    c = metrics[metrics.chosen & (metrics.level == "category")]
    b = metrics[metrics.chosen & (metrics.level == "building")]
    tot = c[c.segment == "TOTAL"]
    t = fc[fc.segment == "TOTAL"]
    pk = t.loc[t.point.idxmax()]
    cvc, cvb = cv[cv.level == "category"], cv[cv.level == "building"]
    cvt = cvc[cvc.segment == "TOTAL"]
    return dict(
        cv_cat_beats=int(cvc.beats_cv.sum()), cv_cat_total=int(len(cvc)),
        cv_bld_beats=int(cvb.beats_cv.sum()), cv_bld_total=int(len(cvb)),
        total_cv_mape=float(cvt.cv_mape.iloc[0]), total_snaive_52w=float(cvt.snaive_mape_52w.iloc[0]),
        cat_total=int(len(c)), cat_beats=int(c.beats_snaive.sum()),
        bld_total=int(len(b)), bld_beats=int(b.beats_snaive.sum()),
        total_mape_hold=float(tot.mape_hold.iloc[0]), total_model=str(tot.model.iloc[0]),
        total_snaive_mape_hold=float(tot.snaive_mape_hold.iloc[0]),
        cat_mape_mean=float(c.mape_hold.mean()), bld_wape=float(b.wape_hold.mean()),
        bld_mape_median=float(b.mape_hold.median()),
        total_13w_kwh=float(t.point.sum()), peak_week=str(pk.week.date()), peak_kwh=float(pk.point),
        horizon_start=str(t.week.min().date()), horizon_end=str(t.week.max().date()),
        ef=ef, models=sorted(metrics.model.unique().tolist()),
        has_statsmodels=HAS_STATSMODELS, has_prophet=HAS_PROPHET)


def make_memo(S, plan, metrics, rel, ef):
    top = plan[plan.priority_rank <= 5]
    worst_m = rel["by_month"].idxmax()
    worst_c = rel["by_cat"].idxmax()
    pct_c = 100 * S["cat_beats"] / max(S["cat_total"], 1)
    pct_b = 100 * S["bld_beats"] / max(S["bld_total"], 1)
    cv_c = 100 * S["cv_cat_beats"] / max(S["cv_cat_total"], 1)
    cv_b = 100 * S["cv_bld_beats"] / max(S["cv_bld_total"], 1)
    ok1 = "MET" if cv_c >= 70 and cv_b >= 70 else "NOT met"
    ok2 = "MET" if S["total_mape_hold"] < 15 else "NOT met"
    lines = [
        "# Planning memo - Drammen sustainability demand forecast",
        f"**Horizon:** {S['horizon_start']} to {S['horizon_end']} (13 weeks)  |  **Scope:** 45 buildings "
        f"(43 scored), weekly grid-electricity import",
        "",
        "## 1. Recommendation",
        f"Plan for about **{S['total_13w_kwh']/1e6:.2f} GWh** of electricity import over the next 13 weeks "
        f"(~{S['total_13w_kwh']*ef/1000:,.0f} t CO2e at an assumed {ef} kg/kWh). Demand peaks in the week of "
        f"**{S['peak_week']}** at about {S['peak_kwh']/1000:,.0f} MWh. Load is heating-driven, so a cold spell "
        "is the main upside risk; the 80/95% intervals in the forecast CSV bound it.",
        "",
        "## 2. Where to cut first",
        "Sites ranked by forecast kWh above their category's median intensity (kWh/m2):",
        "",
        "| Rank | Building | Category | 13-wk forecast (MWh) | Excess vs median (MWh) |",
        "|---|---|---|---|---|"]
    for _, r in top.iterrows():
        lines.append(f"| {int(r.priority_rank)} | {int(r.building_id)} | {CAT_NAMES.get(r.category, r.category)} | "
                     f"{r.forecast_kwh_13w/1000:,.1f} | {r.excess_kwh/1000:,.1f} |")
    lines += [
        "",
        f"Bringing every site above its category median down to the median would save about "
        f"**{plan.excess_kwh.sum()/1000:,.0f} MWh** ({plan.co2_saving_kg.sum()/1000:,.1f} t CO2e) over the horizon.",
        "",
        "## 3. Method in brief",
        "Weekly series per building, per category and in total (gaps <=6 h interpolated; weeks with <90% coverage "
        "imputed from the same week in adjacent years; Norwegian holidays and school breaks as features). Models: "
        f"{', '.join(S['models'])}. Rolling-origin backtest (4 origins x 13 weeks): three folds select the best "
        "model per segment, the final 13 weeks are an untouched hold-out. Intervals come from the chosen model's "
        "backtest errors. Category forecasts are reconciled so they add up to the total.",
        "",
        "## 4. Accuracy against the success criteria",
        f"- **Beat the seasonal-naive baseline (target >= 70% of segments), 52-week test** (leave-one-fold-out "
        f"selection over all four rolling origins): **{S['cv_cat_beats']}/{S['cv_cat_total']} categories ({cv_c:.0f}%)** and "
        f"**{S['cv_bld_beats']}/{S['cv_bld_total']} buildings ({cv_b:.0f}%)** - {ok1}.",
        f"- Same test on the single untouched hold-out (final 13 weeks of 2021): {S['cat_beats']}/{S['cat_total']} "
        f"categories ({pct_c:.0f}%) and {S['bld_beats']}/{S['bld_total']} buildings ({pct_b:.0f}%). One 13-week window "
        "is a noisy test, which is why the 52-week test is the main one.",
        f"- **Overall MAPE of total demand (target < 15%):** hold-out **{S['total_mape_hold']:.1f}%** ({S['total_model']}; "
        f"seasonal naive {S['total_snaive_mape_hold']:.1f}%) - {ok2}. 52-week test: {S['total_cv_mape']:.1f}% vs "
        f"{S['total_snaive_52w']:.1f}% for seasonal naive. Mean category MAPE {S['cat_mape_mean']:.1f}%, building-level WAPE {S['bld_wape']:.1f}%.",
        "",
        "## 5. Where the forecast is least reliable, and why",
        f"- **{CAT_NAMES.get(worst_c, worst_c)}** is the hardest category (hold-out MAPE {rel['by_cat'].max():.1f}%); "
        f"errors are largest in **{MONTHS[worst_m-1]}** (mean {rel['by_month'].max():.1f}%).",
        f"- **Small buildings:** {rel['bld_over25']} of {rel['bld_n']} buildings have hold-out MAPE above 25%; "
        "individual kindergartens are noisy because opening days, occupancy and holiday closures dominate weekly use.",
        "- **COVID-19 (2020):** closures (Mar-Jun 2020) distort the seasonal pattern. The models see these weeks "
        "replaced by the same week of other years; the seasonal naive baseline does not, which handicaps it in 2021. "
        "Restrictions in winter 2021 were only partly lifted, so Q1 2021 may not be a clean reference for Q1 2022.",
        "- **Weather is unknown:** history is weather-normalised and forecasts assume normal temperature. 2020 vs 2021 "
        "shows how large the swings are (Q1 mean temperature +2.4 vs -2.2 degC, Q1 demand +27%). A colder-than-normal "
        "winter raises demand beyond the point forecast (see the scenario tab); this is the main reason for wide intervals.",
        f"- **Data quality:** buildings 6413 and 6428 were excluded (large gaps); {rel['imputed_total']} other weeks "
        "were imputed. Renovations or boiler changes noted in the metadata create level shifts the models cannot foresee.",
        "- **Thin evidence for intervals:** 52 backtest weeks per segment is a small sample for 95% bounds.",
        "- **Scope:** only grid electricity (ElImp). On-site solar, district heating or fuel are not in the data. "
        f"The {ef} kg CO2e/kWh factor is an assumption, not measured.",
    ]
    return "\n".join(lines)


# ---- pipeline ---------------------------------------------------------------
def run_pipeline(source, outdir=OUT, ef=EF_DEFAULT, progress=None):
    def prog(f, msg):
        if progress:
            progress(f, msg)
        else:
            print(f"[{f*100:3.0f}%] {msg}")

    os.makedirs(os.path.join(outdir, "processed"), exist_ok=True)
    prog(0.02, "Parsing and cleaning 45 building files")
    wk, seg, report = build_weekly(source, ef)
    last = seg.loc[seg.category == "TOTAL", "week_start"].max()
    ctx = make_ctx(wk)

    series = []
    for c in CATS + ["TOTAL"]:
        s = seg[(seg.category == c) & (seg.week_start <= last)].set_index("week_start")["kwh"].sort_index()
        series.append((c, "category", c, s))
    ok = wk[(~wk.excluded_from_scoring) & (wk.week_start <= last)]
    piv = ok.pivot(index="week_start", columns="building_id", values="kwh_clean")
    cat_of = ok.groupby("building_id")["category"].first()
    for b in piv.columns:
        series.append((str(b), "building", cat_of[b], piv[b].dropna()))

    bt_rows = []
    total_n = len(series)
    for i, (name, level, cat, s) in enumerate(series):
        prog(0.05 + 0.75 * i / total_n, f"Backtesting {CAT_NAMES.get(name, name)} ({i+1}/{total_n})")
        bt_rows += run_backtest(name, level, s, ctx, model_registry(level))
    prog(0.80, "Training the pooled model across all buildings")
    bser = {name: ser for name, level, cat, ser in series if level == "building"}
    cser = {name: ser for name, level, cat, ser in series if level == "category"}
    catof = {name: cat for name, level, cat, ser in series if level == "building"}
    n_all = len(next(iter(bser.values())))
    ends = [n_all - H * k for k in (4, 3, 2, 1)]
    bt_rows += pooled_rows(bser, cser, catof, ctx, ends)
    pre_b, _ = pooled_ml(bser, catof, ctx, n_all)
    pre_c = {c: np.sum([pre_b[b] for b in pre_b if c == "TOTAL" or catof[b] == c], axis=0) for c in CATS + ["TOTAL"]}
    bt = pd.DataFrame(bt_rows, columns=["segment", "level", "model", "fold", "week", "actual", "forecast"])
    bt = add_average(bt)
    metrics = compute_metrics(bt)
    cv = nested_cv(bt)

    prog(0.88, "Fitting chosen models and forecasting 13 weeks")
    fcs, sens = [], {}
    for name, level, cat, s in series:
        ch = metrics[(metrics.segment == name) & (metrics.level == level) & metrics.chosen].model.iloc[0]
        pre = {POOLED: pre_b[name]} if level == "building" else {BOTTOMUP: pre_c[name]}
        f = final_forecast(name, level, s, ctx, ch, bt[(bt.segment == name) & (bt.level == level)], pre)
        f["category"] = cat
        fcs.append(f)
        sens[name] = temp_sensitivity(s, ctx)
    fc = pd.concat(fcs, ignore_index=True)
    fc = reconcile(fc)
    cols = ["level", "segment", "category", "week", "model", "point", "lo80", "hi80", "lo95", "hi95",
            "point_unreconciled"]
    fc = fc[cols]

    prog(0.93, "Planning table, reliability, memo")
    plan = make_plan(fc[fc.level == "building"], wk, metrics, report, ef)
    rel = reliability(bt, metrics, report)
    S = make_summary(metrics, fc, ef, rel, cv)
    memo = make_memo(S, plan, metrics, rel, ef)

    wk.to_csv(os.path.join(outdir, "processed", "weekly_building.csv"), index=False)
    seg.to_csv(os.path.join(outdir, "processed", "weekly_segment.csv"), index=False)
    report.to_csv(os.path.join(outdir, "processed", "quality_report.csv"), index=False)
    fc.to_csv(os.path.join(outdir, "forecast_all.csv"), index=False)
    bt.to_csv(os.path.join(outdir, "backtest_results.csv"), index=False)
    metrics.to_csv(os.path.join(outdir, "metrics.csv"), index=False)
    cv.to_csv(os.path.join(outdir, "nested_cv.csv"), index=False)
    plan.to_csv(os.path.join(outdir, "planning_table.csv"), index=False)
    pd.Series(sens, name="temp_log_slope_per_degC").rename_axis("segment").to_csv(
        os.path.join(outdir, "temp_sensitivity.csv"))
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(S, f, indent=2)
    with open(os.path.join(outdir, "planning_memo.md"), "w", encoding="utf-8") as f:
        f.write(memo)
    try:
        memo_docx(S, plan, rel, ef, fc, hist=seg[(seg.category == "TOTAL") & (seg.week_start <= last)].set_index("week_start")["kwh"],
                  target=os.path.join(outdir, "planning_memo.docx"))
    except Exception as exc:   # python-docx missing: the Markdown memo is still written
        print("Word memo skipped (pip install python-docx):", exc)
    prog(1.0, "Done")
    return S


def results_exist(outdir=OUT):
    # nested_cv.csv marks results built by this version; older outputs are rebuilt automatically
    return all(os.path.exists(os.path.join(outdir, f)) for f in
               ["forecast_all.csv", "metrics.csv", "nested_cv.csv", "summary.json", "processed/weekly_building.csv"])


def load_results(outdir=OUT):
    rd = lambda p, **k: pd.read_csv(os.path.join(outdir, p), **k)
    R = dict(
        wk=rd("processed/weekly_building.csv", parse_dates=["week_start"]),
        seg=rd("processed/weekly_segment.csv", parse_dates=["week_start"]),
        report=rd("processed/quality_report.csv"),
        fc=rd("forecast_all.csv", parse_dates=["week"], dtype={"segment": str}),
        bt=rd("backtest_results.csv", parse_dates=["week"], dtype={"segment": str}),
        metrics=rd("metrics.csv", dtype={"segment": str}),
        cv=rd("nested_cv.csv", dtype={"segment": str}),
        plan=rd("planning_table.csv", parse_dates=["peak_week"]),
        sens=rd("temp_sensitivity.csv", dtype={"segment": str}).set_index("segment").iloc[:, 0].to_dict(),
    )
    with open(os.path.join(outdir, "summary.json")) as f:
        R["summary"] = json.load(f)
    with open(os.path.join(outdir, "planning_memo.md"), encoding="utf-8") as f:
        R["memo"] = f.read()
    return R


def find_source():
    for base in (HERE, os.getcwd()):
        p = os.path.join(base, DEFAULT_ZIP)
        if os.path.exists(p):
            return p
        z = glob.glob(os.path.join(base, "*Drammen*.zip"))
        if z:
            return z[0]
        if glob.glob(os.path.join(base, "raw", "building_*.txt")):
            return os.path.join(base, "raw")
    return None


# ---- decomposition: trend, seasonality, holiday effects ----------------------------
def decompose(y):
    """Classical additive decomposition of a weekly series: centred 52-week moving-average trend,
    yearly seasonal pattern (mean by ISO week), remainder."""
    y = y.astype(float)
    trend = y.rolling(52, center=True, min_periods=26).mean()
    iso = y.index.isocalendar().week.astype(int).clip(upper=52).values
    detr = y - trend
    prof = detr.groupby(iso).mean()
    prof = prof - prof.mean()
    seasonal = pd.Series(pd.Series(iso).map(prof).values, index=y.index)
    rem = y - trend - seasonal
    out = pd.DataFrame({"observed": y, "trend": trend, "seasonal": seasonal, "remainder": rem})
    ok = out.dropna()
    strength = float(max(0.0, 1 - ok["remainder"].var() / (ok["seasonal"] + ok["remainder"]).var())) if len(ok) > 10 else np.nan
    out.attrs["seasonal_strength"] = strength
    return out


def holiday_effect(y, hol):
    """Demand in holiday weeks vs the average of the two adjacent weeks (%), by holiday type."""
    idx = y.index
    hd = calendar(idx, {"hol": hol})[:, 0]
    iso = idx.isocalendar().week.astype(int).values
    v = y.values.astype(float)
    nb = (np.roll(v, 1) + np.roll(v, -1)) / 2
    pct = (v / np.where(nb == 0, np.nan, nb) - 1) * 100
    pct[0] = pct[-1] = np.nan
    lab = np.where(np.isin(iso, [52, 53, 1]), "Christmas / New Year",
                   np.where(hd >= 2, "2+ public holidays (Easter etc.)",
                            np.where(hd == 1, "1 public holiday", "No holiday")))
    df = pd.DataFrame({"group": lab, "pct": pct}).dropna()
    return df.groupby("group").agg(mean_pct=("pct", "mean"), weeks=("pct", "size")).reset_index()


# ---- two-page Word memo -------------------------------------------------------------
def memo_docx(S, plan, rel, ef, fc, hist=None, target=None):
    """Build the two-page planning memo as .docx (needs python-docx; chart needs matplotlib).
    target: file path or file-like object."""
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin = sec.bottom_margin = Cm(1.8)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(3)
    st.paragraph_format.space_before = Pt(0)
    NAVY = RGBColor(0x1F, 0x3A, 0x5F)

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcPr.append(shd)

    def head(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(12.5), NAVY

    def para(text, bold_lead=None, style=None):
        p = doc.add_paragraph(style=style)
        if bold_lead:
            p.add_run(bold_lead).bold = True
        p.add_run(text)
        return p

    def table(rows, widths, header=True):
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.autofit = False
        for j, w in enumerate(widths):
            t.columns[j].width = Cm(w)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.width = Cm(widths[j])
                c.text = ""
                run = c.paragraphs[0].add_run(str(val))
                run.font.size = Pt(10)
                c.paragraphs[0].paragraph_format.space_after = Pt(0)
                if header and i == 0:
                    run.bold = True
                    shade(c, "DCE6F1")
        return t

    cv_c = 100 * S["cv_cat_beats"] / max(S["cv_cat_total"], 1)
    cv_b = 100 * S["cv_bld_beats"] / max(S["cv_bld_total"], 1)
    worst_c = rel["by_cat"].idxmax()
    worst_m = rel["by_month"].idxmax()

    t = doc.add_paragraph()
    r = t.add_run("Planning memo: Drammen electricity demand, next 13 weeks")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(17), NAVY
    m = doc.add_paragraph()
    mr = m.add_run(f"Forecast horizon {S['horizon_start']} to {S['horizon_end']}  |  45 buildings (43 scored)  |  "
                   "weekly grid-electricity import")
    mr.font.size, mr.font.color.rgb = Pt(9.5), RGBColor(0x55, 0x55, 0x55)

    head("1. Recommendation")
    para(f"Plan for about {S['total_13w_kwh']/1e6:.2f} GWh of electricity import over the next 13 weeks "
         f"(about {S['total_13w_kwh']*ef/1000:,.0f} t CO2e at an assumed {ef} kg/kWh). Demand peaks in the week of "
         f"{S['peak_week']} at roughly {S['peak_kwh']/1000:,.0f} MWh. Load is heating-driven, so a colder-than-normal "
         "winter is the main upside risk, and the 80% and 95% intervals in the forecast file bound it.")

    if hist is not None:
        try:
            import io
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            tot = fc[fc.segment == "TOTAL"].sort_values("week")
            h = hist.iloc[-78:]
            fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=200)
            ax.plot(h.index, h.values / 1000, color="#222", lw=1.2, label="Actual")
            ax.fill_between(tot.week, tot.lo95 / 1000, tot.hi95 / 1000, color="#457b9d", alpha=0.15, label="95% interval")
            ax.fill_between(tot.week, tot.lo80 / 1000, tot.hi80 / 1000, color="#457b9d", alpha=0.30, label="80% interval")
            ax.plot(tot.week, tot.point / 1000, color="#e76f51", lw=2, ls="--", label="Forecast")
            ax.set_ylabel("MWh / week", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            buf.seek(0)
            doc.add_picture(buf, width=Cm(16.5))
        except Exception:
            pass

    head("2. Which sites to target first")
    top = plan[plan.priority_rank <= 5]
    rows = [["Rank", "Building", "Type", "13-week forecast (MWh)", "Above category median (MWh)"]]
    for _, r in top.iterrows():
        rows.append([int(r.priority_rank), int(r.building_id), CAT_NAMES.get(r.category, r.category),
                     f"{r.forecast_kwh_13w/1000:,.1f}", f"{r.excess_kwh/1000:,.1f}"])
    table(rows, [1.4, 2.2, 3.0, 5.0, 5.4])
    para(f"Bringing every site above its category's median kWh/m2 down to that median would save about "
         f"{plan.excess_kwh.sum()/1000:,.0f} MWh ({plan.co2_saving_kg.sum()/1000:,.1f} t CO2e) over the horizon. "
         "This is a screening rule for choosing audits, not an engineering estimate.").paragraph_format.space_before = Pt(4)

    head("3. How accurate is it?")
    rows = [["Success criterion", "Result", "Target", "Status"],
            ["Chosen model beats seasonal naive: categories (52-week test)",
             f"{S['cv_cat_beats']}/{S['cv_cat_total']} ({cv_c:.0f}%)", ">= 70%", "MET" if cv_c >= 70 else "NOT MET"],
            ["Chosen model beats seasonal naive: buildings (52-week test)",
             f"{S['cv_bld_beats']}/{S['cv_bld_total']} ({cv_b:.0f}%)", ">= 70%", "MET" if cv_b >= 70 else "NOT MET"],
            ["MAPE of total demand, final 13 weeks (hold-out)", f"{S['total_mape_hold']:.1f}%", "< 15%",
             "MET" if S["total_mape_hold"] < 15 else "NOT MET"]]
    table(rows, [8.2, 3.2, 2.2, 3.4])
    para(f"The 52-week test selects each model on three rolling origins and scores it on the fourth, so every week of "
         f"2021 is out-of-sample. Total demand MAPE on that test is {S['total_cv_mape']:.1f}% against "
         f"{S['total_snaive_52w']:.1f}% for seasonal naive. The baseline-beating target is not met: last year's same week is "
         "a strong forecast for buildings with fixed schedules, and the weather swings that decide winter demand cannot be "
         "forecast from the data.").paragraph_format.space_before = Pt(4)

    head("4. Where the forecast is least reliable, and why")
    bl = [
        (f"{CAT_NAMES.get(worst_c, worst_c)} and {MONTHS[worst_m-1]}: ",
         f"{CAT_NAMES.get(worst_c, worst_c)} is the hardest category (hold-out MAPE {rel['by_cat'].max():.1f}%), and errors "
         f"peak in {MONTHS[worst_m-1]} ({rel['by_month'].max():.1f}% mean)."),
        ("Weather: ", "forecasts assume normal temperature. Q1 2020 was 4.6 C warmer than Q1 2021 and demand differed by 27%, "
         "so a cold spell moves demand far beyond the point forecast."),
        ("Small buildings: ", f"{rel['bld_over25']} of {rel['bld_n']} buildings have hold-out MAPE above 25%; opening days "
         "and holiday closures dominate weekly use."),
        ("COVID-19 and level shifts: ", "Mar-Jun 2020 was replaced by other years for the models; renovations or boiler "
         "changes cannot be foreseen. Buildings 6413 and 6428 are excluded for large data gaps."),
        ("Thin evidence: ", "52 backtest weeks per segment is a small sample for 95% bounds."),
    ]
    for lead, txt in bl:
        para(txt, bold_lead=lead, style="List Bullet")

    head("5. Method and assumptions")
    para("Hourly data cleaned and aggregated to weekly kWh (gaps filled, outliers flagged, Norwegian holidays added). "
         f"Models compared: {', '.join(S['models'])}. Category forecasts are reconciled to "
         f"add up to the total. The emission factor ({ef} kg CO2e/kWh) is an assumption. Only grid electricity is in the data; "
         "positions in the 3D view are schematic.")
    if target is None:
        return doc
    doc.save(target)
    return doc


# ---- 3D digital twin (payload for the three.js scene) --------------------------
import random

FLOORS_DEFAULT = {"Kdg": 1, "Sch": 3, "Nsh": 2, "Off": 4}


def twin_layout(info):
    """Place buildings in category districts. No GPS in the data, so positions are schematic;
    footprint and height are ESTIMATED from floor area (assumed floors per category)."""
    by_cat = {}
    for r in info.itertuples():
        fl = FLOORS_DEFAULT.get(r.category, 2)
        while (r.area / fl) ** 0.5 > 42:
            fl += 1
        foot = r.area / fl
        w = (foot * 1.5) ** 0.5
        d = foot / w
        by_cat.setdefault(r.category, []).append(dict(
            id=int(r.building_id), cat=r.category, area=float(r.area), w=round(w, 1),
            d=round(d, 1), h=round(fl * 3.6, 1), floors=int(fl)))
    order = [c for c in ["Sch", "Kdg", "Nsh", "Off"] if c in by_cat]
    GAP, DGAP = 14, 60
    dist = {}
    for c in order:
        its = sorted(by_cat[c], key=lambda i: -i["area"])
        n = len(its)
        cols = int(np.ceil(np.sqrt(n)))
        cw = max(i["w"] for i in its) + GAP
        cd = max(i["d"] for i in its) + GAP
        for k, it in enumerate(its):
            it["lx"] = (k % cols) * cw + cw / 2
            it["lz"] = (k // cols) * cd + cd / 2
        dist[c] = dict(w=cols * cw, d=int(np.ceil(n / cols)) * cd, items=its)
    rows = [r for r in (order[0:2], order[2:4]) if r]
    z0 = 0.0
    for row in rows:
        x0, rh = 0.0, 0.0
        for c in row:
            dist[c]["ox"], dist[c]["oz"] = x0, z0
            x0 += dist[c]["w"] + DGAP
            rh = max(rh, dist[c]["d"])
        z0 += rh + DGAP
    tot_w = max(dist[c]["ox"] + dist[c]["w"] for c in order)
    tot_d = max(dist[c]["oz"] + dist[c]["d"] for c in order)
    cx, cz = tot_w / 2, tot_d / 2
    blds, districts = [], []
    for c in order:
        dd = dist[c]
        for it in dd["items"]:
            it["x"] = round(dd["ox"] + it["lx"] - cx, 1)
            it["z"] = round(dd["oz"] + it["lz"] - cz, 1)
            del it["lx"], it["lz"]
            blds.append(it)
        districts.append(dict(cat=c, label=f"{CAT_NAMES[c]}s ({len(dd['items'])})",
                              x=round(dd["ox"] + dd["w"] / 2 - cx, 1),
                              z=round(dd["oz"] + dd["d"] / 2 - cz, 1), w=round(dd["w"], 1), d=round(dd["d"], 1)))
    extent = max(tot_w, tot_d) / 2 + 90
    rng = random.Random(7)
    trees = []
    tries = 0
    while len(trees) < 150 and tries < 5000:
        tries += 1
        x, z = rng.uniform(-extent * 1.5, extent * 1.5), rng.uniform(-extent * 1.5, extent * 1.5)
        if any(abs(x - q["x"]) < q["w"] / 2 + 26 and abs(z - q["z"]) < q["d"] / 2 + 26 for q in districts):
            continue
        trees.append([round(x, 1), round(z, 1), round(rng.uniform(0.8, 1.6), 2)])
    return blds, districts, float(extent), trees


def _num(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build_twin_payload(wk, fcb, plan, last_hist, dT, ef, n_hist=26):
    hist = (wk[wk.week_start <= last_hist]
            .pivot(index="week_start", columns="building_id", values="kwh_clean").sort_index())
    hw = list(hist.index[-n_hist:])
    f = fcb.copy()
    f["bid"] = f["segment"].astype(int)
    fpiv = f.pivot(index="week", columns="bid", values="point").sort_index()
    fw = list(fpiv.index)
    tmean = wk.groupby("week_start")["tout_c"].mean()
    th = tmean[tmean.index <= last_hist]
    tclim = th.groupby(th.index.isocalendar().week.astype(int).values).mean()
    temps = [_num(tmean[w]) for w in hw]
    for w in fw:
        k = int(pd.Timestamp(w).isocalendar().week)
        temps.append(_num(float(tclim.get(k, tclim.mean())) + dT))
    info = wk.groupby("building_id").agg(category=("category", "first"), area=("floor_area_m2", "first")).reset_index()
    excluded = set(wk.loc[wk.excluded_from_scoring, "building_id"].unique())
    blds, districts, extent, trees = twin_layout(info)
    pl = plan.set_index("building_id")
    ints = []
    for b in blds:
        i = b["id"]
        vals = [_num(hist.loc[w, i]) if i in hist.columns else None for w in hw]
        vals += [_num(fpiv.loc[w, i]) if i in fpiv.columns else None for w in fw]
        b["vals"] = vals
        b["excluded"] = bool(i in excluded)
        row = pl.loc[i] if i in pl.index else None
        act = str(row["action"]) if row is not None else ""
        b["action"] = act
        b["priority"] = 1 if act.startswith("Priority 1") else (2 if act.startswith("Priority 2") else 0)
        b["f13"] = _num(row["forecast_kwh_13w"], 0) if row is not None else None
        b["model"] = str(row["model"]) if row is not None and pd.notna(row["model"]) else ""
        b["mape"] = _num(row["holdout_mape_pct"]) if row is not None else None
        if not b["excluded"]:
            ints += [v / b["area"] for v in vals if v is not None]
    vmax = float(np.percentile(ints, 97)) if ints else 1.0
    return dict(weeks=[str(pd.Timestamp(w).date()) for w in hw + fw], nh=len(hw), temp=temps,
                vmax=round(vmax, 3), ef=float(ef), extent=extent, b=blds, districts=districts, trees=trees)


TWIN_TEMPLATE = r'''<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drammen 3D digital twin</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;height:100%;overflow:hidden;font-family:"Segoe UI",Arial,sans-serif;color:#e8eef7;background:#0b1220}
#wrap{position:relative;width:100%;height:100%;min-height:520px;background:linear-gradient(#7fb2e5,#dfeaf3)}
#c{position:absolute;left:0;top:0;width:100%;height:100%;display:block;cursor:grab}
.panel{position:absolute;background:rgba(10,18,32,.80);border:1px solid rgba(255,255,255,.14);border-radius:10px;padding:9px 12px;font-size:12px;line-height:1.5;pointer-events:none}
#info{top:10px;left:10px;min-width:235px}
#info .big{font-size:15px;font-weight:700}
#legend{top:10px;right:10px;width:215px}
#legbar{height:10px;border-radius:5px;margin:6px 0 3px}
#legscale{display:flex;justify-content:space-between;font-size:11px;color:#b9c6d8}
#bar{left:10px;right:10px;bottom:10px;display:flex;gap:12px;align-items:center;pointer-events:auto;flex-wrap:wrap}
#bar button,#bar select{background:#1f2f4a;color:#e8eef7;border:1px solid #3a5078;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer}
#slider{flex:1;min-width:160px}
#tip{display:none;max-width:270px;z-index:5}
#sel{left:10px;bottom:64px;width:310px;display:none}
#fail{display:none;position:absolute;left:0;top:0;right:0;bottom:0;background:#0b1220;color:#ffb4a8;padding:30px;font-size:15px;z-index:9}
.tag{display:inline-block;padding:1px 8px;border-radius:9px;font-size:11px;font-weight:700;color:#fff}
.act{background:#2f855a}.fcs{background:#c05621}
label{white-space:nowrap;font-size:12px}
.k{color:#9fb3cc}
</style></head><body>
<div id="wrap">
<canvas id="c"></canvas>
<div id="fail"></div>
<div class="panel" id="info">
  <div class="big">Drammen buildings &middot; 3D digital twin</div>
  <div><span id="wk" class="big"></span> <span id="ph" class="tag act">ACTUAL</span></div>
  <div><span class="k">Demand:</span> <span id="tot"></span></div>
  <div><span class="k">Emissions:</span> <span id="co2"></span></div>
  <div><span class="k">Temperature:</span> <span id="tmp"></span> <span id="snowflag"></span></div>
</div>
<div class="panel" id="legend">
  <div id="legtitle"><b>Energy intensity</b> (kWh/m&sup2; per week)</div>
  <div id="legbar"></div>
  <div id="legscale"><span>0</span><span id="legmax"></span></div>
  <div class="k" style="margin-top:6px">Colour scale is stretched to show differences. Red ring = Priority 1 site. Grey = excluded (data gaps).</div>
</div>
<div class="panel" id="tip"></div>
<div class="panel" id="sel"><div id="seltxt"></div><canvas id="spark" width="286" height="70"></canvas></div>
<div class="panel" id="bar">
  <button id="play">&#9654; Play</button>
  <input type="range" id="slider" min="0" max="0" value="0">
  <label>Speed <select id="speed"><option value="1100">0.5x</option><option value="700" selected>1x</option><option value="350">2x</option></select></label>
  <label>Colour <select id="mode"><option value="heat">Energy intensity</option><option value="cat">Building type</option></select></label>
  <label><input type="checkbox" id="night"> Night</label>
  <label><input type="checkbox" id="snowtoggle" checked> Snow when cold</label>
  <label><input type="checkbox" id="rings" checked> Priority rings</label>
  <button id="reset">Reset view</button>
</div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
(function(){
"use strict";
var D = __DATA__;
var $ = function(id){ return document.getElementById(id); };
function fail(m){ var f=$('fail'); f.style.display='block'; f.textContent=m; }
if (typeof THREE==='undefined' || typeof THREE.OrbitControls==='undefined'){
  fail('The 3D engine (three.js) could not be loaded from the internet. Check your connection and reload this page.'); return;
}
try { main(); } catch(e){ fail('3D scene error: '+e.message); if(window.console) console.error(e); }

function main(){
var CAT={Kdg:'#2a9d8f',Sch:'#e76f51',Nsh:'#457b9d',Off:'#e9c46a'};
var CATN={Kdg:'Kindergarten',Sch:'School',Nsh:'Nursing home',Off:'Office'};
var GAMMA=0.65;
var STOPS=[[0,[43,108,176]],[0.25,[56,178,172]],[0.5,[120,200,90]],[0.72,[250,204,21]],[1,[220,38,38]]];
function ramp(t){
  t=Math.max(0,Math.min(1,t));
  for(var i=1;i<STOPS.length;i++){
    if(t<=STOPS[i][0]){
      var a=STOPS[i-1], b=STOPS[i], u=(t-a[0])/(b[0]-a[0]);
      return [(a[1][0]+(b[1][0]-a[1][0])*u)/255,(a[1][1]+(b[1][1]-a[1][1])*u)/255,(a[1][2]+(b[1][2]-a[1][2])*u)/255];
    }
  }
  var l=STOPS[STOPS.length-1][1]; return [l[0]/255,l[1]/255,l[2]/255];
}
function fmt(x){ return (x===null||x===undefined)?'-':Math.round(x).toLocaleString('en-US'); }
function fmtDate(s){ var d=new Date(s+'T00:00:00'); return d.toLocaleDateString('en-GB',{day:'2-digit',month:'short',year:'numeric'}); }

var wrap=$('wrap'), canvas=$('c');
var N=D.weeks.length, NH=D.nh, E=D.extent;
var week=Math.min(NH,N-1), mode='heat', night=false, playing=false, timer=null, selected=-1;

// legend gradient
var gs=[]; for(var s=0;s<STOPS.length;s++){ var c=STOPS[s][1]; gs.push('rgb('+c[0]+','+c[1]+','+c[2]+') '+Math.round(Math.pow(STOPS[s][0],1/GAMMA)*100)+'%'); }
$('legbar').style.background='linear-gradient(to right,'+gs.join(',')+')';
$('legmax').textContent=D.vmax.toFixed(1)+'+';

// renderer / scene / camera
var renderer=new THREE.WebGLRenderer({canvas:canvas,antialias:true,alpha:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
renderer.setClearColor(0x000000,0);
renderer.shadowMap.enabled=true; renderer.shadowMap.type=THREE.PCFSoftShadowMap;
var scene=new THREE.Scene();
scene.fog=new THREE.Fog(0xdfeaf3,E*1.3,E*4.5);
var camera=new THREE.PerspectiveCamera(45,1,1,8000);
var controls=new THREE.OrbitControls(camera,renderer.domElement);
controls.enableDamping=true; controls.dampingFactor=0.08; controls.maxPolarAngle=Math.PI/2.05;
controls.minDistance=30; controls.maxDistance=E*4;
function resetView(){ camera.position.set(E*1.15,E*0.95,E*1.8); controls.target.set(0,6,0); controls.update(); }
resetView();

// lights
var hemi=new THREE.HemisphereLight(0xcfe6ff,0x4a5a44,0.6); scene.add(hemi);
var sun=new THREE.DirectionalLight(0xfff0d2,1.15);
sun.position.set(E*0.7,E*1.2,E*0.5); sun.castShadow=true; sun.shadow.mapSize.set(2048,2048);
var sc=sun.shadow.camera; sc.left=-E; sc.right=E; sc.top=E; sc.bottom=-E; sc.near=10; sc.far=E*4; sun.shadow.bias=-0.0006;
scene.add(sun); scene.add(sun.target);

// ground, district pads, labels
var groundMat=new THREE.MeshStandardMaterial({color:0x6f8f5a,roughness:1});
var ground=new THREE.Mesh(new THREE.PlaneGeometry(E*12,E*12),groundMat);
ground.rotation.x=-Math.PI/2; ground.receiveShadow=true; scene.add(ground);
function label(text){
  var c=document.createElement('canvas'); c.width=512; c.height=96;
  var g=c.getContext('2d'); g.fillStyle='rgba(10,18,32,0.75)'; g.fillRect(0,0,512,96);
  g.fillStyle='#ffffff'; g.font='bold 44px Segoe UI, Arial'; g.textAlign='center'; g.textBaseline='middle'; g.fillText(text,256,50);
  var sp=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),transparent:true,depthTest:false}));
  sp.scale.set(56,10.5,1); return sp;
}
D.districts.forEach(function(d){
  var pad=new THREE.Mesh(new THREE.PlaneGeometry(d.w+36,d.d+36),
    new THREE.MeshStandardMaterial({color:0x8d9399,roughness:0.95,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2}));
  pad.rotation.x=-Math.PI/2; pad.position.set(d.x,0.08,d.z); pad.receiveShadow=true; scene.add(pad);
  var lb=label(d.label); lb.position.set(d.x,26,d.z-d.d/2-10); scene.add(lb);
});

// trees
var trunkGeo=new THREE.CylinderGeometry(0.4,0.5,2.2,6), crownGeo=new THREE.ConeGeometry(2.3,7,8);
var trunkMat=new THREE.MeshStandardMaterial({color:0x5b4636,roughness:1});
var crownMats=[new THREE.MeshStandardMaterial({color:0x2f5d3a,roughness:1}),new THREE.MeshStandardMaterial({color:0x3b6e45,roughness:1})];
D.trees.forEach(function(t,i){
  var g=new THREE.Group();
  var trunk=new THREE.Mesh(trunkGeo,trunkMat); trunk.position.y=1.1;
  var crown=new THREE.Mesh(crownGeo,crownMats[i%2]); crown.position.y=5.4; crown.castShadow=true;
  g.add(trunk); g.add(crown); g.position.set(t[0],0,t[1]); g.scale.setScalar(t[2]); scene.add(g);
});

// snow
var SN=3500, sp=new Float32Array(SN*3);
for(var i=0;i<SN;i++){ sp[3*i]=(Math.random()-0.5)*E*3; sp[3*i+1]=Math.random()*E*0.9; sp[3*i+2]=(Math.random()-0.5)*E*3; }
var sg=new THREE.BufferGeometry(); sg.setAttribute('position',new THREE.BufferAttribute(sp,3));
var snow=new THREE.Points(sg,new THREE.PointsMaterial({color:0xffffff,size:1.7,transparent:true,opacity:0.85,depthWrite:false}));
snow.frustumCulled=false; scene.add(snow);

// buildings
function canvasTile(draw){ var c=document.createElement('canvas'); c.width=64; c.height=64; draw(c.getContext('2d')); return c; }
var wallCanvas=canvasTile(function(g){
  g.fillStyle='#d9d4ca'; g.fillRect(0,0,64,64); g.fillStyle='#b9b3a8'; g.fillRect(0,60,64,4);
  g.fillStyle='#2f4256'; g.fillRect(14,14,36,30); g.fillStyle='#4a6178'; g.fillRect(14,14,36,4);
  g.strokeStyle='#cfd6dd'; g.lineWidth=2; g.strokeRect(14,14,36,30); g.beginPath(); g.moveTo(32,14); g.lineTo(32,44); g.stroke();
});
var maskCanvas=canvasTile(function(g){ g.fillStyle='#000000'; g.fillRect(0,0,64,64); g.fillStyle='#ffffff'; g.fillRect(16,16,32,26); });
function tex(c,rx,ry){ var t=new THREE.CanvasTexture(c); t.wrapS=THREE.RepeatWrapping; t.wrapT=THREE.RepeatWrapping; t.repeat.set(rx,ry); t.anisotropy=4; return t; }
var coneGeo=new THREE.ConeGeometry(1,1,4); coneGeo.rotateY(Math.PI/4);
var ringGeo=new THREE.TorusGeometry(1,0.045,8,48);
var meshes=[], B=[];
var seed=11; function rnd(){ seed=(seed*16807)%2147483647; return (seed-1)/2147483646; }
D.b.forEach(function(b,i){
  var rxZ=Math.max(1,Math.round(b.w/3.6)), rxX=Math.max(1,Math.round(b.d/3.6));
  function mk(rx){ return new THREE.MeshStandardMaterial({map:tex(wallCanvas,rx,b.floors),emissiveMap:tex(maskCanvas,rx,b.floors),
    emissive:new THREE.Color(0,0,0),emissiveIntensity:1,roughness:0.85,metalness:0.05}); }
  var mX=mk(rxX), mZ=mk(rxZ);
  var roof=new THREE.MeshStandardMaterial({color:0x474c54,roughness:0.9,emissive:new THREE.Color(0,0,0),emissiveIntensity:0.3});
  var mesh=new THREE.Mesh(new THREE.BoxGeometry(b.w,b.h,b.d),[mX,mX,roof,roof,mZ,mZ]);
  mesh.position.set(b.x,b.h/2,b.z); mesh.castShadow=true; mesh.receiveShadow=true; mesh.userData.i=i;
  scene.add(mesh); meshes.push(mesh);
  if(b.cat==='Kdg'){
    var cone=new THREE.Mesh(coneGeo,roof); cone.scale.set(b.w/Math.SQRT2,3.2,b.d/Math.SQRT2);
    cone.position.set(b.x,b.h+1.6,b.z); cone.castShadow=true; scene.add(cone);
  } else {
    for(var k=0;k<2;k++){
      var hv=new THREE.Mesh(new THREE.BoxGeometry(3,1.6,3),new THREE.MeshStandardMaterial({color:0x8a9099,roughness:0.8}));
      hv.position.set(b.x+(rnd()-0.5)*b.w*0.6,b.h+0.8,b.z+(rnd()-0.5)*b.d*0.6); hv.castShadow=true; scene.add(hv);
    }
  }
  var ring=null;
  if(b.priority===1){
    ring=new THREE.Mesh(ringGeo,new THREE.MeshBasicMaterial({color:0xff3b30,transparent:true,opacity:0.9,fog:false}));
    ring.rotation.x=Math.PI/2; var r=Math.max(b.w,b.d)*0.62; ring.scale.set(r,r,r); ring.position.set(b.x,b.h+9,b.z); scene.add(ring);
  }
  B.push({b:b,mesh:mesh,mX:mX,mZ:mZ,roof:roof,ring:ring});
});

// apply week + colour mode
var WHITE=new THREE.Color(1,1,1), GREY=new THREE.Color(0.72,0.75,0.78), WARM=new THREE.Color(1,0.85,0.6);
function applyWeek(){
  var tot=0;
  B.forEach(function(o){
    var b=o.b, v=b.vals[week], col, ei, ri;
    if(mode==='cat'){
      var cc=new THREE.Color(CAT[b.cat]);
      col=new THREE.Color(1,1,1).lerp(cc,0.5);
      o.mX.color.copy(col); o.mZ.color.copy(col);
      o.mX.emissive.copy(WARM); o.mZ.emissive.copy(WARM);
      o.mX.emissiveIntensity=o.mZ.emissiveIntensity=night?1.0:0.0;
      o.roof.emissive.copy(cc); o.roof.emissiveIntensity=0.35;
    } else if(v===null||v===undefined||b.excluded){
      o.mX.color.copy(GREY); o.mZ.color.copy(GREY);
      o.mX.emissive.setRGB(0,0,0); o.mZ.emissive.setRGB(0,0,0);
      o.roof.emissive.setRGB(0,0,0);
    } else {
      var t=Math.pow(Math.min(1,(v/b.area)/D.vmax),GAMMA), rgb=ramp(t);
      o.mX.color.copy(WHITE); o.mZ.color.copy(WHITE);
      o.mX.emissive.setRGB(rgb[0],rgb[1],rgb[2]); o.mZ.emissive.setRGB(rgb[0],rgb[1],rgb[2]);
      ei=(night?1.9:1.0)*(0.35+0.65*t);
      o.mX.emissiveIntensity=o.mZ.emissiveIntensity=ei;
      o.roof.emissive.setRGB(rgb[0],rgb[1],rgb[2]); o.roof.emissiveIntensity=night?0.8:0.65;
    }
    if(v!==null&&v!==undefined&&!b.excluded) tot+=v;
  });
  var isF=week>=NH;
  $('wk').textContent=fmtDate(D.weeks[week]);
  $('ph').textContent=isF?'FORECAST':'ACTUAL'; $('ph').className='tag '+(isF?'fcs':'act');
  $('tot').textContent=fmt(tot)+' kWh/week';
  $('co2').textContent=(tot*D.ef/1000).toFixed(1)+' t CO2e/week';
  var tp=D.temp[week]; $('tmp').textContent=(tp===null?'-':tp.toFixed(1)+' \u00b0C');
  $('snowflag').textContent=(tp!==null&&tp<=1)?'\u2744':'';
  $('slider').value=week;
  $('legtitle').innerHTML=(mode==='heat')?'<b>Energy intensity</b> (kWh/m\u00b2 per week)':'<b>Building type</b>';
  $('legbar').style.display=(mode==='heat')?'block':'none'; $('legscale').style.display=(mode==='heat')?'flex':'none';
  if(selected>=0) showSel(selected);
}

function setNight(n){
  night=n;
  var bg=n?'linear-gradient(#050a18,#1a2744)':'linear-gradient(#7fb2e5,#dfeaf3)';
  wrap.style.background=bg;
  var fogc=n?0x1a2744:0xdfeaf3; scene.fog.color.setHex(fogc);
  hemi.intensity=n?0.18:0.6; sun.intensity=n?0.06:1.15;
  applyWeek();
}

// tooltip + selection
var ray=new THREE.Raycaster(), mouse=new THREE.Vector2(), tip=$('tip'), downX=0, downY=0;
function info(b){
  var v=b.vals[week], s='<b>Building '+b.id+'</b> &middot; '+CATN[b.cat]+'<br><span class="k">Floor area:</span> '+fmt(b.area)+' m&sup2; (est. '+b.floors+' floors)<br>';
  if(b.excluded) return s+'<span class="k">Excluded from scoring (large data gaps).</span>';
  s+='<span class="k">This week:</span> '+fmt(v)+' kWh &middot; '+(v===null?'-':(v/b.area).toFixed(2))+' kWh/m&sup2;<br>';
  s+='<span class="k">Next 13 wks:</span> '+fmt(b.f13)+' kWh<br><span class="k">Model:</span> '+b.model+' &middot; hold-out MAPE '+(b.mape===null?'-':b.mape.toFixed(1)+'%')+'<br><b>'+b.action+'</b>';
  return s;
}
function pick(e){
  var r=canvas.getBoundingClientRect();
  mouse.x=((e.clientX-r.left)/r.width)*2-1; mouse.y=-((e.clientY-r.top)/r.height)*2+1;
  ray.setFromCamera(mouse,camera);
  var h=ray.intersectObjects(meshes,false);
  return (h&&h.length)?h[0].object.userData.i:-1;
}
canvas.addEventListener('mousemove',function(e){
  var i=pick(e);
  if(i<0){ tip.style.display='none'; canvas.style.cursor='grab'; return; }
  var r=canvas.getBoundingClientRect();
  tip.innerHTML=info(D.b[i]); tip.style.display='block'; canvas.style.cursor='pointer';
  tip.style.left=Math.min(e.clientX-r.left+16,r.width-280)+'px'; tip.style.top=Math.max(8,e.clientY-r.top+16)+'px';
});
canvas.addEventListener('mouseleave',function(){ tip.style.display='none'; });
canvas.addEventListener('mousedown',function(e){ downX=e.clientX; downY=e.clientY; });
canvas.addEventListener('click',function(e){
  if(Math.abs(e.clientX-downX)>4||Math.abs(e.clientY-downY)>4) return;
  selected=pick(e); if(selected>=0) showSel(selected); else $('sel').style.display='none';
});
function showSel(i){
  var b=D.b[i]; $('sel').style.display='block';
  $('seltxt').innerHTML=info(b);
  var c=$('spark'), g=c.getContext('2d'), W=c.width, H=c.height;
  g.clearRect(0,0,W,H);
  var vals=b.vals, mx=0; vals.forEach(function(v){ if(v!==null&&v>mx) mx=v; }); if(mx<=0) return;
  var x=function(k){ return 6+(W-12)*k/(N-1); }, y=function(v){ return H-8-(H-18)*v/mx; };
  g.fillStyle='rgba(192,86,33,0.22)'; g.fillRect(x(NH),4,W-6-x(NH),H-12);
  g.strokeStyle='#8fd3ff'; g.lineWidth=1.6; g.beginPath(); var st=false;
  vals.forEach(function(v,k){ if(v===null){ st=false; return; } if(!st){ g.moveTo(x(k),y(v)); st=true; } else g.lineTo(x(k),y(v)); });
  g.stroke();
  g.strokeStyle='#ffffff'; g.lineWidth=1; g.beginPath(); g.moveTo(x(week),4); g.lineTo(x(week),H-6); g.stroke();
}

// UI
$('slider').max=N-1;
$('slider').addEventListener('input',function(){ week=parseInt(this.value,10); applyWeek(); });
function stepPlay(){ week=(week+1)%N; applyWeek(); }
function setPlaying(p){
  playing=p; $('play').innerHTML=p?'&#10073;&#10073; Pause':'&#9654; Play';
  if(timer){ clearInterval(timer); timer=null; }
  if(p) timer=setInterval(stepPlay,parseInt($('speed').value,10));
}
$('play').addEventListener('click',function(){ setPlaying(!playing); });
$('speed').addEventListener('change',function(){ if(playing) setPlaying(true); });
$('mode').addEventListener('change',function(){ mode=this.value; applyWeek(); });
$('night').addEventListener('change',function(){ setNight(this.checked); });
$('reset').addEventListener('click',resetView);

function resize(){
  var w=wrap.clientWidth, h=wrap.clientHeight; if(!w||!h) return;
  renderer.setSize(w,h,false); camera.aspect=w/h; camera.updateProjectionMatrix();
}
if(window.ResizeObserver){ new ResizeObserver(resize).observe(wrap); }
window.addEventListener('resize',resize); resize();

// animation loop
var clock=new THREE.Clock(), snowCol=new THREE.Color(0xeef3f7), grassCol=new THREE.Color(0x6f8f5a), target=new THREE.Color();
function animate(){
  requestAnimationFrame(animate);
  var dt=Math.min(clock.getDelta(),0.1), t=clock.elapsedTime;
  controls.update();
  var cold=(D.temp[week]!==null&&D.temp[week]<=1);
  target.copy(cold?snowCol:grassCol); if(night) target.multiplyScalar(0.3);
  groundMat.color.lerp(target,0.06);
  var showRings=$('rings').checked;
  B.forEach(function(o){ if(o.ring){ o.ring.visible=showRings; var s=1+0.08*Math.sin(t*3); var r=Math.max(o.b.w,o.b.d)*0.62*s; o.ring.scale.set(r,r,r); } });
  var on=cold&&$('snowtoggle').checked; snow.visible=on;
  if(on){
    var a=sg.attributes.position.array;
    for(var i=0;i<SN;i++){
      a[3*i+1]-=dt*14; a[3*i]+=Math.sin(t+i)*dt*1.5;
      if(a[3*i+1]<0){ a[3*i+1]=E*0.9; }
    }
    sg.attributes.position.needsUpdate=true;
  }
  renderer.render(scene,camera);
}
applyWeek(); setNight(false); animate();
window.__twin={D:D,setWeek:function(i){week=i;applyWeek();},nbuildings:B.length};
}
})();
</script></body></html>'''


def twin_html(payload):
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    return TWIN_TEMPLATE.replace("__DATA__", data)


# =========================================================================
# 3. WEBSITE (Streamlit + Plotly)
# =========================================================================
def run_app():
    import streamlit as st
    import plotly.graph_objects as go

    st.set_page_config(page_title="Drammen Energy Forecast", page_icon="⚡", layout="wide")
    st.title("⚡ Sustainability Demand Forecasting - Drammen buildings")

    # ---------- data / pipeline bootstrap
    if not results_exist():
        src = find_source()
        if src is None:
            st.warning(f"Upload {DEFAULT_ZIP} (or place it next to this file).")
            up = st.file_uploader("Building data zip", type="zip")
            if up is not None:
                with open(os.path.join(HERE, DEFAULT_ZIP), "wb") as f:
                    f.write(up.getbuffer())
                st.rerun()
            st.stop()
        bar = st.progress(0.0, text="Starting...")
        st.info("Building results (cleaning data, training and backtesting all models). This can take several minutes; it only happens when results are missing or out of date.")
        run_pipeline(src, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        st.rerun()

    @st.cache_data(show_spinner=False)
    def load(token):
        return load_results()

    R = load(os.path.getmtime(os.path.join(OUT, "summary.json")))
    S, fc0, wk, seg = R["summary"], R["fc"], R["wk"], R["seg"]
    metrics, plan, bt = R["metrics"], R["plan"], R["bt"]

    # ---------- sidebar
    sb = st.sidebar
    sb.header("Controls")
    ef = sb.slider("Emission factor (kg CO2e / kWh)", 0.0, 0.5, float(S["ef"]), 0.005,
                   help="Assumption - Norwegian grid is very low-carbon. Not in the data.")
    sb.subheader("Scenario")
    dT = sb.slider("Temperature vs normal (°C)", -6.0, 6.0, 0.0, 0.5)
    price = sb.slider("Electricity price change (%)", -30, 100, 0, 5)
    elast = sb.slider("Price elasticity (assumption)", -0.5, 0.0, -0.10, 0.01)
    eff = sb.slider("Efficiency programme saving (%)", 0, 30, 0, 1)
    eff_cats = sb.multiselect("Programme applies to", CATS, default=CATS, format_func=lambda c: CAT_NAMES[c])
    p = dict(dT=dT, price=price, elast=elast, eff=eff, eff_cats=eff_cats)
    if sb.button("Re-run all forecasting"):
        src = find_source()
        if src:
            bar = sb.progress(0.0)
            run_pipeline(src, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
            st.cache_data.clear()
            st.rerun()
    miss = [m for m, ok in (("statsmodels (ETS, SARIMAX)", S["has_statsmodels"]), ("prophet", S["has_prophet"])) if not ok]
    if miss:
        sb.warning("Not installed when forecasts were built: " + ", ".join(miss) +
                   ". Install them and press Re-run to add those models.")

    fc = scenario_apply(fc0, R["sens"], p)
    scn_on = (dT != 0) or (price != 0) or (eff != 0)

    last_hist = seg[seg.category == "TOTAL"].week_start.max()
    ok_wk = wk[(~wk.excluded_from_scoring) & (wk.week_start <= last_hist)]
    piv = ok_wk.pivot(index="week_start", columns="building_id", values="kwh_clean")
    cat_of = ok_wk.groupby("building_id")["category"].first().to_dict()
    area_of = ok_wk.groupby("building_id")["floor_area_m2"].first().to_dict()

    def hist_of(c):
        return seg[(seg.category == c) & (seg.week_start <= last_hist)].set_index("week_start")["kwh"]

    def band_fig(hist, f, title, base=None, n_hist=104):
        fig = go.Figure()
        col = "rgba(69,123,157,%s)"
        fig.add_trace(go.Scatter(x=f.week, y=f.hi95, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.week, y=f.lo95, fill="tonexty", fillcolor=col % 0.15, line=dict(width=0), name="95% interval"))
        fig.add_trace(go.Scatter(x=f.week, y=f.hi80, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.week, y=f.lo80, fill="tonexty", fillcolor=col % 0.30, line=dict(width=0), name="80% interval"))
        h = hist.iloc[-n_hist:]
        fig.add_trace(go.Scatter(x=h.index, y=h.values, name="Actual", line=dict(color="#222")))
        if base is not None:
            fig.add_trace(go.Scatter(x=base.week, y=base.point, name="Baseline forecast", line=dict(color="#888", dash="dot")))
        fig.add_trace(go.Scatter(x=f.week, y=f.point, name="Forecast" + (" (scenario)" if base is not None else ""),
                                 line=dict(color="#e76f51", dash="dash", width=3)))
        fig.update_traces(mode="lines")   # plotly adds dots to short lines by default
        fig.update_layout(title=title, yaxis_title="kWh / week", height=420, margin=dict(t=50, b=10),
                          legend=dict(orientation="h", y=-0.2))
        return fig

    tabs = st.tabs(["Dashboard", "Building explorer", "Forecast engine", "Energy simulation",
                    "3D digital twin", "Planning table", "Reliability & data quality", "Memo"])

    # ================= Dashboard
    with tabs[0]:
        tot = fc[fc.segment == "TOTAL"]
        h_tot = hist_of("TOTAL")
        last13 = h_tot.iloc[-13:].sum()
        ly13 = h_tot.iloc[-52:-39].sum()
        fsum = tot.point.sum()
        pk = tot.loc[tot.point.idxmax()]
        c = st.columns(4)
        c[0].metric("Next 13 weeks (kWh)", f"{fsum:,.0f}", f"{100*(fsum/last13-1):+.1f}% vs last 13 wks")
        c[1].metric("vs same weeks last year", f"{100*(fsum/ly13-1):+.1f}%")
        c[2].metric("Emissions (t CO2e)", f"{fsum*ef/1000:,.1f}")
        c[3].metric("Peak week", f"{pk.week:%d %b %Y}", f"{pk.point/1000:,.0f} MWh")
        if scn_on:
            st.info("Scenario controls in the sidebar are active - figures include the scenario.")
        base_tot = fc0[fc0.segment == "TOTAL"] if scn_on else None
        st.plotly_chart(band_fig(h_tot, tot, "Weekly demand: all buildings (history + 13-week forecast)", base_tot))

        sel = st.multiselect("Show categories", CATS, default=CATS, format_func=lambda x: CAT_NAMES[x])
        b_ids = [b for b in piv.columns if cat_of[b] in sel]
        bf = fc[(fc.level == "building")].copy()
        bf["bid"] = bf.segment.astype(int)
        fc13 = bf.groupby("bid")["point"].sum()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[str(b) for b in b_ids], y=[piv[b].iloc[-13:].sum() for b in b_ids], name="Last 13 weeks (actual)", marker_color="#999"))
        fig.add_trace(go.Bar(x=[str(b) for b in b_ids], y=[fc13.get(b, np.nan) for b in b_ids], name="Next 13 weeks (forecast)", marker_color="#e76f51"))
        fig.update_layout(barmode="group", title="Building-wise energy consumption", xaxis=dict(type="category", title="Building ID"),
                          yaxis_title="kWh over 13 weeks", height=400, margin=dict(t=50))
        st.plotly_chart(fig)

        st.subheader("Success criteria")
        cvc_, cvb_ = 100 * S["cv_cat_beats"] / S["cv_cat_total"], 100 * S["cv_bld_beats"] / S["cv_bld_total"]
        pc, pb = 100 * S["cat_beats"] / S["cat_total"], 100 * S["bld_beats"] / S["bld_total"]
        crit = pd.DataFrame([
            ["Beats seasonal naive - categories (52-week test)", f"{S['cv_cat_beats']}/{S['cv_cat_total']} ({cvc_:.0f}%)", ">= 70%", "PASS" if cvc_ >= 70 else "FAIL"],
            ["Beats seasonal naive - buildings (52-week test)", f"{S['cv_bld_beats']}/{S['cv_bld_total']} ({cvb_:.0f}%)", ">= 70%", "PASS" if cvb_ >= 70 else "FAIL"],
            ["Beats seasonal naive - categories (last 13 weeks only)", f"{S['cat_beats']}/{S['cat_total']} ({pc:.0f}%)", ">= 70%", "PASS" if pc >= 70 else "FAIL"],
            ["Beats seasonal naive - buildings (last 13 weeks only)", f"{S['bld_beats']}/{S['bld_total']} ({pb:.0f}%)", ">= 70%", "PASS" if pb >= 70 else "FAIL"],
            ["Overall MAPE, total demand (last 13 weeks)", f"{S['total_mape_hold']:.1f}%", "< 15%", "PASS" if S["total_mape_hold"] < 15 else "FAIL"],
            ["Overall MAPE, total demand (52-week test)", f"{S['total_cv_mape']:.1f}% (naive {S['total_snaive_52w']:.1f}%)", "< 15%", "PASS" if S["total_cv_mape"] < 15 else "FAIL"],
        ], columns=["Criterion", "Result", "Target", "Status"])
        st.dataframe(crit, hide_index=True)
        st.caption("52-week test: each model is chosen on three rolling origins and scored on the fourth, rotating, so all of 2021 is out-of-sample. The 13-week row uses one untouched window and is noisier.")

    # ================= Building explorer
    with tabs[1]:
        bids = list(piv.columns)
        b = st.selectbox("Choose a building", bids,
                         format_func=lambda x: f"{x} - {CAT_NAMES[cat_of[x]]} - {area_of[x]:,.0f} m²")
        f = fc[fc.segment == str(b)]
        base_b = fc0[fc0.segment == str(b)] if scn_on else None
        st.plotly_chart(band_fig(piv[b], f, f"Building {b}: history and 13-week forecast", base_b))
        m = metrics[(metrics.segment == str(b)) & (metrics.level == "building")]
        ch = m[m.chosen].iloc[0]
        r = plan[plan.building_id == b].iloc[0]
        c = st.columns(4)
        c[0].metric("Chosen model", ch.model)
        c[1].metric("Hold-out MAPE", f"{ch.mape_hold:.1f}%", f"seasonal naive {ch.snaive_mape_hold:.1f}%", delta_color="off")
        c[2].metric("Forecast 13 wks (kWh)", f"{f.point.sum():,.0f}")
        c[3].metric("Emissions (kg CO2e)", f"{f.point.sum()*ef:,.0f}")
        st.caption(f"Intensity forecast {r.intensity_kwh_m2_13w:.1f} kWh/m² vs category median "
                   f"{r.category_median_intensity:.1f} - action: **{r.action}**")
        g = bt[(bt.segment == str(b)) & (bt.level == "building") & (bt.model == ch.model)].sort_values("week")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=g.week, y=g.actual, name="Actual", line=dict(color="#222")))
        fig.add_trace(go.Scatter(x=g.week, y=g.forecast, name="Predicted (backtest)", line=dict(color="#e76f51", dash="dash")))
        fig.add_vrect(x0=g[g.fold == 3].week.min(), x1=g[g.fold == 3].week.max(), fillcolor="grey", opacity=0.12, line_width=0,
                      annotation_text="hold-out")
        fig.update_layout(title="Actual vs predicted (rolling-origin backtest, 2021)", yaxis_title="kWh / week", height=380, margin=dict(t=50))
        st.plotly_chart(fig)
        st.download_button("Download this building's forecast (CSV)", f.to_csv(index=False), f"forecast_{b}.csv")

    # ================= Forecast engine
    with tabs[2]:
        sg = st.selectbox("Segment", CATS + ["TOTAL"], format_func=lambda x: CAT_NAMES[x])
        mm = metrics[(metrics.segment == sg) & (metrics.level == "category")].copy()
        show = mm[["model", "mape_sel", "bias_sel", "mape_hold", "bias_hold", "chosen"]].rename(columns={
            "mape_sel": "MAPE selection folds %", "bias_sel": "Bias selection %", "mape_hold": "MAPE hold-out %",
            "bias_hold": "Bias hold-out %", "chosen": "Chosen"}).round(2)
        st.dataframe(show, hide_index=True)
        st.caption("Selection folds (3 x 13 weeks) pick the model; the hold-out (last 13 weeks) is never used for selection.")
        g = bt[(bt.segment == sg) & (bt.level == "category")].sort_values("week")
        fig = go.Figure()
        a = g[g.model == g.model.iloc[0]]
        fig.add_trace(go.Scatter(x=a.week, y=a.actual, name="Actual", line=dict(color="#222", width=3)))
        for mn, gg in g.groupby("model"):
            fig.add_trace(go.Scatter(x=gg.week, y=gg.forecast, name=mn, mode="lines+markers", marker=dict(size=4), opacity=0.8))
        fig.add_vrect(x0=a[a.fold == 3].week.min(), x1=a[a.fold == 3].week.max(), fillcolor="grey", opacity=0.12, line_width=0, annotation_text="hold-out")
        fig.update_layout(title=f"Backtest charts - {CAT_NAMES[sg]}", yaxis_title="kWh / week", height=430, margin=dict(t=50), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig)
        f = fc[(fc.segment == sg) & (fc.level == "category")]
        st.plotly_chart(band_fig(hist_of(sg), f, f"{CAT_NAMES[sg]}: reconciled forecast with 80/95% intervals",
                                 fc0[(fc0.segment == sg) & (fc0.level == "category")] if scn_on else None))
        st.caption("Reconciled so the four category forecasts add up exactly to TOTAL (OLS reconciliation).")
        st.download_button("Download all forecasts (CSV)", fc.to_csv(index=False), "forecast_all.csv")

        st.subheader(f"Trend, seasonality and holiday effects - {CAT_NAMES[sg]}")
        from plotly.subplots import make_subplots
        ysg = hist_of(sg)
        dec = decompose(ysg)
        figd = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                             subplot_titles=("Observed", "Trend (52-week moving average)", "Seasonal (yearly pattern)", "Remainder (weather, closures, noise)"))
        for i, col in enumerate(["observed", "trend", "seasonal", "remainder"]):
            figd.add_trace(go.Scatter(x=dec.index, y=dec[col], mode="lines", showlegend=False, line=dict(color="#e76f51" if col == "trend" else "#264653")), row=i + 1, col=1)
        figd.update_layout(height=640, margin=dict(t=40, b=10))
        st.plotly_chart(figd)
        st.caption(f"Seasonal strength: {100*dec.attrs.get('seasonal_strength', float('nan')):.0f}% of the variation outside the trend is the repeating yearly pattern.")
        ya = ysg.to_frame("kwh")
        ya["year"] = ya.index.isocalendar().year.values
        ya["week"] = ya.index.isocalendar().week.astype(int).values
        figs = go.Figure()
        for yr, gy in ya.groupby("year"):
            figs.add_trace(go.Scatter(x=gy.week, y=gy.kwh, mode="lines", name=str(yr)))
        figs.update_layout(title="Seasonal plot: the same weeks in each year (2020 spring = COVID, 2020 winter was unusually warm)",
                           xaxis_title="ISO week", yaxis_title="kWh / week", height=380, margin=dict(t=50))
        st.plotly_chart(figs)
        he = holiday_effect(ysg, norwegian_holidays(range(2017, 2025)))
        figh = go.Figure(go.Bar(x=he["group"], y=he["mean_pct"], text=[f"{v:+.1f}% (n={n})" for v, n in zip(he["mean_pct"], he["weeks"])], textposition="outside"))
        figh.update_layout(title="Holiday effect: demand in holiday weeks vs the two adjacent weeks (%)", yaxis_title="%", height=360, margin=dict(t=50))
        st.plotly_chart(figh)

    # ================= Simulation
    with tabs[3]:
        st.subheader("Energy simulation")
        st.write("Press **Play**: the playback runs through the last 26 weeks of actual demand and then the 13-week "
                 "forecast. Use the sidebar sliders to see how a colder winter, a price change or an efficiency programme changes it.")
        bf = fc[fc.level == "building"].copy()
        bf["bid"] = bf.segment.astype(int)
        fpiv = bf.pivot(index="week", columns="bid", values="point")
        cols = sorted(piv.columns, key=lambda x: (cat_of[x], x))
        hw, fw = piv.index[-26:], fpiv.index
        weeks = list(hw) + list(fw)
        vals = [piv.loc[w, cols].values for w in hw] + [fpiv.loc[w, cols].values for w in fw]
        colors = [CAT_COLORS[cat_of[x]] for x in cols]
        labels = [str(x) for x in cols]
        ymax = float(np.nanmax([np.nanmax(v) for v in vals])) * 1.1
        ttl = lambda i: f"{weeks[i]:%d %b %Y} - {'ACTUAL' if i < len(hw) else 'FORECAST' + (' (scenario)' if scn_on else '')}"
        play = dict(type="buttons", showactive=False, x=0, y=-0.18, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=450, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])
        fig = go.Figure(
            data=[go.Bar(x=labels, y=vals[0], marker_color=colors)],
            frames=[go.Frame(data=[go.Bar(x=labels, y=vals[i], marker_color=colors)], name=str(i),
                             layout=go.Layout(title_text=ttl(i))) for i in range(len(weeks))])
        fig.update_layout(title_text=ttl(0), yaxis=dict(range=[0, ymax], title="kWh / week"), height=480,
                          xaxis=dict(type="category", title="Building ID (coloured by category)"), updatemenus=[play],
                          sliders=[dict(active=0, x=0.15, len=0.82, y=-0.12, steps=[
                              dict(method="animate", label=f"{weeks[i]:%d %b}", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                              for i in range(len(weeks))])])
        st.plotly_chart(fig)
        st.caption("Colours: " + ", ".join(f"{CAT_NAMES[k]}" for k in CATS) + " (see legend in the Building explorer).")

        # baseline vs scenario total, revealed week by week
        ht = hist_of("TOTAL").iloc[-52:]
        tb = fc0[fc0.segment == "TOTAL"].set_index("week")["point"]
        ts = fc[fc.segment == "TOTAL"].set_index("week")["point"]
        xs = list(ht.index) + list(tb.index)
        nh = len(ht)
        ya = list(ht.values) + [None] * len(tb)
        yb = [None] * (nh - 1) + [ht.values[-1]] + list(tb.values)
        ys = [None] * (nh - 1) + [ht.values[-1]] + list(ts.values)
        def fr(k):
            cut = lambda v: v[:k]
            return [go.Scatter(x=xs[:k], y=cut(ya)), go.Scatter(x=xs[:k], y=cut(yb)), go.Scatter(x=xs[:k], y=cut(ys))]
        ymx = max(v for v in ya + yb + ys if v is not None) * 1.1
        fig2 = go.Figure(
            data=[go.Scatter(x=xs[:1], y=ya[:1], name="Actual", line=dict(color="#222")),
                  go.Scatter(x=xs[:1], y=yb[:1], name="Baseline forecast", line=dict(color="#888", dash="dot")),
                  go.Scatter(x=xs[:1], y=ys[:1], name="Scenario forecast", line=dict(color="#e76f51", width=3, dash="dash"))],
            frames=[go.Frame(data=fr(k), name=str(k)) for k in range(1, len(xs) + 1)])
        fig2.update_layout(title="Baseline vs scenario demand (all buildings)", height=420, margin=dict(t=50),
                           xaxis=dict(range=[xs[0], xs[-1]]), yaxis=dict(range=[0, ymx], title="kWh / week"),
                           updatemenus=[play], legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig2)
        d = ts.sum() - tb.sum()
        st.metric("Scenario impact over 13 weeks", f"{d:,.0f} kWh", f"{100*d/tb.sum():+.1f}%  |  {d*ef/1000:+,.1f} t CO2e", delta_color="inverse")
        sens_t = R["sens"].get("TOTAL", 0)
        st.caption(f"Estimated temperature sensitivity of total demand: {100*(np.exp(sens_t)-1):+.1f}% per +1 °C "
                   "(from same-week deviations in 2018-2021). Price elasticity and the efficiency saving are assumptions you set.")

    # ================= 3D digital twin
    with tabs[4]:
        st.subheader("3D digital twin")
        st.caption("Drag to rotate, scroll to zoom, hover a building for details, click it for its 39-week curve. "
                   "Window glow and roof colour show energy intensity (kWh/m²) for the selected week; press Play to "
                   "run through 26 weeks of actuals and the 13-week forecast. Sidebar scenario sliders apply here too. "
                   "Positions are schematic (the data has no GPS) and heights are estimated from floor area. "
                   "Snow is shown when the weekly mean temperature is at or below 1 °C.")
        pl3 = make_plan(fc[fc.level == "building"], wk, metrics, R["report"], ef)
        payload = build_twin_payload(wk, fc[fc.level == "building"], pl3, last_hist, dT, ef)
        html3d = twin_html(payload)
        try:
            import streamlit.components.v1 as components
            components.html(html3d, height=680, scrolling=False)
        except Exception as exc:
            st.warning(f"Could not embed the 3D view here ({exc}). Use the download below and open it in your browser.")
        st.download_button("Download standalone 3D page (open in Chrome / Edge)", html3d,
                           "digital_twin_3d.html", mime="text/html")

    # ================= Planning table
    with tabs[5]:
        st.subheader("Which sites to target for energy and emission cuts")
        pl = make_plan(fc[fc.level == "building"], wk, metrics, R["report"], ef)
        cats_f = st.multiselect("Filter category", CATS, default=CATS, format_func=lambda c: CAT_NAMES[c], key="plcat")
        v = pl[pl.category.isin(cats_f)].copy()
        v["peak_week"] = pd.to_datetime(v["peak_week"]).dt.date
        st.dataframe(v.round(1), hide_index=True)
        st.download_button("Download planning table (CSV)", pl.to_csv(index=False), "planning_table.csv")
        top = v[v.excess_kwh > 0].sort_values("excess_kwh", ascending=False).head(15)
        fig = go.Figure(go.Bar(x=top.building_id.astype(str), y=top.co2_saving_kg / 1000, marker_color=[CAT_COLORS[c] for c in top.category]))
        fig.update_layout(title="Potential emission saving if brought to category-median intensity (t CO2e, 13 weeks)",
                          xaxis=dict(type="category", title="Building ID"), yaxis_title="t CO2e", height=380, margin=dict(t=50))
        st.plotly_chart(fig)
        st.caption("Excess = forecast kWh above the category median kWh/m² x floor area. A screening rule, not an audit.")

    # ================= Reliability & data quality
    with tabs[6]:
        rel = reliability(bt, metrics, R["report"])
        st.subheader("Where the forecast is least reliable")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=[CAT_NAMES[k] for k in rel["by_cat"].index], y=rel["by_cat"].values))
            fig.update_layout(title="Hold-out MAPE by category (%)", height=320, margin=dict(t=50))
            st.plotly_chart(fig)
        with c2:
            fig = go.Figure(go.Bar(x=[MONTHS[m - 1] for m in rel["by_month"].index], y=rel["by_month"].values))
            fig.update_layout(title="Mean abs % error by month (category level, 2021 backtests)", height=320, margin=dict(t=50))
            st.plotly_chart(fig)
        st.write(f"- {rel['bld_over25']} of {rel['bld_n']} buildings have hold-out MAPE above 25%.")
        st.write("Worst buildings (hold-out MAPE %):")
        st.dataframe(rel["worst_bld"][["segment", "model", "mape_hold", "snaive_mape_hold"]].round(1), hide_index=True)
        st.markdown("**Why:** COVID-19 in 2020 distorts the seasonal pattern; small kindergartens are noisy; future weather is "
                    "unknown (climatology is assumed); renovations and boiler changes cause level shifts; imputed weeks and "
                    "excluded buildings 6413 / 6428 reduce evidence; 52 backtest weeks give thin interval calibration.")
        st.subheader("Data quality report")
        st.dataframe(R["report"], hide_index=True)

    # ================= Memo
    with tabs[7]:
        st.markdown(R["memo"])
        try:
            import io
            relx = reliability(bt, metrics, R["report"])
            buf = io.BytesIO()
            memo_docx(S, plan, relx, float(S["ef"]), R["fc"], hist=hist_of("TOTAL"), target=buf)
            st.download_button("Download two-page memo (Word .docx)", buf.getvalue(), "planning_memo.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except Exception as exc:
            st.info(f"Word memo needs python-docx (pip install python-docx). ({exc})")
        st.download_button("Download memo (Markdown)", R["memo"], "planning_memo.md")


# =========================================================================
if __name__ == "__main__":
    if "--build" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--build", action="store_true")
        ap.add_argument("--source", default=find_source())
        ap.add_argument("--out", default=OUT)
        ap.add_argument("--ef", type=float, default=EF_DEFAULT)
        a = ap.parse_args()
        if not a.source:
            sys.exit(f"Put {DEFAULT_ZIP} next to this file or pass --source")
        print("statsmodels:", HAS_STATSMODELS, "| prophet:", HAS_PROPHET)
        print(json.dumps(run_pipeline(a.source, a.out, a.ef), indent=2))
    else:
        run_app()
