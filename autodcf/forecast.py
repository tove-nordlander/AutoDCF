"""Walk-forward forecasts of revenue growth and EBIT margin: one year ahead (model comparison) and one to five years ahead.

Design (fixed before the final sample was run):
* every test year Y, models are trained only on company-years whose outcome was filed before the first filing of Y;
* XGBoost hyper-parameters are tuned inside each training window (nested walk-forward: the last two training years
  are the inner validation set), so the test year never influences tuning;
* the model used in the product is chosen by the lowest MAE on the VALIDATION years only; the HOLDOUT years are
  reported for that pre-selected model and are never used for any choice;
* Bear/Bull ranges come from quantile-regression XGBoost (20th and 80th percentiles), conformally calibrated on
  earlier test years only (CQR); their coverage is tested out of sample.
"""
import itertools, os
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

VALID_YEARS = list(range(2014, 2018))      # model selection
HOLDOUT_YEARS = list(range(2018, 2026))    # reported out-of-sample evidence, never used for a choice

FEATS = ["g", "g_l1", "g_l2", "margin", "margin_l1", "margin_l2", "capex_rev", "da_rev", "cfo_rev", "nwc_rev",
         "debt_assets", "cash_assets", "turnover", "roa", "ln_rev", "ln_assets", "xs_g", "xs_margin", "sic_grp"]
NUM_FEATS = [f for f in FEATS if f != "sic_grp"]
CLIP = {"g": (-0.5, 1.5), "g_l1": (-0.5, 1.5), "g_l2": (-0.5, 1.5), "margin": (-1, 0.6), "margin_l1": (-1, 0.6),
        "margin_l2": (-1, 0.6), "capex_rev": (0, 1), "da_rev": (0, 0.5), "cfo_rev": (-1, 1), "nwc_rev": (-1, 2),
        "debt_assets": (0, 2), "cash_assets": (0, 1), "turnover": (0, 5), "roa": (-1, 0.5)}
LIN = {"y_g": ["g", "g_l1", "g_l2", "xs_g"], "y_margin": ["margin", "margin_l1", "margin_l2", "xs_margin"]}
LAST = {"y_g": "g", "y_margin": "margin"}
YCLIP = {"y_g": (-0.5, 1.5), "y_margin": (-1, 0.6)}
SIC_CATS = list(range(100))
NJ = os.cpu_count() or 4

BASE_XGB = dict(subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, objective="reg:absoluteerror",
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, n_jobs=NJ, random_state=0)
DEFAULT = dict(n_estimators=300, max_depth=3, learning_rate=0.03, min_child_weight=30)     # fixed settings (tuning made no reliable difference)
XGB_PARAMS = {**BASE_XGB, **DEFAULT}
GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=300, min_child_weight=w)      # 12 combinations
        for d, lr, w in itertools.product((2, 3, 5), (0.03, 0.1), (10, 50))]
QUANTILES = (0.2, 0.5, 0.8)

ML_MODELS = ["ols_lags", "ridge_all", "xgb_level", "xgb_delta", "xgb_tuned_level", "xgb_tuned_delta"]
MODELS = ["naive_last", "mean3", "xs_median"] + ML_MODELS


def prep(panel):
    d = panel.copy()
    for c, (lo, hi) in CLIP.items():
        d[c] = d[c].clip(lo, hi)
    d["sic_grp"] = pd.Categorical(d["sic_grp"], categories=SIC_CATS)   # industry is a label, not a number
    return d


def labelled(d, target=None):
    ok = d["g"].notna() & d["margin"].notna() & d["g_l1"].notna() & d["xs_g"].notna()
    return d[ok & d[target].notna()] if target else d[ok]


def xgb(params=None, **kw):
    return XGBRegressor(**{**BASE_XGB, **(params or DEFAULT), **kw})


def _y(train, target, delta):
    y = train[target].clip(*YCLIP[target])
    return y - train[LAST[target]] if delta else y


def tune(train, target, delta, feats=None):
    """Nested walk-forward: fit on rows whose outcome was public before the last two training years were filed,
    validate on those two years, return the grid point with the lowest MAE."""
    feats = feats or FEATS
    yrs = sorted(train["year"].unique())
    if len(yrs) < 4: return DEFAULT
    val = train[train["year"].isin(yrs[-2:])]
    fit = train[train["y_filed"] <= val["filed"].min()]
    if len(fit) < 500 or len(val) < 100: return DEFAULT
    yv = val[target].clip(*YCLIP[target]).values
    base = val[LAST[target]].values if delta else 0
    best, best_mae = DEFAULT, np.inf
    for p in GRID:
        pred = xgb(p).fit(fit[feats], _y(fit, target, delta)).predict(val[feats]) + base
        mae = np.abs(pred - yv).mean()
        if mae < best_mae: best, best_mae = p, mae
    return best


def predict_all(train, test, target, do_tune=True, feats=None):
    """All models for one target. Returns (predictions indexed like test, info)."""
    feats = feats or FEATS
    num = [f for f in feats if f != "sic_grp"]
    last, lin = LAST[target], LIN[target]
    ytr = train[target].clip(*YCLIP[target])
    out = pd.DataFrame(index=test.index)
    out["naive_last"] = test[last]
    out["mean3"] = test[lin[:3]].mean(axis=1)
    out["xs_median"] = test[lin[3]]
    med = train[lin].median()
    out["ols_lags"] = LinearRegression().fit(train[lin].fillna(med), ytr).predict(test[lin].fillna(med))
    med = train[num].median()
    out["ridge_all"] = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(train[num].fillna(med), ytr).predict(test[num].fillna(med))
    lvl = xgb().fit(train[feats], ytr)
    out["xgb_level"] = lvl.predict(test[feats])
    out["xgb_delta"] = xgb().fit(train[feats], ytr - train[last]).predict(test[feats]) + test[last].values
    info = {"model": lvl}
    if do_tune:
        pl, pdl = tune(train, target, False, feats), tune(train, target, True, feats)
        tl = xgb(pl).fit(train[feats], ytr)
        out["xgb_tuned_level"] = tl.predict(test[feats])
        out["xgb_tuned_delta"] = xgb(pdl).fit(train[feats], ytr - train[last]).predict(test[feats]) + test[last].values
        info.update(params_level=pl, params_delta=pdl, model=tl)
    # quantile regression on the change from last year -> Bear / Base-median / Bull
    qm = xgb(DEFAULT, objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES))
    q = np.sort(qm.fit(train[feats], ytr - train[last]).predict(test[feats]), axis=1) + test[last].values[:, None]
    for j, a in enumerate(QUANTILES):
        out[f"q{int(a * 100)}"] = q[:, j]
    return out, info


def walk_forward(panel, target, years=None, min_train=1000, do_tune=True, feats=None):
    years = years or (VALID_YEARS + HOLDOUT_YEARS)
    d = labelled(prep(panel), target)
    res, imps, params = [], [], {}
    for Y in years:
        test = d[d["year"] == Y]
        if test.empty: continue
        cutoff = test["filed"].min()
        train = d[d["y_filed"] <= cutoff]
        if len(train) < min_train: continue
        pred, info = predict_all(train, test, target, do_tune, feats)
        pred["y"] = test[target]; pred["year"] = Y; pred["cik"] = test["cik"]; pred["n_train"] = len(train)
        pred["filed"] = test["filed"]; pred["y_filed"] = test["y_filed"]          # for point-in-time calibration
        res.append(pred)
        m = info["model"]; imps.append(pd.Series(m.feature_importances_, index=feats or FEATS, name=Y))
        if do_tune: params[Y] = {"level": info["params_level"], "delta": info["params_delta"]}
    return conformalize(pd.concat(res)), pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False), params


def scores(res, models=None):
    rows = []
    for m in models or [m for m in MODELS if m in res]:
        e = (res[m] - res["y"]).dropna()
        rows.append((m, e.abs().mean(), np.sqrt((e ** 2).mean()), e.abs().median(), len(e)))
    return pd.DataFrame(rows, columns=["model", "MAE", "RMSE", "MedAE", "n"]).set_index("model")


def selection_cutoff(panel_or_res):
    """Date of the first holdout forecast: every choice must use only validation outcomes filed before it."""
    d = panel_or_res
    return pd.to_datetime(d.loc[d["year"].isin(HOLDOUT_YEARS), "filed"]).min()


def select_model(res):
    """Fixed rule: the non-naive model with the lowest MAE on validation forecasts whose outcome was filed before the
    first holdout forecast (so no choice uses information that appeared after the holdout started)."""
    v = res[res["year"].isin(VALID_YEARS)]
    if "y_filed" in res and "filed" in res:
        v = v[pd.to_datetime(v["y_filed"]) < selection_cutoff(res)]
    s = scores(v, [m for m in ML_MODELS if m in res])
    return s["MAE"].idxmin(), s


def cqr_adjust(past):
    """Asymmetric conformal adjustment (Romano et al., 2019) from earlier out-of-sample predictions:
    widen the lower bound by a and the upper bound by b so that 20% of past outcomes fall below and 20% above."""
    a = float(np.quantile(past["q20"] - past["y"], 0.8))
    b = float(np.quantile(past["y"] - past["q80"], 0.8))
    return a, b


def conformalize(res, min_past=200):
    """Adds cq20/cq80. Each test year Y is calibrated only on earlier forecasts whose OUTCOME had been filed before the
    first forecast of year Y was made (point in time: no outcome that was still unknown at that date is used)."""
    res = res.copy(); res["cq20"], res["cq80"] = np.nan, np.nan
    pit = "y_filed" in res and "filed" in res
    for Y in sorted(res["year"].unique()):
        mY = res["year"] == Y
        groups = res[mY].groupby(pd.to_datetime(res.loc[mY, "filed"]).dt.to_period("M")) if pit else [(None, res[mY])]
        for month, grp in groups:                              # forecasts filed in month M: outcomes filed before M only
            past = res[res["year"] < Y]
            if pit: past = past[pd.to_datetime(past["y_filed"]) < month.to_timestamp()]
            if len(past) < min_past: continue
            a, b = cqr_adjust(past)
            res.loc[grp.index, "cq20"] = grp["q20"] - a; res.loc[grp.index, "cq80"] = grp["q80"] + b
    return res


def coverage(res, lo="cq20", hi="cq80"):
    """Share of outcomes inside the interval (target 60%) and mean interval width."""
    r = res[res[lo].notna()]; y = r["y"]
    inside = (y >= r[lo]) & (y <= r[hi])
    return dict(coverage=float(inside.mean()), width=float((r[hi] - r[lo]).mean()),
                below=float((y < r[lo]).mean()), above=float((y > r[hi]).mean()), n=int(len(r)))


def compare(res, a, b, n_boot=2000, seed=0):
    """Loss difference |e_a| - |e_b| (negative = a better): per-year t-test and company-cluster bootstrap."""
    from scipy import stats
    d = ((res[a] - res["y"]).abs() - (res[b] - res["y"]).abs()).dropna()
    sub = res.loc[d.index]
    by_year = d.groupby(sub["year"]).mean()
    t, p = stats.ttest_1samp(by_year, 0.0)
    rng = np.random.default_rng(seed)
    cl = d.groupby(sub["cik"]).agg(["sum", "count"])
    s, c = cl["sum"].values, cl["count"].values
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean_diff=float(d.mean()), year_t=float(t), year_p=float(p), n_years=int(len(by_year)),
                years_better=int((by_year < 0).sum()), ci_lo=float(lo), ci_hi=float(hi))


# ------------------------------------------------------------------------------------------ multi-horizon (v2)
FEATS_BASE = list(FEATS)
FEATS_ROIC = FEATS_BASE + ["roic", "reinv"]
from .extras import FEATS_Q, FEATS_MKT, FEATS_MACRO                      # latest-quarter, market and macro variables (point-in-time)
FEATS_FQ = FEATS_BASE + FEATS_Q                                          # fundamentals + latest quarter: independent of the share price
FEATS_EXT = FEATS_BASE + FEATS_Q + FEATS_MKT                            # + share-price variables: more accurate, but the forecast then partly reflects the price
G_TERM_STUDY = 0.025
HORIZONS = (1, 2, 3, 4, 5)


def walk_forward_mh(panel, feats=None, first_test_year=VALID_YEARS[0], last_test_year=HOLDOUT_YEARS[-1], min_train=400, hs=HORIZONS,
                    mask=None):
    """Direct multi-horizon walk-forward. For every test year Y the models are trained only on rows whose outcome at
    horizon h was already public when the first Y-filing appeared. Output: one row per company-year with the actual
    growth/margin at each horizon and the ML forecast for it (NaN where the outcome or a model is not available)."""
    feats = list(feats or FEATS_BASE)
    d = prep(panel)
    d = d[d["g"].notna() & d["margin"].notna() & d["g_l1"].notna() & d["xs_g"].notna()]
    if mask is not None:                     # e.g. only rows with share-price data (training AND testing), see run_study_ext.py
        d = d[mask.reindex(d.index).fillna(False).astype(bool)]
    rows = []
    for Y in range(first_test_year, last_test_year + 1):
        test = d[d["year"] == Y]
        if test.empty: continue
        cutoff = test["filed"].min()
        out = pd.DataFrame(index=test.index)
        out["year"] = Y; out["cik"] = test["cik"]; out["g0"] = test["g"]; out["m0"] = test["margin"]
        out["m_lr"] = test[["margin", "margin_l1", "margin_l2"]].mean(axis=1)
        for h in hs:
            out[f"yg{h}"] = test[f"yg{h}"]; out[f"ym{h}"] = test[f"ym{h}"]
            tr = d[d[f"yf{h}"] <= cutoff]
            tr = tr[tr[f"yg{h}"].notna() & tr[f"ym{h}"].notna()]
            if len(tr) < min_train: continue
            xg = XGBRegressor(**XGB_PARAMS).fit(tr[feats], tr[f"yg{h}"].clip(*YCLIP["y_g"]))
            xm = XGBRegressor(**XGB_PARAMS).fit(tr[feats], tr[f"ym{h}"].clip(*YCLIP["y_margin"]) - tr["margin"])
            out[f"g_ml{h}"] = xg.predict(test[feats]); out[f"m_ml{h}"] = xm.predict(test[feats]) + test["margin"].values
            out[f"n_train{h}"] = len(tr)
        rows.append(out)
    return pd.concat(rows)


def mh_paths(res, gt=G_TERM_STUDY, hs=HORIZONS):
    """Add the baseline forecasts to a walk_forward_mh result: naive (last year repeated), v1 linear fade (the
    one-year-ahead ML forecast fading in a straight line to terminal growth / the 3-year mean margin in year 5)."""
    r = res.copy()
    for h in hs:
        w = (h - 1) / 4
        if f"g_ml1" in r:
            r[f"g_fade{h}"] = r["g_ml1"] + (gt - r["g_ml1"]) * w
            r[f"m_fade{h}"] = r["m_ml1"] + (r["m_lr"] - r["m_ml1"]) * w
        r[f"g_naive{h}"] = r["g0"]; r[f"m_naive{h}"] = r["m0"]
        r[f"g_nfade{h}"] = r["g0"] + (gt - r["g0"]) * w                                  # last year's values fading, as the app baseline
        r[f"m_nfade{h}"] = r["m0"] + (r["m_lr"] - r["m0"]) * w
    return r


def mh_scores(r, hs=HORIZONS, methods=("naive", "nfade", "fade", "ml"), years=None):
    """Growth and margin MAE by horizon, and error in cumulative revenue (|ln ratio|) and EBIT/revenue_0."""
    if years is not None: r = r[r.year.isin(years)]
    rows = []
    for h in hs:
        if f"g_ml{h}" not in r: continue
        ok = r[f"yg{h}"].notna() & r[f"g_ml{h}"].notna()
        sub = r[ok]
        ratio_act = np.ones(len(sub)); fc = {m: np.ones(len(sub)) for m in methods}
        for k in range(1, h + 1):
            ratio_act = ratio_act * (1 + sub[f"yg{k}"].clip(-0.9, 3).values) if f"yg{k}" in sub else ratio_act
            for m in methods:
                fc[m] = fc[m] * (1 + sub[f"g_{m}{k}"].clip(-0.9, 3).values)
        for m in methods:
            eg = (sub[f"g_{m}{h}"] - sub[f"yg{h}"]).abs()
            em = (sub[f"m_{m}{h}"] - sub[f"ym{h}"]).abs()
            erev = np.abs(np.log(fc[m]) - np.log(ratio_act))
            eebit = np.abs(sub[f"m_{m}{h}"].values * fc[m] - sub[f"ym{h}"].values * ratio_act)
            rows.append(dict(h=h, method=m, n=len(sub), g_MAE=eg.mean(), m_MAE=em.mean(), rev_logerr=np.nanmean(erev),
                             ebit_err=np.nanmean(eebit)))
    return pd.DataFrame(rows)


def compare_cols(r, col_a, col_b, n_boot=2000, seed=0):
    """Paired comparison of absolute errors of two forecast columns against `actual` (stored in r['_act']): negative
    mean_diff = a better. Per-year t-test and company-cluster bootstrap."""
    from scipy import stats
    d = ((r[col_a] - r["_act"]).abs() - (r[col_b] - r["_act"]).abs()).dropna()
    sub = r.loc[d.index]
    by_year = d.groupby(sub["year"]).mean()
    t, p = (stats.ttest_1samp(by_year, 0.0) if len(by_year) > 1 else (np.nan, np.nan))
    rng = np.random.default_rng(seed)
    cl = d.groupby(sub["cik"]).agg(["sum", "count"]); s, c = cl["sum"].values, cl["count"].values
    boots = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(n_boot))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean_diff=float(d.mean()), year_t=float(t), year_p=float(p), years=int(len(by_year)),
                year_share_better=float((by_year < 0).mean()), ci_lo=float(lo), ci_hi=float(hi), n=int(len(d)))


# ------------------------------------------------------------------------------------------ pre-registered feature-set choice
FEATURE_SETS = {"base": FEATS_BASE, "+roic": FEATS_ROIC, "+quarterly": FEATS_FQ, "+quarterly+roic": FEATS_FQ + ["roic", "reinv"],
                "+quarterly+macro": FEATS_FQ + FEATS_MACRO}      # price-free candidates for the app default (see run_study_ext.py)


def select_feature_set(results, years=None, rows=None):
    """Fixed rule: on the VALIDATION years only (rows: those whose outcome was filed before the first holdout forecast), the feature set with the lowest sum of relative one-year-ahead
    errors (growth MAE / base growth MAE + margin MAE / base margin MAE). Ties keep the smaller set."""
    years = years or VALID_YEARS
    maes = {}
    for name, r in results.items():
        if rows is not None: r = r[r.index.isin(rows)]             # validation rows whose outcome was public in time
        sc = mh_scores(r, hs=(1,), methods=("ml",), years=years).iloc[0]
        maes[name] = (sc.g_MAE, sc.m_MAE)
    gb, mb = maes["base"]
    score = {k: g / gb + m / mb for k, (g, m) in maes.items()}
    assert all(np.isfinite(v) for v in score.values()), f"non-finite validation scores: {score}"
    order = list(results)
    best = min(order, key=lambda k: (round(score[k], 4), order.index(k)))
    return best, score
