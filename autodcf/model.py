"""Final multi-horizon forecasting models (trained on every labelled company-year) and empirical forecast-error quantiles."""
import numpy as np, pandas as pd
from xgboost import XGBRegressor
from . import forecast as F
from .panel import load_panel

HS = F.HORIZONS

def labelled(panel):
    d = F.prep(panel)
    return d[d["g"].notna() & d["margin"].notna() & d["g_l1"].notna() & d["xs_g"].notna()]

def train_models(panel, feats=None, as_of=None, hs=HS):
    """For every horizon h = 1..5: growth (XGBoost on the level of growth in year t+h) and margin (XGBoost on the change
    from the current margin to the margin in year t+h). Only rows whose outcome was public on `as_of` are used."""
    feats = list(feats or default_feats())
    d = labelled(panel)
    if any(f in feats for f in F.FEATS_MKT):
        # price variables exist only for companies with a price history (survivors on Yahoo). Training on the others would
        # teach the model that "no price data" means "later delisted", which is information from the future.
        d = d[d["ret12"].notna()]
    out = {"feats": feats, "g": {}, "m": {}}
    for h in hs:
        t = d[d[f"yg{h}"].notna() & d[f"ym{h}"].notna()]
        if as_of is not None:
            t = t[t[f"yf{h}"] <= pd.Timestamp(as_of)]
        out["g"][h] = XGBRegressor(**F.XGB_PARAMS).fit(t[feats], t[f"yg{h}"].clip(*F.YCLIP["y_g"]))
        out["m"][h] = XGBRegressor(**F.XGB_PARAMS).fit(t[feats], t[f"ym{h}"].clip(*F.YCLIP["y_margin"]) - t["margin"])
    return out

def default_feats(path="data/model_spec.json"):
    """Price-free feature set chosen by the pre-registered rule in run_study_ext.py (falls back to annual + latest quarter)."""
    import json
    try:
        return F.FEATURE_SETS[json.load(open(path))["feature_set"]]
    except (FileNotFoundError, KeyError):
        return F.FEATS_FQ


def predict(models, row, hs=HS):
    """row: one-row DataFrame with the panel's feature columns. Returns lists of growth and margin forecasts, h = 1..5."""
    r = F.prep(row); X = r[models["feats"]]
    g = [float(models["g"][h].predict(X)[0]) for h in hs]
    m = [float(models["m"][h].predict(X)[0] + r["margin"].iloc[0]) for h in hs]
    return g, m

def MARGIN_FLOOR_SCALE(d):
    """Scale of margin uncertainty: the company's own margin level, but at least 3 percentage points."""
    return d["margin"].abs().clip(lower=0.03)

SCALE_VAR = {"growth": ("g", "g_l1"), "margin": ("margin", "margin_l1")}

def _scale(df, key):
    a, b = SCALE_VAR[key]
    return (df[a] - df[b]).abs()

MIN_BUCKET = 30                                                    # minimum errors behind a 20th/80th percentile


def error_quantiles(res, panel, min_rev=2e9, qs=(0.2, 0.8), hs=HS, cutoff=None):
    """Empirical 20th/80th percentiles of walk-forward forecast errors at each horizon, companies with revenue above
    `min_rev`, in three buckets by how much the company's growth (or margin) changed in its last year.
    growth: error in CUMULATIVE log revenue, ln(actual revenue_h / forecast revenue_h) (so that a Bear/Bull path does not
            assume the worst error in every single year at once);
    margin: error in the margin level, relative to the company's margin (at least 3 pp).
    cutoff: if given, an error at horizon h is used only if that outcome's 10-K was filed before `cutoff` (point in time)."""
    out = {}
    d = panel.loc[res.index]
    cum_act = np.zeros(len(res)); cum_fc = np.zeros(len(res)); err = {"growth": {}, "margin": {}}
    for h in hs:
        cum_act = cum_act + np.log1p(res[f"yg{h}"].clip(-0.9, 3).values)
        cum_fc = cum_fc + np.log1p(res[f"g_ml{h}"].clip(-0.9, 3).values)
        err["growth"][h] = pd.Series(cum_act - cum_fc, index=res.index)
        err["margin"][h] = (res[f"ym{h}"] - res[f"m_ml{h}"]) / MARGIN_FLOOR_SCALE(d)
    for key in ("growth", "margin"):
        v = _scale(d, key)
        base = (d["revenue"] >= min_rev) & v.notna()
        cuts = [float(v[base].quantile(1 / 3)), float(v[base].quantile(2 / 3))]
        bucket = np.digitize(v, cuts)
        buckets = []
        for b in range(3):
            per_h = []
            for h in hs:
                e = err[key][h]
                ok = base & (bucket == b) & e.notna()
                if cutoff is not None:
                    ok = ok & (pd.to_datetime(d[f"yf{h}"]) < pd.Timestamp(cutoff)).values
                if int(ok.sum()) < MIN_BUCKET:                            # too few errors in this group: pooled over all groups
                    okp = base & e.notna()
                    if cutoff is not None:
                        okp = okp & (pd.to_datetime(d[f"yf{h}"]) < pd.Timestamp(cutoff)).values
                    src, pooled = e[okp], True
                else:
                    src, pooled = e[ok], False
                per_h.append({**{f"q{int(q*100)}": float(src.quantile(q)) if len(src) >= MIN_BUCKET else float("nan") for q in qs},
                              "n": int(ok.sum()), "pooled": pooled})
            buckets.append(per_h)
        out[key] = {"cuts": cuts, "buckets": buckets}
    return out

def pick_quantiles(quant, key, last_row):
    """List of (q20, q80) for horizons 1..5 in the bucket of the company's own last-year change."""
    a, b = SCALE_VAR[key]
    v = abs(float(last_row[a]) - float(last_row[b])) if pd.notna(last_row[b]) else quant[key]["cuts"][1]
    bk = quant[key]["buckets"][int(np.digitize(v, quant[key]["cuts"]))]
    return [(x["q20"], x["q80"]) for x in bk]


def interval_coverage(res, panel, years, min_rev=2e9, hs=HS, eval_mask=None):
    """Out-of-sample check of the Bear/Bull ranges: for each test year Y the quantiles are estimated ONLY from walk-forward
    errors of earlier test years, then applied to year Y. Returns the share of outcomes inside the 20-80 range by horizon
    (target 60%) for cumulative revenue and for the margin."""
    d_all = panel.loc[res.index]
    rows = []
    for Y in years:
        past, cur = res[res.year < Y], res[res.year == Y]
        if eval_mask is not None: cur = cur[eval_mask.reindex(cur.index).fillna(False).astype(bool)]
        if len(past) < 300 or cur.empty: continue
        # point in time: forecasts filed in month M are judged with quantiles from errors whose outcome was filed before M
        lo_all, hi_all = {}, {}
        for month, grp in cur.groupby(pd.to_datetime(panel.loc[cur.index, "filed"]).dt.to_period("M")):
            qm_ = error_quantiles(past, panel, min_rev=min_rev, hs=hs, cutoff=month.to_timestamp())
            for key in ("growth", "margin"):
                v = _scale(d_all.loc[grp.index], key); b_ = np.digitize(v.fillna(qm_[key]["cuts"][1]), qm_[key]["cuts"])
                for h in hs:
                    lo_all.setdefault((key, h), []).append(pd.Series([qm_[key]["buckets"][k][h - 1]["q20"] for k in b_], index=grp.index))
                    hi_all.setdefault((key, h), []).append(pd.Series([qm_[key]["buckets"][k][h - 1]["q80"] for k in b_], index=grp.index))
        d = d_all.loc[cur.index]
        cum_act = np.zeros(len(cur)); cum_fc = np.zeros(len(cur))
        for h in hs:
            if f"g_ml{h}" not in cur: continue
            cum_act = cum_act + np.log1p(cur[f"yg{h}"].clip(-0.9, 3).values)
            cum_fc = cum_fc + np.log1p(cur[f"g_ml{h}"].clip(-0.9, 3).values)
            eg = pd.Series(cum_act - cum_fc, index=cur.index)
            em = (cur[f"ym{h}"] - cur[f"m_ml{h}"]) / MARGIN_FLOOR_SCALE(d)
            for key, e in (("growth", eg), ("margin", em)):
                lo = pd.concat(lo_all[(key, h)]).reindex(cur.index).values; hi = pd.concat(hi_all[(key, h)]).reindex(cur.index).values
                ok = e.notna().values & np.isfinite(lo) & np.isfinite(hi)
                rows.append(dict(year=Y, h=h, key=key, n=int(ok.sum()),
                                 inside=float(((e.values >= lo) & (e.values <= hi))[ok].sum()),
                                 below=float((e.values < lo)[ok].sum()), above=float((e.values > hi)[ok].sum())))
    t = pd.DataFrame(rows)
    if t.empty: return t
    g = t.groupby(["key", "h"])[["n", "inside", "below", "above"]].sum()
    for c in ("inside", "below", "above"): g[c] = g[c] / g["n"]
    return g.reset_index()


def shap_values(models, panel, h=1, key="g"):
    """Exact TreeSHAP contributions of the horizon-h model (pred_contribs). Returns (DataFrame rows x features, data)."""
    import xgboost as xgb
    d = labelled(panel); feats = models["feats"]
    if any(f in feats for f in F.FEATS_MKT): d = d[d["ret12"].notna()]
    contrib = models[key][h].get_booster().predict(xgb.DMatrix(d[feats], enable_categorical=True), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=feats, index=d.index), d
