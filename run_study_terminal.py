"""Step 7: should terminal growth be company-specific? An empirical test of g = reinvestment rate x return on capital.

For every company-year whose next five fiscal years are all reported, compare the realised revenue growth over those years
(compound annual rate, years 1-5 and years 3-5, the latter closer to a steady state) with:
  * fundamental growth: 5-year mean reinvestment rate x return on capital (Damodaran), with and without acquisitions,
    using either the company's own ROIC or the RONIC of the app (WACC 8% + half of the excess return);
  * a constant 2.5% for every company (the app's terminal rate);
  * last year's growth and the 3-year mean growth.
Lower mean absolute error and higher rank correlation are better. Five years is a proxy for "forever": it is the longest
horizon the data allows.

    python run_study_terminal.py
"""
import json, numpy as np, pandas as pd
from scipy import stats
from autodcf.panel import load_panel
from autodcf import pipeline as PL

p = load_panel().sort_values(["cik", "end"])
W = 0.08
nopat = p.ebit * 0.79
dnwc = (p.onwc_rev * p.revenue - p.groupby("cik").onwc_rev.shift(1) * p.groupby("cik").revenue.shift(1)).where(p.consec).fillna(0)   # operating NWC
p["reinv_noacq"] = np.where(nopat > 0, ((p.capex.abs() - p.da.fillna(0)) + dnwc) / nopat, np.nan)
p["reinv_noacq"] = p["reinv_noacq"].clip(-1, 2)
p["reinv5_noacq"] = p.groupby("cik")["reinv_noacq"].transform(lambda s: s.rolling(5, min_periods=3).mean())

ok = np.all([p[f"yg{h}"].notna() for h in range(1, 6)], axis=0) & p.roic5.notna() & p.reinv5.notna()
d = p[ok].copy()
cum = np.prod([1 + d[f"yg{h}"].clip(-0.9, 3) for h in range(1, 6)], axis=0)
d["cagr_1_5"] = cum ** (1 / 5) - 1
d["cagr_3_5"] = np.prod([1 + d[f"yg{h}"].clip(-0.9, 3) for h in range(3, 6)], axis=0) ** (1 / 3) - 1
ronic = (W + 0.5 * (d.roic5.clip(W, 0.40) - W)).clip(W, 0.30)
pred = {
    "fundamental: reinvestment (incl. acquisitions) x ROIC": d.reinv5 * d.roic5,
    "fundamental: reinvestment (incl. acquisitions) x RONIC": d.reinv5 * ronic,
    "fundamental: reinvestment (excl. acquisitions) x ROIC": d.reinv5_noacq * d.roic5,
    "constant 2.5% (app terminal rate)": pd.Series(0.025, index=d.index),
    "last year's growth": d.g,
    "3-year mean growth": d[["g", "g_l1", "g_l2"]].mean(axis=1),
}
rows = []
for name, x in pred.items():
    x = x.clip(-0.3, 0.5)
    for tgt in ("cagr_1_5", "cagr_3_5"):
        m = x.notna() & d[tgt].notna()
        e = (x[m] - d.loc[m, tgt]).abs()
        rho = stats.spearmanr(x[m], d.loc[m, tgt]).correlation if x[m].nunique() > 1 else np.nan
        if x[m].nunique() > 1:
            sl, ic, r, pv, se = stats.linregress(x[m], d.loc[m, tgt])
        else:
            sl = r = np.nan
        rows.append(dict(predictor=name, target=tgt, n=int(m.sum()), MAE=float(e.mean()), MedAE=float(e.median()),
                         spearman=float(rho) if rho == rho else None, slope=float(sl) if sl == sl else None,
                         r2=float(r ** 2) if r == r else None))
T = pd.DataFrame(rows); T.to_csv("outputs/terminal_growth_test.csv", index=False)
print(T.round(4).to_string(index=False))
out = {"n": int(len(d)), "years": [int(d.year.min()), int(d.year.max())], "median_cagr_1_5": float(d.cagr_1_5.median()),
       "median_cagr_3_5": float(d.cagr_3_5.median()), "results": T.to_dict("records")}
json.dump(out, open("outputs/study_terminal.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "results"})
