"""Step 5: do better forecasts give better valuations, and how large is forecast uncertainty compared with the discount rate?

1. Perfect-foresight test (holdout company-years whose five following years are all reported). Every company-year is
   valued with identical assumptions (WACC 8%, company-specific terminal value) four times: with the ACTUAL growth and
   margin of years 1-5, with the out-of-sample ML paths, with the one-year ML forecast fading (fade) and with last year
   fading (nfade, the app's baseline). Valuation error = enterprise value / actual-path enterprise value - 1.
2. What moves a DCF value? On the latest 10-K of each company: the Bear-Bull range from the forecast-error quantiles, one
   standard error of beta, WACC +/-1pp, terminal growth +/-1pp, ML instead of a fade, and 10 instead of 5 explicit years.

    python run_valuation_study.py
"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel_ext, load_res
from autodcf import forecast as F, model as M, dcf as D, pipeline as PL

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#2a9d8f"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
W = 0.08
panel = load_panel_ext(); spec = json.load(open("data/model_spec.json")); feats = F.FEATURE_SETS[spec["feature_set"]]
r = pd.read_csv("data/res_mh.csv", index_col=0)


company, scen = PL.company_from_row, PL.study_scenario


# ---------------------------------------------------------------- 1. perfect foresight
# Error = |ln(EV with forecast / EV with actual outcome)|: symmetric and not dominated by cases where the actual value is near zero.
def boot(d, ciks, n=2000, seed=0):
    cl = d.groupby(ciks).agg(["sum", "count"]); s, c = cl["sum"].values, cl["count"].values
    i = np.random.default_rng(seed).integers(0, len(s), (n, len(s))); b = s[i].sum(1) / c[i].sum(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def summarise(P, methods, ref):
    A = {k: P[f"err_{k}"] for k in methods}
    out = {"n": int(len(P)), "years": sorted(P.year.unique().tolist()),
           **{f"median_abs_logerr_{k}": float(v.median()) for k, v in A.items()},
           **{f"mean_abs_logerr_{k}": float(v.mean()) for k, v in A.items()},
           **{f"share_within_20pct_{k}": float((v < np.log(1.2)).mean()) for k, v in A.items()}}
    for k in methods:
        if k == ref: continue
        d = A[ref] - A[k]
        by_year = d.groupby(P.year).mean()
        out[f"{ref}_vs_{k}"] = {"share_closer": float((A[ref] < A[k]).mean()), "mean_diff": float(d.mean()),
                                "ci": boot(d, P.cik), "years_better": int((by_year < 0).sum()), "n_years": int(len(by_year))}
    return out

# (a) year-1 forecast only: every method fades from its year-1 growth and margin to the same terminal values
hold = r[r.year.isin(F.HOLDOUT_YEARS) & r.yg1.notna() & r.ym1.notna() & r.g_ml1.notna()]
rows = []
for i, x in hold.iterrows():
    p = panel.loc[i]; c = company(p)
    gt, ronic, _ = PL.terminal_inputs(PL.firm_roic(p), W, reinv=PL.firm_reinv(p)); mlr = float(np.clip(x.m_lr, -.2, .5))
    ev = {}
    for k, g1, m1 in (("actual", x.yg1, x.ym1), ("ml", x.g_ml1, x.m_ml1), ("naive", x.g0, x.m0)):
        g, m = PL.build_paths("fade", 5, [g1] * 5, [m1] * 5, g1, m1, gt, mlr)
        ev[k] = D.run(c, scen(g, m, gt, ronic))["ev"]
    if min(ev.values()) <= 0: continue
    rows.append(dict(idx=i, year=int(x.year), cik=int(x.cik), err_ml=abs(np.log(ev["ml"] / ev["actual"])),
                     err_naive=abs(np.log(ev["naive"] / ev["actual"]))))
P1 = pd.DataFrame(rows).set_index("idx"); P1.to_csv("outputs/valuation_perfect_foresight_year1.csv")
pf1 = summarise(P1, ("ml", "naive"), "ml")

# (b) full five-year paths (holdout years whose five following years are reported)
full = r[r.year.isin(F.HOLDOUT_YEARS)]
full = full[np.all([full[f"yg{h}"].notna() & full[f"ym{h}"].notna() & full[f"g_ml{h}"].notna() for h in F.HORIZONS], axis=0)]
rows = []
for i, x in full.iterrows():
    p = panel.loc[i]; c = company(p)
    gt, ronic, _ = PL.terminal_inputs(PL.firm_roic(p), W, reinv=PL.firm_reinv(p)); mlr = float(np.clip(x.m_lr, -.2, .5))
    ev = {"actual": D.run(c, scen([x[f"yg{h}"] for h in F.HORIZONS], [x[f"ym{h}"] for h in F.HORIZONS], gt, ronic))["ev"],
          "ml": D.run(c, scen([x[f"g_ml{h}"] for h in F.HORIZONS], [x[f"m_ml{h}"] for h in F.HORIZONS], gt, ronic))["ev"]}
    for mode, g1, m1 in (("fade", x.g_ml1, x.m_ml1), ("nfade", x.g0, x.m0)):
        g, m = PL.build_paths("fade", 5, [g1] * 5, [m1] * 5, g1, m1, gt, mlr)
        ev[mode] = D.run(c, scen(g, m, gt, ronic))["ev"]
    if min(ev.values()) <= 0: continue
    rows.append(dict(idx=i, year=int(x.year), cik=int(x.cik), **{f"err_{k}": abs(np.log(v / ev["actual"])) for k, v in ev.items() if k != "actual"}))
P = pd.DataFrame(rows).set_index("idx"); P.to_csv("outputs/valuation_perfect_foresight.csv")
pf = summarise(P, ("ml", "fade", "nfade"), "ml")
# (c) value-level coverage of the Bear-Bull range: quantiles from earlier test years only, actual five-year value inside?
cov = []
for Y in sorted(full.year.unique()):
    qcache = {}
    for i, x in full[full.year == Y].iterrows():
        p = panel.loc[i]; c = company(p); gt, ronic, _ = PL.terminal_inputs(PL.firm_roic(p), W, reinv=PL.firm_reinv(p))
        month = pd.Timestamp(p.filed).to_period("M").to_timestamp()        # point in time: errors whose outcome was filed earlier
        if month not in qcache: qcache[month] = M.error_quantiles(r[r.year < Y], panel, min_rev=1e8, cutoff=month)
        qY = qcache[month]
        b0 = scen([x[f"g_ml{h}"] for h in F.HORIZONS], [x[f"m_ml{h}"] for h in F.HORIZONS], gt, ronic)
        act = D.run(c, scen([x[f"yg{h}"] for h in F.HORIZONS], [x[f"ym{h}"] for h in F.HORIZONS], gt, ronic))["ev"]
        qg = PL.cum_to_growth_shifts(M.pick_quantiles(qY, "growth", p), b0.g)
        ms = max(abs(float(p.margin)), .03); qm = [(a * ms, b * ms) for a, b in M.pick_quantiles(qY, "margin", p)]
        if not np.isfinite(np.r_[np.ravel(qg), np.ravel(qm)]).all(): continue      # no five-year errors yet in earlier years
        sc3 = D.make_scenarios(b0, qg, qm, dwacc=0, dgt=0)
        lo, base, hi = (D.run(c, sc3[k])["ev"] for k in ("Bear", "Base", "Bull"))
        cov.append(dict(year=Y, inside=lo <= act <= hi, below=act < lo, above=act > hi, bear_to_base=lo / base, bull_to_base=hi / base))
cov = pd.DataFrame(cov)
if len(cov):
    pf["bear_bull_value_coverage"] = {"n": int(len(cov)), "years": sorted(cov.year.unique().tolist()),
                                      **{k: float(cov[k].mean()) for k in ("inside", "below", "above")},
                                      "median_bear_to_base": float(cov.bear_to_base.median()), "median_bull_to_base": float(cov.bull_to_base.median())}
else:   # five-year ML forecasts start with origin 2018, so no five-year error was public before any testable five-year outcome
    pf["bear_bull_value_coverage"] = {"n": 0, "inside": float("nan"),
                                      "note": "not testable point in time within the sample: no five-year forecast error was public when these forecasts were made"}
print("YEAR-1 TEST", json.dumps(pf1, indent=1)); print("FIVE-YEAR TEST", json.dumps(pf, indent=1))

# ---------------------------------------------------------------- beta standard errors (monthly, 5 years, surviving companies)
px = pd.read_csv("data/prices.csv.gz", parse_dates=["date"])
mon = px.pivot_table(index="date", columns="ticker", values="close").resample("ME").last()
spx = pd.read_csv("data/macro.csv", index_col=0, parse_dates=True)["spx"].resample("ME").last()
lr = np.log(mon).diff().iloc[-61:-1]; xm = np.log(spx).diff().reindex(lr.index)
bse = []
for t in lr.columns:
    ok = lr[t].notna() & xm.notna()
    if ok.sum() < 36: continue
    x, y = xm[ok].values, lr[t][ok].values
    b = np.cov(y, x)[0, 1] / x.var(ddof=1); e = y - y.mean() - b * (x - x.mean())
    bse.append((t, b, np.sqrt(e.var(ddof=2) / ((len(x) - 1) * x.var(ddof=1)))))
bse = pd.DataFrame(bse, columns=["ticker", "beta", "beta_se"]); bse.to_csv("outputs/beta_se.csv", index=False)
med_se = float(bse.beta_se.median()); dw_beta = PL.ERP * med_se * 0.8       # ERP x SE(beta) x typical equity weight

# ---------------------------------------------------------------- 2. what moves a DCF value (latest 10-K)
models = M.train_models(panel, feats); q = json.load(open("data/error_quantiles.json"))
last = panel.sort_values("end").groupby("cik").tail(1)
last = last[(last.year >= 2024) & last.margin.notna() & last.g_l1.notna() & last.xs_g.notna() & (last.shares > 0)]
U = []
for i, p in last.iterrows():
    row = p.to_frame().T.infer_objects()
    try:
        g_ml, m_ml = M.predict(models, row)
    except Exception:
        continue
    g_ml = [float(np.clip(v, -.3, .6)) for v in g_ml]; m_ml = [float(np.clip(v, -.5, .5)) for v in m_ml]
    c = company(p); gt, ronic, _ = PL.terminal_inputs(PL.firm_roic(p), W, reinv=PL.firm_reinv(p))
    mlr = float(np.clip(np.nanmean([p.margin, p.margin_l1, p.margin_l2]), -.2, .5))
    g0, m0 = float(np.clip(p.g, -.3, .6)), float(np.clip(p.margin, -.5, .5))
    def ev_mode(mode, w=W, g_t=None, n=5):
        g, m = PL.build_paths(mode, n, g_ml, m_ml, g0, m0, gt if g_t is None else g_t, mlr)
        return D.run(c, scen(g, m, gt if g_t is None else g_t, ronic, w))["ev"]
    base = ev_mode("ml")
    if not base > 0: continue
    b0 = scen(*PL.build_paths("ml", 5, g_ml, m_ml, g0, m0, gt, mlr), gt, ronic)
    qg = PL.cum_to_growth_shifts(M.pick_quantiles(q, "growth", p), b0.g)
    ms = max(abs(float(p.margin)), 0.03); qm = [(a * ms, b * ms) for a, b in M.pick_quantiles(q, "margin", p)]
    sc3 = D.make_scenarios(b0, qg, qm, dwacc=0, dgt=0)                       # forecast uncertainty only
    bear, bull = D.run(c, sc3["Bear"])["ev"], D.run(c, sc3["Bull"])["ev"]
    U.append(dict(forecast_range=(bull - bear) / 2 / base,
                  beta_1se=(ev_mode("ml", W - dw_beta) - ev_mode("ml", W + dw_beta)) / 2 / base,
                  wacc_1pp=(ev_mode("ml", W - .01) - ev_mode("ml", W + .01)) / 2 / base,
                  gterm_1pp=(ev_mode("ml", g_t=gt + .01) - ev_mode("ml", g_t=gt - .01)) / 2 / base,
                  ml_vs_nfade=abs(base / ev_mode("naive") - 1), ml_vs_fade=abs(base / ev_mode("fade") - 1),
                  h10_vs_h5=abs(ev_mode("ml", n=10) / base - 1)))
U = pd.DataFrame(U); U.to_csv("outputs/valuation_sensitivity.csv", index=False)
un = {"n": int(len(U)), "median_beta_se": med_se, "wacc_shift_1se": dw_beta, **{f"median_{k}": float(U[k].median()) for k in U}}
print("UNCERTAINTY", json.dumps(un, indent=1))
json.dump({"perfect_foresight_year1": pf1, "perfect_foresight": pf, "uncertainty": un}, open("outputs/valuation_study.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
bins = np.linspace(0, 1.2, 49)
for k, c, lab in (("nfade", GREY, "Last year, fading"), ("ml", ORANGE, "ML, each year")):
    ax[0].hist(P[f"err_{k}"].clip(0, 1.2), bins, color=c, alpha=0.6, label=f"{lab} (median {P[f'err_{k}'].median():.2f})")
ax[0].set_xlabel("|ln(EV / EV with the actual 5-year path)|, clipped at 1.2"); ax[0].set_title("Valuation error from the five-year forecast")
ax[0].legend(fontsize=7, frameon=False)
s = pd.Series({"ML vs last year fading": un["median_ml_vs_nfade"], "Forecast range (Bear-Bull)": un["median_forecast_range"],
               "Beta, 1 standard error": un["median_beta_1se"], "WACC ±1pp": un["median_wacc_1pp"],
               "Terminal growth ±1pp": un["median_gterm_1pp"], "10 instead of 5 years": un["median_h10_vs_h5"]}) * 100
ax[1].barh(s.index[::-1], s.values[::-1], color=[ORANGE, ORANGE, GREY, GREY, GREY, GREY][::-1])
for y, v in enumerate(s.values[::-1]): ax[1].text(v + 0.3, y, f"{v:.0f}%", va="center", fontsize=8)
ax[1].set_xlabel("Median change in enterprise value (%)"); ax[1].set_title("What moves a DCF value?")
fig.tight_layout(); fig.savefig("outputs/fig_valuation.png"); plt.close(fig)
