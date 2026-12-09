"""Step 1 of the study: builds the panel and runs the ONE-YEAR-AHEAD model comparison (nine models, nested tuning,
pre-registered selection on 2014-2017, holdout 2018-2025, conformal intervals, robustness, survivorship comparison).

    python run_study.py        # about 5-15 minutes on a 2-core machine

Next: build_extras.py, run_study_ext.py, run_study_mh.py, run_valuation_study.py, run_backtest.py.
Outputs: data/panel.csv, data/res_y_*.csv, outputs/study_results.json, outputs/one_year_selection.json, outputs/fig_mae_by_year.png
"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_raw, build_panel, save_panel, save_res
from autodcf import forecast as F

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
LABELS = {"g": "Growth, last year", "g_l1": "Growth, 1 year earlier", "g_l2": "Growth, 2 years earlier",
          "margin": "Margin, last year", "margin_l1": "Margin, 1 year earlier", "margin_l2": "Margin, 2 years earlier",
          "xs_g": "Median growth, all firms", "xs_margin": "Median margin, all firms", "sic_grp": "Industry",
          "turnover": "Asset turnover", "nwc_rev": "Working capital / revenue", "roa": "Return on assets",
          "ln_rev": "Size (log revenue)", "ln_assets": "Size (log assets)", "cfo_rev": "Operating cash flow / revenue",
          "capex_rev": "CapEx / revenue", "da_rev": "D&A / revenue", "debt_assets": "Debt / assets", "cash_assets": "Cash / assets"}
j = lambda x: json.loads(pd.Series(x).to_json()) if isinstance(x, (pd.Series, dict)) else x

# ---------------------------------------------------------------- data
raw = load_raw(sample="random"); panel = build_panel(raw); save_panel(panel)
uni = pd.read_csv("data/universe_2009_2016.csv"); samp = pd.read_csv("data/sample_random.csv")
comp_listed = panel.groupby("cik")["listed_today"].first()
out = {"universe": int(len(uni)), "drawn": int(len(samp)), "n_raw": int(len(raw)), "raw_companies": int(raw.cik.nunique()),
       "n_panel": int(len(panel)), "n_companies": int(panel.cik.nunique()),
       "share_companies_not_listed_today": float(1 - comp_listed.mean()),
       "years": [int(panel.year.min()), int(panel.year.max())],
       "median_revenue_bn": float(panel.revenue.median() / 1e9),
       "median_filing_lag_days": int((panel.filed - panel.end).dt.days.median()),
       "valid_years": F.VALID_YEARS, "holdout_years": F.HOLDOUT_YEARS}
print(json.dumps(out, indent=1))

spec, by_year = {}, {}
for tgt in ("y_g", "y_margin"):
    res, imp, params = F.walk_forward(panel, tgt)
    save_res(res, tgt); imp.to_csv(f"outputs/importance_{tgt}.csv")
    best, val_sc = F.select_model(res)                      # pre-registered choice on validation years only
    spec[tgt] = {"model": best}
    hold = res[res.year.isin(F.HOLDOUT_YEARS)]
    sc = F.scores(hold); sc.to_csv(f"outputs/scores_{tgt}.csv"); val_sc.to_csv(f"outputs/validation_scores_{tgt}.csv")
    print(f"\n== {tgt}: selected on {F.VALID_YEARS[0]}-{F.VALID_YEARS[-1]} -> {best}"); print(val_sc.round(4))
    print("HOLDOUT"); print(sc.round(4))
    comps = {b: F.compare(hold, best, b) for b in ("naive_last", "mean3", "ols_lags", "ridge_all", "xgb_level") if b != best}
    for b, c in comps.items():
        print(f"  {best} vs {b}: {100*c['mean_diff']:+.2f}pp, better in {c['years_better']}/{c['n_years']} yrs, p={c['year_p']:.3f}, "
              f"CI [{100*c['ci_lo']:+.2f},{100*c['ci_hi']:+.2f}]")
    rev = panel.loc[hold.index, "revenue"]; listed = panel.loc[hold.index, "listed_today"]
    sub = lambda m: F.scores(hold[m], ["naive_last", best])["MAE"].to_dict() | {"n": int(m.sum())}
    cov_q = F.coverage(hold)
    spec_cal = F.cqr_adjust(res)                               # calibration for the final app model: all OOS years
    cov_raw = F.coverage(hold, "q20", "q80")
    cov_q_by_size = {name: F.coverage(hold[(rev >= lo) & (rev < hi)]) for name, lo, hi in
                     (("0.1-2bn", 1e8, 2e9), ("2-10bn", 2e9, 1e10), (">10bn", 1e10, 1e14))}
    out[tgt] = {"selected": best, "validation_scores": j(val_sc.to_dict()), "holdout_scores": j(sc.to_dict()),
                "compare": comps, "test_rows": int(len(hold)), "params_by_year": {str(k): v for k, v in params.items()},
                "importance_gain": j(imp.head(8)),
                "ex2020": j(F.scores(hold[hold.year != 2020], ["naive_last", best])["MAE"]),
                "by_size": {name: sub((rev >= lo) & (rev < hi)) for name, lo, hi in
                            (("0.1-2bn", 1e8, 2e9), ("2-10bn", 2e9, 1e10), (">10bn", 1e10, 1e14))},
                "listed_today": sub(listed), "not_listed_today": sub(~listed),
                "coverage_quantile": cov_q, "coverage_quantile_raw": cov_raw, "coverage_quantile_by_size": cov_q_by_size,
                "cqr_adjust": spec_cal}
    spec[tgt]["cqr"] = list(spec_cal)
    by_year[tgt] = pd.DataFrame({m: (hold[m] - hold["y"]).abs().groupby(hold.year).mean() for m in ("naive_last", best)})
    print("  coverage calibrated:", cov_q, "raw:", cov_raw)

json.dump(spec, open("outputs/one_year_selection.json", "w"), indent=1)

# ---------------------------------------------------------------- robustness: no size features (same model family, untuned)
out["nosize"] = {}
feats = [f for f in F.FEATS if f not in ("ln_rev", "ln_assets")]
for tgt in ("y_g", "y_margin"):
    r2, _, _ = F.walk_forward(panel, tgt, years=F.HOLDOUT_YEARS, do_tune=False, feats=feats)
    out["nosize"][tgt] = j(F.scores(r2, ["naive_last", "xgb_level", "xgb_delta"])["MAE"])

# ---------------------------------------------------------------- comparison: the survivor-biased sample of the first draft
p2 = build_panel(load_raw(sample="largest_today"))
out["largest_today"] = {"n_panel": int(len(p2)), "n_companies": int(p2.cik.nunique()),
                        "median_revenue_bn": float(p2.revenue.median() / 1e9)}
for tgt in ("y_g", "y_margin"):
    r2, _, _ = F.walk_forward(p2, tgt, years=F.HOLDOUT_YEARS, do_tune=False)
    out["largest_today"][tgt] = j(F.scores(r2, ["naive_last", "ols_lags", "ridge_all", "xgb_level", "xgb_delta"])["MAE"])
    out["largest_today"][tgt + "_n"] = int(len(r2))
# same untuned models on the random sample, for a like-for-like comparison
def _hold(tgt):
    r = pd.read_csv(f"data/res_{tgt}.csv", index_col=0); return r[r.year.isin(F.HOLDOUT_YEARS)]
out["random_untuned"] = {tgt: j(F.scores(_hold(tgt), ["naive_last", "ols_lags", "ridge_all", "xgb_level", "xgb_delta"])["MAE"])
                         for tgt in ("y_g", "y_margin")}

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
for a, tgt, t in ((ax[0], "y_g", "Next-year revenue growth"), (ax[1], "y_margin", "Next-year EBIT margin")):
    d = by_year[tgt] * 100
    a.plot(d.index, d["naive_last"], marker="o", color=GREY, label="Repeat last year")
    a.plot(d.index, d[spec[tgt]["model"]], marker="o", color=ORANGE, label=f"Selected model ({spec[tgt]['model']})")
    a.set_title(t); a.set_ylabel("MAE (pp)"); a.set_xlabel("Test year (holdout)"); a.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("outputs/fig_mae_by_year.png"); plt.close(fig)

json.dump(out, open("outputs/study_results.json", "w"), indent=1, default=float)
print("\nsaved")
