"""Step 4: the forecasts used by the app, one to five years ahead.

Direct multi-horizon XGBoost (feature set chosen in run_study_ext.py) against: last year repeated (naive), last year fading
in a straight line to the terminal values (nfade, the app's baseline) and the one-year ML forecast fading in a straight line
(fade). Validation 2014-2017, holdout 2018-2025. Also: Bear/Bull error quantiles and their out-of-sample coverage, SHAP.

    python run_study_mh.py      # about 5 minutes
"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel_ext
from autodcf import forecast as F, model as M

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#2a9d8f"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
LABELS = {"g": "Growth, last year", "g_l1": "Growth, 1 year earlier", "g_l2": "Growth, 2 years earlier",
          "margin": "Margin, last year", "margin_l1": "Margin, 1 year earlier", "margin_l2": "Margin, 2 years earlier",
          "xs_g": "Median growth, all firms", "xs_margin": "Median margin, all firms", "sic_grp": "Industry",
          "turnover": "Asset turnover", "nwc_rev": "Working capital / revenue", "roa": "Return on assets",
          "ln_rev": "Size (log revenue)", "ln_assets": "Size (log assets)", "cfo_rev": "Operating cash flow / revenue",
          "capex_rev": "CapEx / revenue", "da_rev": "D&A / revenue", "debt_assets": "Debt / assets", "cash_assets": "Cash / assets",
          "q4_g": "Q4 growth (latest quarter)", "ytd_g": "9-month growth", "q4_margin": "Q4 margin", "q4_dm": "Q4 margin change",
          "ytd_dm": "9-month margin change", "roic": "ROIC", "reinv": "Reinvestment rate", "roic3": "ROIC, 3-year mean",
          "reinv3": "Reinvestment, 3-year mean", "y10": "10-year yield", "slope": "Yield-curve slope", "vix": "VIX",
          "spx_ret12": "S&P 500, 12-month return"}

panel = load_panel_ext()
spec = json.load(open("data/model_spec.json")); feats = F.FEATURE_SETS[spec["feature_set"]]
V, H = F.VALID_YEARS, F.HOLDOUT_YEARS
r = F.mh_paths(F.walk_forward_mh(panel, feats=feats)); r.to_csv("data/res_mh.csv")
out = {"feature_set": spec["feature_set"], "n_rows": int(len(r))}
hold = r[r.year.isin(H)]
sc = F.mh_scores(r, years=H); sc.to_csv("outputs/mh_scores.csv", index=False)
F.mh_scores(r, years=V).to_csv("outputs/mh_scores_validation.csv", index=False)
out["holdout"] = sc.to_dict("records")
print(sc.round(4).to_string(index=False))
out["ex2020"] = F.mh_scores(r, years=[y for y in H if y != 2020]).to_dict("records")

# paired tests on the holdout years
tests = {}
for h in F.HORIZONS:
    if f"g_ml{h}" not in r: continue
    sub = hold[hold[f"yg{h}"].notna() & hold[f"g_ml{h}"].notna()].copy()
    for tgt, act, pre in (("growth", f"yg{h}", "g"), ("margin", f"ym{h}", "m")):
        sub["_act"] = sub[act]
        for other in ("naive", "nfade", "fade"):
            if h == 1 and other == "fade": continue                  # identical at horizon 1 by construction
            tests[f"{tgt}_h{h}_ml_vs_{other}"] = F.compare_cols(sub, f"{pre}_ml{h}", f"{pre}_{other}{h}")
for k, v in tests.items():
    print(f"{k}: {100*v['mean_diff']:+.2f}pp CI [{100*v['ci_lo']:+.2f},{100*v['ci_hi']:+.2f}] p {v['year_p']:.3f} "
          f"better {round(v['year_share_better']*v['years'])}/{v['years']} yrs (n={v['n']})")
out["tests"] = tests

# subgroups (holdout)
rev = panel.loc[hold.index, "revenue"]; listed = panel.loc[hold.index, "listed_today"].astype(bool)
out["by_size"] = {name: F.mh_scores(hold[(rev >= lo) & (rev < hi)]).to_dict("records")
                  for name, lo, hi in (("0.1-2bn", 1e8, 2e9), ("2-10bn", 2e9, 1e10), (">10bn", 1e10, 1e14))}
out["listed_today"] = F.mh_scores(hold[listed]).to_dict("records")
out["not_listed_today"] = F.mh_scores(hold[~listed]).to_dict("records")

# Bear/Bull: error quantiles for the app (all out-of-sample years) and their out-of-sample coverage (earlier years only)
q = M.error_quantiles(r, panel, min_rev=1e8)
json.dump(q, open("data/error_quantiles.json", "w"), indent=1); out["quantiles"] = q
cov = M.interval_coverage(r, panel, H, min_rev=1e8); cov.to_csv("outputs/mh_interval_coverage.csv", index=False)
out["coverage"] = cov.to_dict("records"); print("\ncoverage of the 20-80 range (target 60%):"); print(cov.round(3).to_string(index=False))
cov_size = {}
for name, lo, hi in (("0.1-2bn", 1e8, 2e9), (">2bn", 2e9, 1e14)):
    m = (panel.loc[r.index, "revenue"] >= lo) & (panel.loc[r.index, "revenue"] < hi)
    c = M.interval_coverage(r, panel, H, min_rev=1e8, eval_mask=m)          # quantiles from all earlier rows, scored on one size group
    cov_size[name] = c.to_dict("records")
out["coverage_by_size"] = cov_size

# final models: SHAP for growth h=1 and h=5, margin h=1
mods = M.train_models(panel, feats)
shap = {}
for key, h in (("g", 1), ("g", 5), ("m", 1)):
    sv, d = M.shap_values(mods, panel, h=h, key=key)
    shap[f"{key}{h}"] = sv.abs().mean().sort_values(ascending=False)
    if (key, h) == ("g", 1):
        pd.DataFrame({"g": d["g"], "shap_g": sv["g"]}).to_csv("outputs/shap_dependence_growth.csv")
out["shap_mean_abs"] = {k: json.loads(v.head(10).to_json()) for k, v in shap.items()}
json.dump(out, open("outputs/study_mh.json", "w"), indent=1, default=float)

# figures
hs = sorted(sc.h.unique())
fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
for a, col, t in ((ax[0], "g_MAE", "Revenue growth in year h"), (ax[1], "m_MAE", "EBIT margin in year h"),
                  (ax[2], "rev_logerr", "Cumulative revenue to year h")):
    for mth, c, lab in (("naive", GREY, "Repeat last year"), ("nfade", GREEN, "Last year, fading"),
                        ("fade", BLUE, "ML year 1, fading"), ("ml", ORANGE, "ML, each year")):
        s = sc[sc.method == mth].set_index("h")[col]
        a.plot(s.index, s.values * (100 if col != "rev_logerr" else 1), marker="o", color=c, label=lab, lw=1.6 if mth == "ml" else 1)
    a.set_title(t); a.set_xlabel("Horizon h (years)"); a.set_xticks(hs)
    a.set_ylabel("MAE (pp)" if col != "rev_logerr" else "mean |log error|")
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("outputs/fig_mh_errors.png"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
for a, k, t in ((ax[0], "g1", "Growth, year 1"), (ax[1], "g5", "Growth, year 5")):
    s = shap[k].head(8)[::-1] * 100
    a.barh([LABELS.get(i, i) for i in s.index], s.values, color=ORANGE); a.set_xlabel("Mean |SHAP| (pp)"); a.set_title(t)
fig.tight_layout(); fig.savefig("outputs/fig_shap.png"); plt.close(fig)
print("saved")
