"""Step 3: which information should the forecasting model see? (pre-registered choice of feature blocks)

A. Price-free candidates (all companies): base (annual 10-K), +ROIC, +latest quarter (10-Q), +latest quarter+ROIC,
   +latest quarter+macro. The app default is the candidate with the lowest relative one-year error on the VALIDATION
   years 2014-2017 (forecast.select_feature_set); the HOLDOUT years 2018-2025 are only reported.
B. Share-price variables (12-month return, volatility, EV/sales, ...): Yahoo has prices only for companies that are still
   listed, so this block is tested on that subsample only (training AND testing), against the chosen set on the same rows.
   Missing prices would otherwise reveal the future (delisting). Off by default in the app: with the price as an input,
   comparing the DCF value with the price becomes partly circular.

    python run_study_ext.py     # needs data/extras.csv (build_extras.py); about 15 minutes
"""
import json, numpy as np, pandas as pd
from autodcf.panel import load_panel_ext
from autodcf import forecast as F

panel = load_panel_ext()
V, H = F.VALID_YEARS, F.HOLDOUT_YEARS
out = {"valid_years": V, "holdout_years": H}

def table(r, years):
    return F.mh_scores(r, methods=("ml",), years=years)

def paired(a, b, years, hs=F.HORIZONS):
    """a, b: walk_forward_mh results on the same rows; tests ML(a) - ML(b) on the given years."""
    t = {}
    for h in hs:
        if f"g_ml{h}" not in a or f"g_ml{h}" not in b: continue
        sub = a[a.year.isin(years) & a[f"yg{h}"].notna() & a[f"g_ml{h}"].notna()].copy()
        sub = sub[sub.index.isin(b.index) & b.reindex(sub.index)[f"g_ml{h}"].notna()]
        x = b.loc[sub.index]
        for tgt, act, pre in (("growth", f"yg{h}", "g"), ("margin", f"ym{h}", "m")):
            d = sub.assign(_act=sub[act], A=sub[f"{pre}_ml{h}"], B=x[f"{pre}_ml{h}"])
            t[f"{tgt}_h{h}"] = F.compare_cols(d, "A", "B")
    return t

# ---------------------------------------------------------------- A. price-free candidates
res = {}
for name, feats in F.FEATURE_SETS.items():
    res[name] = F.mh_paths(F.walk_forward_mh(panel, feats=feats))
    print(name, "done", flush=True)
cut = F.selection_cutoff(panel)                                   # first holdout forecast
vrows = panel.index[panel.year.isin(V) & (pd.to_datetime(panel["yf1"]) < cut)]
best, score = F.select_feature_set(res, rows=vrows)
json.dump({"feature_set": best, "rule": "lowest validation (2014-2017) sum of relative one-year MAE, growth + margin, using only "
           f"validation outcomes filed before the first holdout forecast ({cut.date()}; {len(vrows):,} rows)",
           "validation_score": score, "cutoff": str(cut.date()), "validation_rows": int(len(vrows))}, open("data/model_spec.json", "w"), indent=1)
print("selected on validation years:", best, {k: round(v, 4) for k, v in score.items()})
rows = []
for name, r in res.items():
    for per, yrs in (("validation", V), ("holdout", H)):
        s = table(r, yrs); s.insert(0, "period", per); s.insert(0, "features", name); rows.append(s)
sc = pd.concat(rows); sc.to_csv("outputs/ext_scores.csv", index=False)
print(sc[sc.period == "holdout"].pivot(index="h", columns="features", values="g_MAE").round(4).to_string())
print(sc[sc.period == "holdout"].pivot(index="h", columns="features", values="m_MAE").round(4).to_string())
out["selection"] = {"selected": best, "score": score}
out["scores"] = sc.to_dict("records")
out["tests_selected_vs_base_holdout"] = paired(res[best], res["base"], H) if best != "base" else {}
out["tests_quarterly_vs_base_holdout"] = paired(res["+quarterly"], res["base"], H)
H_ex = [y for y in H if y != H[0]]                               # sensitivity: without the boundary year
out["holdout_excl_first_year"] = {name: {"g_MAE": float(table(r, H_ex).query("h == 1 and method == 'ml'").g_MAE.iloc[0]),
                                          "m_MAE": float(table(r, H_ex).query("h == 1 and method == 'ml'").m_MAE.iloc[0])}
                                   for name, r in res.items()}
res[best].to_csv("data/res_mh_selected.csv")

# ---------------------------------------------------------------- B. share-price variables, companies with prices only
mask = panel["ret12"].notna()
out["market_rows_share"] = float(mask.mean())
feats = F.FEATURE_SETS[best]
r0 = F.mh_paths(F.walk_forward_mh(panel, feats=feats, mask=mask))
r1 = F.mh_paths(F.walk_forward_mh(panel, feats=feats + F.FEATS_MKT, mask=mask))
mk = []
for name, r in (("selected", r0), ("selected+market", r1)):
    for per, yrs in (("validation", V), ("holdout", H)):
        s = table(r, yrs); s.insert(0, "period", per); s.insert(0, "features", name); mk.append(s)
mk = pd.concat(mk); mk.to_csv("outputs/ext_scores_market.csv", index=False)
print("\nshare-price block (listed companies only):")
print(mk[mk.period == "holdout"].pivot(index="h", columns="features", values="g_MAE").round(4).to_string())
out["market_scores"] = mk.to_dict("records")
out["tests_market_holdout"] = paired(r1, r0, H)
for k, v in out["tests_market_holdout"].items():
    print(f"market {k}: {100*v['mean_diff']:+.2f}pp, better in {round(v['year_share_better']*v['years'])}/{v['years']} yrs, p={v['year_p']:.3f}")
json.dump(out, open("outputs/study_ext.json", "w"), indent=1, default=float)
print("saved")
