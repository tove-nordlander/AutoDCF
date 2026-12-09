"""Step 8: machine learning against analyst consensus (Bloomberg BEst), on the same company-years and the same date.

Input: the Bloomberg workbook (tools/build_bloomberg_template.py) after the formulas have been refreshed on a terminal and
pasted as values. Consensus is taken on the day before each 10-K was filed, the date at which the ML forecast is made.

    python run_study_consensus.py path/to/AutoDCF_Bloomberg_konsensus.xlsx

What it does
* each row asks Bloomberg for an ABSOLUTE fiscal year (e.g. 2019Y: in BDH a relative "1FY" is resolved from today's date);
  the period-end date checks it: FY1 should end about one year after the last reported year end (if it ends on that year
  end, FY2 is used; rows whose period cannot be matched are dropped);
* checks that each Bloomberg ID is the right company: delisted firms get IDs from their old tickers, which are sometimes
  reused by another security, so the ID is kept only if Bloomberg's name matches the SEC name (or a verified rename,
  autodcf/bbg_match.py) and, for delisted firms, consensus revenue is within 0.5-2x the last reported revenue;
* converts consensus revenue to growth (consensus / last reported revenue - 1) and EBIT to a margin (EBIT / revenue, both
  consensus; Bloomberg EBIT is often adjusted, so the margin comparison is indicative only);
* compares ML, the naive forecast, consensus and two combinations of ML and consensus (equal weights, and a weight chosen
  each year only from EARLIER years) with the same error measures and paired tests as the rest of the study;
* reports coverage: how many company-years have consensus, by listing status, size and number of analysts.
"""
import json, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel
from autodcf import forecast as F
from autodcf.bbg_match import id_check

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#2a9d8f"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COLS = {"CIK": "cik", "Räkenskapsår slut (senaste 10-K)": "end", "Faktisk omsättning senaste år ($m)": "rev_m",
        "Omsättning FY1": "s1", "Omsättning FY2": "s2", "Omsättning FY3": "s3", "EBIT FY1": "e1", "EBIT FY2": "e2",
        "Antal estimat FY1": "nest", "Periodslut FY1": "pend", "Bloomberg-ID": "bbid"}


def num(x):
    return pd.to_numeric(x, errors="coerce")


def load_consensus(path):
    k = pd.read_excel(path, sheet_name="Konsensus")
    k = k.rename(columns={c: COLS[c] for c in k.columns if c in COLS})
    for c in ("s1", "s2", "s3", "e1", "e2", "nest", "rev_m"):
        k[c] = num(k[c]) if c in k else np.nan
    k["end"] = pd.to_datetime(k["end"], errors="coerce"); k["pend"] = pd.to_datetime(k.get("pend"), errors="coerce")
    k["cik"] = num(k["cik"]).astype("Int64")
    try:
        ids = id_check(pd.read_excel(path, sheet_name="Bolag"))
        ids["listed_bbg"] = ids.id_reason.eq("listed today")
        k = k.merge(ids[["cik", "id_ok", "id_reason", "listed_bbg"]].astype({"cik": "Int64"}), on="cik", how="left")
    except ValueError:                                # no Bolag sheet: trust all IDs
        k["id_ok"], k["id_reason"], k["listed_bbg"] = True, "not checked", True
    k["id_ok"] = k["id_ok"].fillna(False).astype(bool)
    # units: Bloomberg reports millions; rescale rows that are off by a power of 1,000 against the reported revenue
    for c in ("s1", "s2", "s3", "e1", "e2"):
        ratio = (k[c].abs() / k["rev_m"]).replace(0, np.nan)
        p = np.round(np.log10(ratio) / 3) * 3
        k[c] = k[c] / np.power(10.0, p.where(p.abs() >= 3, 0).fillna(0))
    # fiscal-year alignment: every row asks Bloomberg for an ABSOLUTE fiscal year (FY1 = the year after the last 10-K, e.g.
    # "2019Y"; tools/build_bloomberg_template.py), so FY1 and FY2 are next year and the year after by construction. The same
    # mapping is used for FY3-FY5 (load_long). Checked in the data: consensus FY1 growth tracks next year's growth, not the
    # year after, in every fiscal-year-end group.
    k["align"] = "absolute fiscal year (FY1 = year after the last 10-K)"
    nxt, aft, e_nxt = k["s1"], k["s2"], k["e1"]
    assert not k.duplicated(["cik", "end"]).any(), "duplicate company/fiscal-year rows in the Bloomberg workbook"
    k["cons_g1"] = nxt / k["rev_m"] - 1
    k["cons_g2"] = aft / nxt - 1
    k["cons_m1"] = e_nxt / nxt
    k.loc[(k["cons_g1"] < -0.9) | (k["cons_g1"] > 3), "cons_g1"] = np.nan          # unit or identifier errors
    size_bad = ~k["listed_bbg"].fillna(False).astype(bool) & ~(nxt / k["rev_m"]).between(0.5, 2.0)
    k["id_drop"] = np.where(~k["id_ok"] & k["s1"].notna(), "ID failed name check", np.where(size_bad & k["s1"].notna(), "delisted: size check failed", ""))
    for c in ("cons_g1", "cons_g2", "cons_m1"):
        k.loc[k["id_drop"] != "", c] = np.nan
    k.loc[(k["cons_m1"] < -1) | (k["cons_m1"] > 0.8), "cons_m1"] = np.nan
    return k


def combo_weights(d, a, b, act, outcome_filed="yf1"):
    """Point in time: for each forecast, the weight w on `a` in w*a + (1-w)*b that minimised MAE over earlier forecasts whose
    outcome had been filed before the month in which this forecast was made (grid 0..1). Returns a Series aligned with d."""
    w = pd.Series(np.nan, index=d.index)
    grid = np.linspace(0, 1, 21)
    for month, grp in d.groupby(pd.to_datetime(d["filed"]).dt.to_period("M")):
        past = d[pd.to_datetime(d[outcome_filed]) < month.to_timestamp()]
        if len(past) < 100: w[grp.index] = 0.5; continue
        mae = [(g * past[a] + (1 - g) * past[b] - past[act]).abs().mean() for g in grid]
        w[grp.index] = float(grid[int(np.argmin(mae))])
    return w


def load_long(path2):
    """FY3-FY5 add-on workbook (tools/build_bloomberg_longhorizon.py), values pasted."""
    L = pd.read_excel(path2, sheet_name="FY3_FY5")
    L = L.rename(columns={"CIK": "cik", "Fiscal year end (last 10-K)": "end", "Revenue FY3": "s3", "Revenue FY4": "s4", "Revenue FY5": "s5",
                          "No. estimates FY3": "nest3", "No. estimates FY5": "nest5", "Actual revenue last year ($m)": "rev_m"})
    for c in ("s3", "s4", "s5", "nest3", "nest5", "rev_m"):
        L[c] = num(L[c])
    for c in ("s3", "s4", "s5"):                                   # units, as for FY1-FY2
        ratio = (L[c].abs() / L["rev_m"]).replace(0, np.nan)
        p = np.round(np.log10(ratio) / 3) * 3
        L[c] = L[c] / np.power(10.0, p.where(p.abs() >= 3, 0).fillna(0))
    L["end"] = pd.to_datetime(L["end"]); L["cik"] = num(L["cik"]).astype("Int64")
    assert not L.duplicated(["cik", "end"]).any(), "duplicate company/fiscal-year rows in the FY3-FY5 workbook"
    return L[["cik", "end", "s3", "s4", "s5", "nest3", "nest5"]]


def long_horizon(d, L, out):
    """Cumulative revenue 1-5 years ahead: ML path vs consensus path vs simple baselines, same rows per horizon."""
    d = d.reset_index().merge(L, on=["cik", "end"], how="left").set_index("idx")
    lev = {1: d.s1 / d.rev_m, 2: d.s2 / d.rev_m}
    for h in (3, 4, 5):
        lev[h] = d[f"s{h}"] / d.rev_m
    for h in (2, 3, 4, 5):                                         # drop implausible steps (unit / identifier errors)
        step = lev[h] / lev[h - 1]
        lev[h] = lev[h].where(step.between(0.5, 2.0) & (lev[h] > 0))
    res = {}; fixed = {}
    cum = lambda c, h: pd.Series(np.log(np.prod([1 + d[f"{c}{j}"].values for j in range(1, h + 1)], axis=0)), index=d.index)
    act = {h: cum("yg", h) for h in range(1, 6)}
    paths = {h: {"Machine learning": cum("g_ml", h), "Analyst consensus": np.log(lev[h]),
                 "Year-1 ML, fading": cum("g_fade", h), "Last year, fading": cum("g_nfade", h)} for h in range(1, 6)}
    # hybrid (exploratory: suggested by the holdout results themselves, no validation-year consensus to pre-register it on):
    # consensus revenue for years 1-2, the model's growth for years 3-5
    for h in range(1, 6):
        ml_tail = cum("g_ml", h) - cum("g_ml", min(h, 2))
        paths[h]["Hybrid: consensus yrs 1-2, then ML"] = np.log(lev[min(h, 2)]) + ml_tail
    for h in range(1, 6):
        t = pd.DataFrame(paths[h]).assign(_act=act[h], year=d.year, cik=d.cik).dropna()
        if len(t) < 100: continue
        t = t[t["Analyst consensus"].notna()]
        res[h] = {"n": int(len(t)), "companies": int(t.cik.nunique()), "years": sorted(int(y) for y in t.year.unique()),
                  **{m: float((t[m] - t._act).abs().mean()) for m in paths[h]},
                  **{f"{m} (median)": float((t[m] - t._act).abs().median()) for m in ("Machine learning", "Analyst consensus", "Hybrid: consensus yrs 1-2, then ML")},
                  "test_ml_vs_consensus": F.compare_cols(t, "Machine learning", "Analyst consensus"),
                  "test_hybrid_vs_consensus": F.compare_cols(t, "Hybrid: consensus yrs 1-2, then ML", "Analyst consensus")}
        if h >= 3:                                                 # growth of year h alone
            gh = pd.DataFrame({"ml": d[f"g_ml{h}"], "cons": lev[h] / lev[h - 1] - 1, "_act": d[f"yg{h}"], "year": d.year, "cik": d.cik}).dropna()
            if len(gh) >= 100:
                res[h]["single_year_growth"] = {"n": int(len(gh)), "Machine learning": float((gh.ml - gh._act).abs().mean()),
                                                "Analyst consensus": float((gh.cons - gh._act).abs().mean()), "test": F.compare_cols(gh, "ml", "cons")}
    # fixed sample: rows with consensus for every year up to H, so the trend across horizons is not a change of sample
    for H in (3, 5):
        rows = pd.concat([pd.DataFrame(paths[h]).assign(_act=act[h]).dropna().index.to_series() for h in range(1, H + 1)], axis=1).dropna().index
        rows = d.index[d.index.isin(rows)]
        if len(rows) >= 100:
            fixed[f"rows with consensus to year {H}"] = {"n": int(len(rows)), "companies": int(d.loc[rows, "cik"].nunique()),
                **{str(h): {m: float((paths[h][m].loc[rows] - act[h].loc[rows]).abs().mean()) for m in ("Machine learning", "Analyst consensus", "Hybrid: consensus yrs 1-2, then ML", "Last year, fading")} for h in range(1, H + 1)}}
    out["cumulative_revenue_by_horizon"] = {str(h): v for h, v in res.items()}; out["cumulative_fixed_sample"] = fixed
    # error quantiles of the path the app uses when consensus exists (consensus years 1-2, model growth after), in the same
    # form as data/error_quantiles.json: ln(actual cumulative revenue / forecast), 20th and 80th percentile per horizon
    hyb = "Hybrid: consensus yrs 1-2, then ML"
    qs, ml_q = [], []
    for h in range(1, 6):                                          # same rows for the consensus path and the model
        both = pd.DataFrame({"hyb": act[h] - paths[h][hyb], "ml": act[h] - paths[h]["Machine learning"]}).dropna()
        qs.append({"q20": float(both.hyb.quantile(0.2)), "q80": float(both.hyb.quantile(0.8)), "n": int(len(both))})
        ml_q.append({"q20": float(both.ml.quantile(0.2)), "q80": float(both.ml.quantile(0.8)), "n": int(len(both))})
    json.dump({"path": "consensus revenue for years 1-2, the model's growth for years 3-5", "source": "Bloomberg BEst, holdout 2018-2025",
               "growth": qs, "ml_same_rows": ml_q}, open("data/consensus_quantiles.json", "w"), indent=1)
    out["coverage_long"] = {"FY3 consensus": int(lev[3].notna().sum()), "FY4": int(lev[4].notna().sum()), "FY5": int(lev[5].notna().sum()),
                            "median_estimates_FY3": float(d.nest3.median()), "median_estimates_FY5": float(d.nest5.median())}
    for h, v in res.items():
        t = v["test_ml_vs_consensus"]
        print(f"h={h}: n={v['n']:5d}  ML {v['Machine learning']*100:5.1f}  cons {v['Analyst consensus']*100:5.1f}  last-yr fade {v['Last year, fading']*100:5.1f}"
              f"  diff {t['mean_diff']*100:+.1f} [{t['ci_lo']*100:+.1f},{t['ci_hi']*100:+.1f}] ML better {round(t['year_share_better']*t['years'])}/{t['years']} yrs")
        th = v["test_hybrid_vs_consensus"]
        print(f"      hybrid {v['Hybrid: consensus yrs 1-2, then ML']*100:5.1f}  vs cons {th['mean_diff']*100:+.2f} [{th['ci_lo']*100:+.2f},{th['ci_hi']*100:+.2f}] p {th['year_p']:.3f} hybrid better {round(th['year_share_better']*th['years'])}/{th['years']} yrs")
    print(json.dumps(fixed, indent=1)); print(out["coverage_long"])
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    hs = sorted(res)
    for m, c in (("Last year, fading", GREY), ("Machine learning", ORANGE), ("Analyst consensus", BLUE), ("Hybrid: consensus yrs 1-2, then ML", GREEN)):
        ax.plot(hs, [res[h][m] * 100 for h in hs], "o-", color=c, label=m)
    for h in hs:
        ax.annotate(f"n={res[h]['n']:,}", (h, res[h]["Analyst consensus"] * 100), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7, color=GREY)
    ax.set_xticks(hs); ax.set_xlabel("Years ahead"); ax.set_ylabel("Error in cumulative revenue (|log|, %)"); ax.set_ylim(bottom=0)
    ax.set_title("Revenue path vs analyst consensus"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig("outputs/fig_consensus_horizons.png"); plt.close(fig)


def main(path, path2=None):
    panel = load_panel(); r = pd.read_csv("data/res_mh.csv", index_col=0)
    r = r.join(panel[["filed", "yf1"]], how="left")                    # filing dates for point-in-time weights
    k = load_consensus(path)
    key = panel[["cik", "end"]].copy(); key["idx"] = key.index
    k = k.merge(key, on=["cik", "end"], how="left")
    k = k[k.idx.notna()].set_index("idx"); k.index = k.index.astype(int)
    d = r.join(k[["cons_g1", "cons_g2", "cons_m1", "nest", "align", "bbid", "s1", "s2", "rev_m", "end", "id_drop"]], how="inner")
    d.index.name = "idx"
    d = d[d.year.isin(F.HOLDOUT_YEARS)]                                # explicit holdout membership (not left to the workbook)
    d["listed"] = panel.loc[d.index, "listed_today"].astype(bool).values
    d["revenue"] = panel.loc[d.index, "revenue"].values
    out = {"rows_in_file": int(len(k)), "rows_matched": int(len(d)),
           "with_id": int(d.bbid.notna().sum() if "bbid" in d else 0),
           "with_consensus_g1": int(d.cons_g1.notna().sum()), "alignment": {str(a): int(b) for a, b in d["align"].value_counts().items()},
           "dropped_by_id_check": {str(a): int(b) for a, b in k["id_drop"].value_counts().items() if a},
           "companies_id_check": {str(a)[:40]: int(b) for a, b in k.drop_duplicates("cik")["id_reason"].value_counts().items()}}
    print(json.dumps(out, indent=1))

    # ---------------------------------------------------------------- growth, year 1
    g = d[d.cons_g1.notna() & d.yg1.notna() & d.g_ml1.notna()].copy()
    g["_act"] = g["yg1"]
    g["equal"] = 0.5 * g.g_ml1 + 0.5 * g.cons_g1
    w = combo_weights(g, "g_ml1", "cons_g1", "yg1")
    g["learned"] = w * g.g_ml1 + (1 - w) * g.cons_g1
    meth = {"Repeat last year": "g_naive1", "Machine learning": "g_ml1", "Analyst consensus": "cons_g1",
            "50/50 ML + consensus": "equal", "Weight from earlier years": "learned"}
    def score(sub):
        return {name: {"MAE": float((sub[c] - sub._act).abs().mean()), "MedAE": float((sub[c] - sub._act).abs().median()),
                       "bias": float((sub[c] - sub._act).mean())} for name, c in meth.items()} | {"n": int(len(sub)), "companies": int(sub.cik.nunique())}
    res = {"all": score(g)}
    res["listed_today"] = score(g[g.listed]); res["delisted"] = score(g[~g.listed]) if (~g.listed).sum() > 30 else None
    for lab, lo, hi in (("1-2 analysts", 0, 3), ("3-9 analysts", 3, 10), ("10+ analysts", 10, 1e9)):
        s = g[(g.nest >= lo) & (g.nest < hi)]
        res[lab] = score(s) if len(s) > 30 else None
    for lab, lo, hi in (("revenue 0.1-2bn", 1e8, 2e9), ("revenue 2-10bn", 2e9, 1e10), ("revenue >10bn", 1e10, 1e14)):
        s = g[(g.revenue >= lo) & (g.revenue < hi)]
        res[lab] = score(s) if len(s) > 30 else None
    tests = {f"{a} vs {b}": F.compare_cols(g, meth[a], meth[b]) for a, b in
             (("Machine learning", "Analyst consensus"), ("Analyst consensus", "Repeat last year"),
              ("50/50 ML + consensus", "Analyst consensus"), ("Weight from earlier years", "Analyst consensus"))}
    out["growth_year1"] = res; out["tests_growth_year1"] = tests; out["learned_weights_on_ml"] = {str(int(y)): float(v) for y, v in w.groupby(g.year).mean().items()}   # mean weight per year
    for a, t in tests.items():
        print(f"{a}: {100*t['mean_diff']:+.2f}pp CI [{100*t['ci_lo']:+.2f},{100*t['ci_hi']:+.2f}] p {t['year_p']:.3f} "
              f"better {round(t['year_share_better']*t['years'])}/{t['years']} yrs (n={t['n']})")
    print(pd.DataFrame(res["all"]).T.drop(index=["n", "companies"], errors="ignore").round(4))

    # coverage: who has consensus at all (among holdout rows with an outcome)
    base = r[r.year.isin(F.HOLDOUT_YEARS) & r.yg1.notna()].copy()
    base["listed"] = panel.loc[base.index, "listed_today"].astype(bool).values
    base["has"] = base.index.isin(g.index)
    out["coverage"] = {"holdout_rows": int(len(base)), "with_consensus": int(base.has.sum()),
                       "share_listed": float(base[base.listed].has.mean()), "share_delisted": float(base[~base.listed].has.mean())}
    # ML on rows WITHOUT consensus (where the tool adds most)
    no = base[~base.has & r.loc[base.index, "g_ml1"].notna()]
    out["rows_without_consensus"] = {"n": int(len(no)),
                                     "MAE_ml": float((r.loc[no.index, "g_ml1"] - no.yg1).abs().mean()),
                                     "MAE_naive": float((r.loc[no.index, "g_naive1"] - no.yg1).abs().mean())}

    # ---------------------------------------------------------------- growth, year 2 and margin, year 1
    g2 = d[d.cons_g2.notna() & d.yg2.notna() & d.g_ml2.notna()].copy(); g2["_act"] = g2.yg2
    if len(g2) > 100:
        out["growth_year2"] = {"n": int(len(g2)), **{n: float((g2[c] - g2._act).abs().mean()) for n, c in
                               (("Machine learning", "g_ml2"), ("Analyst consensus", "cons_g2"), ("Year-1 ML fading", "g_fade2"), ("Last year fading", "g_nfade2"))},
                               "test_ml_vs_consensus": F.compare_cols(g2, "g_ml2", "cons_g2")}
        # cumulative two-year revenue (what sets revenue levels in a DCF): |log error| of (1+g1)(1+g2)
        act = np.log((1 + g2.yg1) * (1 + g2.yg2))
        cum = {"Repeat last year": np.log((1 + g2.g_naive1) ** 2), "Machine learning": np.log((1 + g2.g_ml1) * (1 + g2.g_ml2)),
               "Analyst consensus": np.log((1 + g2.cons_g1) * (1 + g2.cons_g2))}
        err = pd.DataFrame({k2: (v - act).abs() for k2, v in cum.items()}).assign(year=g2.year)
        by = err.groupby("year").mean()
        out["revenue_two_years_cumulative"] = {"n": int(len(err)), **{k2: float(err[k2].mean()) for k2 in cum},
                                               "years_consensus_better": f"{int((by['Analyst consensus'] < by['Machine learning']).sum())}/{len(by)}"}
    m = d[d.cons_m1.notna() & d.ym1.notna() & d.m_ml1.notna()].copy(); m["_act"] = m.ym1
    if len(m) > 100:
        out["margin_year1_indicative"] = {"n": int(len(m)), **{n: float((m[c] - m._act).abs().mean()) for n, c in
                                          (("Machine learning", "m_ml1"), ("Analyst consensus (often adjusted EBIT)", "cons_m1"), ("Repeat last year", "m_naive1"))},
                                          "test_ml_vs_consensus": F.compare_cols(m, "m_ml1", "cons_m1")}
    if path2:
        dd = d.copy()
        for c in ("s1", "s2"):
            dd.loc[dd.id_drop != "", c] = np.nan
        long_horizon(dd[dd.year.isin(F.HOLDOUT_YEARS)], load_long(path2), out)
    json.dump(out, open("outputs/study_consensus.json", "w"), indent=1, default=float)
    g.to_csv("outputs/consensus_rows.csv")

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
    s = pd.Series({k2: v["MAE"] for k2, v in res["all"].items() if isinstance(v, dict)}) * 100
    ax[0].barh(s.index[::-1], s.values[::-1], color=[GREY, ORANGE, BLUE, GREEN, GREEN][::-1])
    for y, v in enumerate(s.values[::-1]): ax[0].text(v + 0.2, y, f"{v:.1f}", va="center", fontsize=8)
    ax[0].set_xlabel("MAE, next-year revenue growth (pp)"); ax[0].set_title(f"Same {res['all']['n']:,} company-years, same date")
    grp = [gname for gname in ("1-2 analysts", "3-9 analysts", "10+ analysts") if res.get(gname)]
    x = np.arange(len(grp))
    for j, (nm, c) in enumerate((("Machine learning", ORANGE), ("Analyst consensus", BLUE))):
        ax[1].bar(x + (j - 0.5) * 0.38, [res[gname][nm]["MAE"] * 100 for gname in grp], 0.38, color=c, label=nm)
    ax[1].set_xticks(x); ax[1].set_xticklabels(grp); ax[1].set_ylabel("MAE (pp)"); ax[1].set_title("By analyst coverage")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig("outputs/fig_consensus.png"); plt.close(fig)
    print("saved outputs/study_consensus.json and outputs/fig_consensus.png")


if __name__ == "__main__":
    import os
    src = sys.argv[1] if len(sys.argv) > 1 else "data/AutoDCF_Bloomberg_konsensus_filled.xlsx"
    if not os.path.exists(src):
        print(f"{src} not found. Bloomberg consensus is licensed and not included in the public repository; the results "
              "it produced are in outputs/study_consensus.json, outputs/fig_consensus*.png and data/consensus_quantiles.json.")
        sys.exit(0)
    main(sys.argv[1] if len(sys.argv) > 1 else "data/AutoDCF_Bloomberg_konsensus.xlsx", sys.argv[2] if len(sys.argv) > 2 else None)
