"""Step 9: how much does the year-1 error fall once 3, 6 or 9 months of the year are reported? (the app's nowcast)

For company-years of a random subset of study companies, next year's revenue growth and EBIT margin are estimated at the
10-K date (repeat last year; out-of-sample ML from data/res_mh.csv) and after the 10-Qs for 3, 6 and 9 months of the next
year. Several simple rules combine the year-to-date figures with the model (autodcf/nowcast.combine). As in the rest of
the study, the rule for each number of months is chosen on the validation years 2014-2017 and reported on 2018-2025.

    python run_study_nowcast.py [n_companies]      # downloads 10-Q year-to-date facts once (about 1 second per company)
"""
import json, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel
from autodcf import forecast as F, nowcast as N

ORANGE, GREY, BLUE = "#f47230", "#8a8a8a", "#257de0"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
n_comp = int(sys.argv[1]) if len(sys.argv) > 1 else 500
panel = load_panel(); r = pd.read_csv("data/res_mh.csv", index_col=0)
h = r[r.year.isin(F.VALID_YEARS + F.HOLDOUT_YEARS) & r.yg1.notna() & r.ym1.notna() & r.g_ml1.notna()]
ciks = pd.Series(h.cik.unique()).sample(n=min(n_comp, h.cik.nunique()), random_state=2026).tolist()
G_RULES, M_RULES = ("ytd", "blend", "model"), ("ytd", "blend", "model+change", "last+change", "seasonal", "model")
rows = []
for cik in ciks:
    q = N.fetch_ytd(cik)
    for i, x in h[h.cik == cik].iterrows():
        p = panel.loc[i]
        for m in (3, 6, 9):
            # a current-period 10-Q filed after this 10-K and strictly before the year's own 10-K (so a later filing's
            # comparative figures, or a 10-Q filed on the outcome date, can never be used)
            nc = N.nowcast(q, p.end, p.revenue, p.ebit, months=m, after=p.filed,
                           asof=p.yf1 - pd.Timedelta(days=1) if pd.notna(p.yf1) else None)
            if nc is None or "m_ytd" not in nc: continue
            row = dict(idx=i, cik=int(cik), year=int(x.year), months=m, yg=x.yg1, ym=x.ym1, g_naive=x.g0, m_naive=x.m0, g_ml=x.g_ml1, m_ml=x.m_ml1,
                       nowcast_filed=nc.get("filed"), outcome_filed=p.yf1)
            for gr in G_RULES:
                for mr in M_RULES:
                    g, mm, _ = N.combine(nc, x.g_ml1, x.m_ml1, x.m0, {str(m): {"g": gr, "m": mr}})
                    row[f"g_{gr}"], row[f"m_{mr}"] = g, mm
            rows.append(row)
D = pd.DataFrame(rows); D.to_csv("outputs/nowcast_rows.csv", index=False)
cut = F.selection_cutoff(panel)                       # rules chosen only on validation outcomes public before the holdout
V = D[D.year.isin(F.VALID_YEARS) & (pd.to_datetime(D.outcome_filed) < cut)]
H = D[D.year.isin(F.HOLDOUT_YEARS)]
mae = lambda d, c, a: float((d[c] - d[a]).abs().mean())
spec, out = {}, {"companies": len(ciks), "rows": int(len(D)), "validation_rows": int(len(V)), "selection_cutoff": str(cut.date()), "by_months": {}}
for m in (3, 6, 9):
    v, t = V[V.months == m], H[H.months == m]
    gr = min(G_RULES, key=lambda k: mae(v, f"g_{k}", "yg")); mr = min(M_RULES, key=lambda k: mae(v, f"m_{k}", "ym"))
    spec[str(m)] = {"g": gr, "m": mr}
    t = t.assign(_act=t.yg)
    tg = F.compare_cols(t, f"g_{gr}", "g_ml")
    tm = F.compare_cols(t.assign(_act=t.ym), f"m_{mr}", "m_ml")
    out["by_months"][str(m)] = {"rule": spec[str(m)], "n_holdout": int(len(t)),
        "validation_MAE": {"g": {k: mae(v, f"g_{k}", "yg") for k in G_RULES}, "m": {k: mae(v, f"m_{k}", "ym") for k in M_RULES}},
        "holdout_MAE": {"g_naive": mae(t, "g_naive", "yg"), "g_ml": mae(t, "g_ml", "yg"), "g_nowcast": mae(t, f"g_{gr}", "yg"),
                        "m_naive": mae(t, "m_naive", "ym"), "m_ml": mae(t, "m_ml", "ym"), "m_nowcast": mae(t, f"m_{mr}", "ym")},
        "test_growth_vs_ml": tg, "test_margin_vs_ml": tm,
        # actual minus forecast, the direction in which the app adds them to the forecast (Bear = forecast + q20)
        "error_quantiles": {"g": [float((t.yg - t[f"g_{gr}"]).quantile(a)) for a in (0.2, 0.8)],
                            "m": [float((t.ym - t[f"m_{mr}"]).quantile(a)) for a in (0.2, 0.8)]}}
for m in spec:                                                  # year-1 Bear/Bull once months are known (holdout errors)
    spec[m]["q20_80"] = out["by_months"][m]["error_quantiles"]
json.dump(spec, open("data/nowcast_spec.json", "w"), indent=1)
json.dump(out, open("outputs/study_nowcast.json", "w"), indent=1, default=float)
for m, o in out["by_months"].items():
    hm = o["holdout_MAE"]
    print(f"{m} months: rule {o['rule']} | growth MAE naive {hm['g_naive']:.3f} ML {hm['g_ml']:.3f} nowcast {hm['g_nowcast']:.3f} "
          f"| margin MAE naive {hm['m_naive']:.3f} ML {hm['m_ml']:.3f} nowcast {hm['m_nowcast']:.3f} | n {o['n_holdout']}")
    for k in ("test_growth_vs_ml", "test_margin_vs_ml"):
        x = o[k]; print(f"   {k}: {100*x['mean_diff']:+.2f}pp CI [{100*x['ci_lo']:+.2f},{100*x['ci_hi']:+.2f}] better {round(x['year_share_better']*x['years'])}/{x['years']} yrs")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
for a, key, t in ((ax[0], "g", "Next-year revenue growth"), (ax[1], "m", "Next-year EBIT margin")):
    v = [out["by_months"]["3"]["holdout_MAE"][f"{key}_naive"], out["by_months"]["3"]["holdout_MAE"][f"{key}_ml"]] + \
        [out["by_months"][m]["holdout_MAE"][f"{key}_nowcast"] for m in ("3", "6", "9")]
    v = [x * 100 for x in v]
    a.bar(range(5), v, color=[GREY, ORANGE, BLUE, BLUE, BLUE])
    for x, y in enumerate(v): a.text(x, y + 0.2, f"{y:.1f}", ha="center", fontsize=8)
    a.set_xticks(range(5)); a.set_xticklabels(["Naive\n(10-K)", "ML\n(10-K)", "3 months", "6 months", "9 months"]); a.set_ylabel("MAE (pp)"); a.set_title(t)
fig.tight_layout(); fig.savefig("outputs/fig_nowcast.png"); plt.close(fig)
