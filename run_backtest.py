"""Step 6: is the DCF value a useful trading signal? (portfolio test, holdout period)

Each month, every company with a price is ranked by equity value / market value, using its latest 10-K filed before the
month (within 12 months) and the OUT-OF-SAMPLE five-year forecasts for that filing (data/res_mh.csv). Equal-weighted
long-short portfolio: top quintile minus bottom quintile, rebalanced monthly. Costs: 20 basis points per unit of one-way
turnover. Signals: DCF with the ML paths, DCF with last year fading (the naive baseline), the revision (ML value / naive
value) and the earnings yield (net income / market value) as a classical value benchmark. Common WACC 8%.

Delisted companies: Yahoo has prices only for companies that are still listed. If the filled Bloomberg workbook is
given, monthly market values and total-return indices for delisted companies (sheets VALFRI_*, IDs checked with
autodcf/bbg_match.py) are added, so acquired and failed companies stay in the portfolios until they disappear. Bloomberg
carries the last value forward after delisting; each series is cut at its last change. Remaining caveats: delisted
companies without a valid Bloomberg ID are still missing; listed companies earn price returns (Yahoo), delisted ones total
returns (Bloomberg); the final price of a bankrupt company may overstate its delisting return.

    python run_backtest.py [data/AutoDCF_Bloomberg_konsensus_filled.xlsx]
"""
import sys
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel_ext
from autodcf import forecast as F, dcf as D, pipeline as PL
from autodcf.bbg_match import id_check

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#2a9d8f"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COST, W = 0.0020, 0.08
panel = load_panel_ext(); r = pd.read_csv("data/res_mh.csv", index_col=0)
px = pd.read_csv("data/prices.csv.gz", parse_dates=["date"]); px["split"] = px["split"].fillna(0.0)
tick = {int(k): v for k, v in PL.ticker_by_cik().items()}
close = px.pivot_table(index="date", columns="ticker", values="close").resample("ME").last()
close = close.iloc[:-1]                                                        # drop the current, incomplete month
ret = close.pct_change(fill_method=None).mask(lambda x: (x > 3) | (x < -0.95))   # obvious data errors (listed companies survived)
spl = px[px.split > 0][["date", "ticker", "split"]]
BBG = sys.argv[1] if len(sys.argv) > 1 else None
import os
if BBG and not os.path.exists(BBG):
    print(f"{BBG} not found (licensed Bloomberg data are not in the public repository): running on survivors only"); BBG = None


def bbg_monthly(path, sheet, ok):
    """One column per company (key 'BBG:<cik>'), month-end index; values after the last change are removed."""
    d = pd.read_excel(path, sheet_name=sheet, header=None)
    cols = {}
    for j in range(1, d.shape[1], 2):
        cik = pd.to_numeric(d.iloc[2, j], errors="coerce")
        if pd.isna(cik) or int(cik) not in ok: continue
        v = pd.Series(pd.to_numeric(d.iloc[5:, j], errors="coerce").values, index=pd.to_datetime(d.iloc[5:, j - 1], errors="coerce").values)
        v = v[v.index.notna()].dropna()
        if len(v) < 3: continue
        last = v.ne(v.shift()).to_numpy().nonzero()[0].max()           # last month the value moved
        v = v.iloc[:last + 1]
        v.index = v.index.to_period("M").to_timestamp("M")
        cols[f"BBG:{int(cik)}"] = v[~v.index.duplicated(keep="last")]
    return pd.DataFrame(cols)


bmcap = None
if BBG:
    ids = id_check(pd.read_excel(BBG, sheet_name="Bolag"))
    ok = set(ids[ids.id_ok & ids.id_reason.ne("listed today")].cik)
    btr = bbg_monthly(BBG, "VALFRI_TotAvk_Mån", ok).reindex(close.index)
    bmcap = bbg_monthly(BBG, "VALFRI_Börsvärde_Mån", ok).reindex(close.index) * 1e6
    both = btr.columns.intersection(bmcap.columns); btr, bmcap = btr[both], bmcap[both]
    bret = btr.pct_change(fill_method=None).mask(lambda x: x > 3)          # large losses of delisted companies are real: kept
    ret = pd.concat([ret, bret], axis=1)
    print(f"Bloomberg: {btr.shape[1]} delisted companies with monthly total returns")

company, scen = PL.company_from_row, PL.study_scenario                         # same construction as the valuation study
sig = []
for i, x in r[r.year.isin(F.HOLDOUT_YEARS)].iterrows():
    p = panel.loc[i]; t = tick.get(int(p.cik))
    if (t is None or t not in close.columns) and bmcap is not None and f"BBG:{int(p.cik)}" in bmcap.columns:
        t = f"BBG:{int(p.cik)}"                                               # delisted company, Bloomberg prices
    if t is None or (t not in close.columns and not t.startswith("BBG:")) or not p.shares > 0 or pd.isna(x.get("g_ml5")): continue
    c = company(p); gt, ronic, _ = PL.terminal_inputs(PL.firm_roic(p), W, reinv=PL.firm_reinv(p))
    mlr = float(np.clip(x.m_lr, -.2, .5))
    eq_ml = D.run(c, scen([x[f"g_ml{h}"] for h in F.HORIZONS], [x[f"m_ml{h}"] for h in F.HORIZONS], gt, ronic))["equity"]
    g, m = PL.build_paths("naive", 5, [0] * 5, [0] * 5, float(np.clip(p.g, -.3, .6)), float(np.clip(p.margin, -.5, .5)), gt, mlr)
    eq_nv = D.run(c, scen(g, m, gt, ronic))["equity"]
    s = spl[(spl.ticker == t) & (spl.date > p.filed)]["split"]
    sig.append(dict(cik=int(p.cik), ticker=t, filed=p.filed, shares=c.shares * (float(s.prod()) if len(s) else 1.0),
                    ni=p.net_income, v_ml=eq_ml, v_naive=eq_nv))
S = pd.DataFrame(sig)

recs = []
months = close.index[close.index >= S.filed.min() + pd.Timedelta(days=31)][:-1]
for mth in months:
    nxt = close.index[close.index.get_loc(mth) + 1]
    live = S[(S.filed < mth - pd.offsets.MonthBegin(1)) & (S.filed >= mth - pd.Timedelta(days=365))]
    live = live.sort_values("filed").groupby("cik").tail(1)
    yh = ~live.ticker.str.startswith("BBG:")
    mcap = np.full(len(live), np.nan)
    mcap[yh.values] = close.loc[mth, live.ticker[yh]].values * live.shares[yh].values   # split-adjusted price x split-adjusted shares
    if bmcap is not None and (~yh).any():
        mcap[(~yh).values] = bmcap.loc[mth, live.ticker[~yh]].values                    # Bloomberg market value (delisted)
    df = pd.DataFrame({"cik": live.cik.values, "mcap": mcap, "r": ret.loc[nxt, live.ticker].values, "delisted": (~yh).values,
                       "DCF (ML paths)": live.v_ml.values / mcap, "DCF (last year fading)": live.v_naive.values / mcap,
                       "Forecast revision": live.v_ml.values / np.where(live.v_naive.values > 0, live.v_naive.values, np.nan) - 1,
                       "Earnings yield": live.ni.values / mcap}).replace([np.inf, -np.inf], np.nan)
    # eligibility is decided with formation-date data only. A missing next-month return (the stock stopped trading, or the
    # observation is missing or masked as a data error) is set to 0% in the base case: an approximation, since the actual
    # exit proceeds are not observed; a sensitivity sets it to -100%. The next month's data never decide who is in a portfolio.
    df = df[df.mcap > 0]
    df["missing"] = df.r.isna(); df["r"] = df.r.fillna(0.0)
    if len(df) >= 50: recs.append((nxt, df))

SIGNALS = ["DCF (ML paths)", "DCF (last year fading)", "Forecast revision", "Earnings yield"]
def nw_t(x, lags=6):
    """t-statistic of the mean with Newey-West (HAC) standard errors, so autocorrelated months are not treated as independent."""
    x = np.asarray(x, float); n = len(x); e = x - x.mean()
    s2 = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(s2 / n))


def stats(x):
    cum = (1 + x).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, cum.values])[1:]            # wealth starts at 1: a first-month loss is a drawdown
    dd = cum.values / peak - 1
    return dict(ann_return=float((1 + x.mean()) ** 12 - 1), ann_vol=float(x.std() * np.sqrt(12)),      # annualised mean monthly return
                sharpe=float(x.mean() / x.std() * np.sqrt(12)), max_drawdown=float(dd.min()), t_stat=nw_t(x))
results, curves = {}, {}
for s in SIGNALS:
    prev_w, rows = None, []
    for nxt, df in recs:
        d = df[df[s].notna()]
        q = pd.qcut(d[s].rank(method="first"), 5, labels=False).values
        w = pd.Series(0.0, index=d.cik.values)
        w[d.cik.values[q == 4]] = 1 / (q == 4).sum(); w[d.cik.values[q == 0]] = -1 / (q == 0).sum()
        gross = float((w.values * d.r.values).sum())
        held_missing = d["missing"].values & (w.values != 0)
        gross_m100 = float((w.values * np.where(held_missing, -1.0, d.r.values)).sum())     # sensitivity: missing = -100%
        turn = float(w.subtract(prev_w, fill_value=0).abs().sum() / 2) if prev_w is not None else 1.0
        rows.append(dict(date=nxt, gross=gross, net=gross - COST * 2 * turn, net_m100=gross_m100 - COST * 2 * turn, turnover=turn,
                         n=len(d), n_delisted=int(d.delisted.sum()), n_missing_held=int(held_missing.sum()),
                         n_missing_eligible=int(d["missing"].sum())))
        # holdings drift with returns before the next rebalance: turnover is measured against the drifted weights
        g_ = w * (1 + pd.Series(d.r.values, index=d.cik.values))
        lg, sh = g_[w > 0], g_[w < 0]
        prev_w = pd.concat([lg / lg.sum(), -(sh / sh.sum())]) if len(lg) and len(sh) else w
    R = pd.DataFrame(rows).set_index("date")
    results[s] = {"gross": stats(R.gross), "net": stats(R.net), "avg_monthly_turnover": float(R.turnover.iloc[1:].mean()),
                  "months": int(len(R)), "avg_stocks": float(R.n.mean()), "avg_delisted_stocks": float(R.n_delisted.mean()),
                  "avg_missing_held_per_month": float(R.n_missing_held.mean()),
                  "avg_missing_eligible_per_month": float(R.n_missing_eligible.mean()),
                  "net_if_missing_minus_100pct": stats(R.net_m100),
                  "period": [str(R.index.min().date()), str(R.index.max().date())],
                  "sample": "listed (Yahoo) + delisted with Bloomberg prices" if BBG else "surviving companies only (Yahoo)"}
    curves[s] = (1 + R.net).cumprod()
    print(s, {k: round(v, 3) for k, v in results[s]["net"].items()}, "turnover", round(results[s]["avg_monthly_turnover"], 3))
# with the licensed Bloomberg file: the reported results (outputs/backtest.json); without it: survivors only, saved
# separately so a run without the licensed data never overwrites the numbers in the manuscript
SUF = "" if BBG else "_survivors"
json.dump(results, open(f"outputs/backtest{SUF}.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(6.5, 3.0))
for s, col in zip(SIGNALS, [ORANGE, GREY, BLUE, GREEN]):
    ax.plot(curves[s].index, curves[s].values, color=col, lw=1.6 if s.startswith("DCF (ML") else 1.1, label=s)
ax.axhline(1, color="black", lw=0.5); ax.set_ylabel("Growth of $1 (net of costs)")
ax.set_title("Long-short quintile portfolios, holdout period" + (", incl. delisted companies" if BBG else ", surviving companies")); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"outputs/fig_backtest{SUF}.png"); plt.close(fig)
print(f"saved outputs/backtest{SUF}.json" + ("" if BBG else " (survivors only: the licensed Bloomberg workbook was not given)"))
