"""AutoDCF: machine-learning forecasts into a transparent DCF with an editable Excel model.  streamlit run app.py"""
import io, json, math, os, tempfile
import numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from autodcf.panel import load_panel_ext, load_peer_pool
from autodcf import model as M, dcf as D, pipeline as PL, excel as X, explain as E, forecast as F, relative as R

st.set_page_config(page_title="AutoDCF", page_icon="📊", layout="wide")
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
DISC = ("AutoDCF is an educational tool, not investment advice. Valuations are estimates from simple models and historical data. "
        "They are not predictions or price targets, and investing involves risk.")

@st.cache_resource(show_spinner="Loading data and training the forecasting models (years 1-5)...")
def load():
    main = load_panel_ext(); fs = M.default_feats()                          # price-free set chosen on the validation years
    return main, {False: M.train_models(main, fs), True: M.train_models(main, fs + F.FEATS_MKT)}, json.load(open("data/error_quantiles.json"))

@st.cache_data(show_spinner="Reading SEC filings and market data...", ttl=3600)      # prices and consensus refresh hourly
def company(ticker, n, mode, mid_year, g_term, use_market, use_nowcast=True, use_consensus=True):
    main, models, quant = load()
    return PL.build(ticker, main, models[use_market], quant, n=n, mode=mode, mid_year=mid_year, g_term=g_term, use_nowcast=use_nowcast,
                    use_consensus=use_consensus)

@st.cache_data
def evidence():
    p = "outputs/mh_scores.csv"
    js = lambda f: json.load(open(f)) if os.path.exists(f) else None
    return (pd.read_csv(p) if os.path.exists(p) else None), js("outputs/valuation_study.json"), js("outputs/study_mh.json"), js("outputs/study_ext.json"), js("outputs/study_consensus.json")

main, models, quant = load(); ev, VAL, MH, EXT, CON = evidence()
score = {}
if ev is not None:
    for h in (1, 5):
        for m in ("ml", "nfade"):
            row = ev[(ev.h == h) & (ev.method == m)]
            if len(row):
                score[f"g{h}_{m}"] = float(row.g_MAE.iloc[0]); score[f"m{h}_{m}"] = float(row.m_MAE.iloc[0])

st.sidebar.title("AutoDCF")
ticker = st.sidebar.text_input("US-listed ticker", "WMT").strip().upper()
st.sidebar.caption("Works for non-financial companies with annual revenue above $100m and at least three consecutive years of 10-K data.")
n = st.sidebar.radio("Explicit forecast period", [5, 10], horizontal=True, format_func=lambda x: f"{x} years")
mode = st.sidebar.selectbox("Forecast path", ["ml", "fade", "naive"], format_func=lambda x: {
    "ml": "Machine learning, year by year (1-5)", "fade": "Machine learning year 1, then straight-line fade",
    "naive": "Baseline: last year repeated, then fade"}[x])
use_market = st.sidebar.checkbox("Forecast model uses share-price variables", False, help="Off (default): the forecasts use annual filings, the latest quarter and macro data but no share-price variables. (The DCF itself always uses today's price for the WACC weights and dividend yield, combined with debt, cash and shares from the last annual balance sheet.) On: the model also sees 12-month return, volatility and valuation multiples. It forecasts growth slightly better in tests, but the forecast then partly reflects the price, so comparing the DCF with the price becomes partly circular.")
mid_year = st.sidebar.checkbox("Mid-year discounting", True, help="Cash flows arrive during the year, so they are discounted half a year less.")
use_nowcast = st.sidebar.checkbox("Update year 1 with the latest quarterly reports (10-Q)", True,
                                  help="Year 1 = months already reported this fiscal year + an estimate of the rest (same months last year, scaled by this year's growth and margin change).")
use_consensus = st.sidebar.checkbox("Use today's analyst consensus for revenue in years 1-2", True,
                                    help="When analysts cover the company (Yahoo Finance), revenue growth in years 1-2 follows their average estimate and the model takes over from year 3. "
                                         "In tests on 2018-2025 (Bloomberg consensus taken the day before each 10-K) this path had a lower revenue error than the model alone; for the growth of years 3-5 the two were close. "
                                         "Margins always come from the model.")
g_term_in = st.sidebar.slider("Terminal growth (nominal, all companies)", 0.0, 0.04, PL.G_TERM, 0.0025, format="%.4f",
                              help="Long-run growth after the explicit years: about 2% inflation plus a little real growth. The company-specific part is the return on new capital, which sets how much must be reinvested.")
st.title("📊 AutoDCF")
st.caption("Machine-learning forecasts of revenue growth and margin feed a transparent DCF, peer multiples and an editable Excel model. " + DISC)

try:
    c, scen, naive, meta = company(ticker, n, mode, mid_year, g_term_in, use_market, use_nowcast, use_consensus)
except Exception as e:
    st.error(f"Could not build a model for {ticker}: {e}"); st.stop()
if meta["notes"]:
    st.warning("; ".join(meta["notes"]))

with st.sidebar.expander("Adjust Base-case assumptions"):
    b = scen["Base"]
    dg = st.slider("Shift revenue growth, all years (pp)", -10.0, 10.0, 0.0, 0.5) / 100
    dm = st.slider("Shift EBIT margin, all years (pp)", -10.0, 10.0, 0.0, 0.5) / 100
    wacc = st.slider("WACC", 0.04, 0.16, float(round(b.wacc, 3)), 0.0025, format="%.4f")
    gt = st.slider("Terminal growth", 0.0, 0.04, float(round(b.g_term, 4)), 0.0025, format="%.4f")
    ronic = st.slider("Return on new capital in terminal value", 0.04, 0.40, float(round(max(b.ronic, wacc), 3)), 0.005, format="%.3f")
base = replace(b, g=[x + dg for x in b.g], m=[x + dm for x in b.m], wacc=wacc, g_term=gt, ronic=ronic)
scen = D.make_scenarios(base, meta["qg"], meta["qm"])
naive = replace(naive, wacc=wacc, g_term=gt, ronic=ronic)
res = {k: D.run(c, s) for k, s in scen.items()}; rn = D.run(c, naive)
rb = res["Base"]

@st.cache_resource(show_spinner="Loading the peer universe...")
def peer_pool():
    return load_peer_pool()                    # listed companies (today's 700 largest + listed sample companies)


@st.cache_data(show_spinner="Fetching peer prices...", ttl=3600)
def peers_for(ticker, cik, sic, revenue, end):
    pe, how = R.select_peers(peer_pool(), cik, sic, revenue, end)
    tk = PL.ticker_by_cik()
    prices = PL.peer_prices([tk[int(x)] for x in pe.cik if int(x) in tk]) if len(pe) else {}
    return pe, how, R.peer_multiples(pe, prices, tk), PL.range_52w(ticker)


pe, how, pm, h52 = peers_for(c.ticker, meta["cik"], meta["sic"], c.revenue0, c.fy_end)
rg = R.multiple_ranges(pm); implied = R.implied_per_share(c, meta["ebitda0"], meta["ebit0"], meta["ni0"], rg)
w_, g_, grid = D.sensitivity(c, base)
rv = D.reverse_dcf(c, base)

# ---------------------------------------------------------------- 1. valuation at a glance
st.subheader(f"{c.name} ({c.ticker}): valuation per share")
cols = st.columns(5)
for col, k in zip(cols[:3], ["Bear", "Base", "Bull"]):
    col.metric(f"DCF {k}", f"${res[k]['per_share_today']:,.2f}")
pk = "ev_ebitda" if "ev_ebitda" in implied else (next(iter(implied)) if implied else None)
cols[3].metric(f"Peers {R.LABEL[pk]} (median)" if pk else "Peer multiples", f"${implied[pk]['med']:,.2f}" if pk else "n/a")
cols[4].metric("Current price", "n/a" if c.price != c.price else f"${c.price:,.2f}")
nc, cs = meta.get("nowcast"), meta.get("consensus")
src = []
if cs and mode == "ml":
    src.append(f"Revenue growth in years 1-2 follows today's analyst consensus ({cs['g1']:+.1%} and {cs['g2']:+.1%}; "
               f"{cs['n1'] or '?'} and {cs['n2'] or '?'} analysts, Yahoo Finance) instead of the model's {meta['g_ml'][0]:+.1%} and {meta['g_ml'][1]:+.1%}; "
               f"from year 3 the model's growth is used.")
elif cs and mode == "fade":
    src.append(f"Year-1 revenue growth follows today's analyst consensus ({cs['g1']:+.1%}, Yahoo Finance) and then fades in a straight line to terminal growth.")
elif use_consensus and mode != "naive":
    src.append("No analyst consensus found for this company (or it does not match the last 10-K), so revenue growth comes from the model in every year.")
if nc:
    src.append(f"Year 1 updated with {nc['months']} months of reported results from the 10-Q filed {nc['filed'].date()} "
               f"(revenue {nc['g_ytd']:+.1%} year to date" + (f", EBIT margin {nc['m_ytd']:.1%} against {nc['m_ytd_prior']:.1%} a year earlier" if 'm_ytd' in nc else "")
               + f"): " + ("" if cs else f"growth {nc['g_model']:.1%} -> {meta['g_ml'][0]:.1%}, ") + f"EBIT margin {nc['m_model']:.1%} -> {meta['m_ml'][0]:.1%}.")
if src:
    st.info(" ".join(src))
ff = R.football(c, res, grid, implied, h52)
fig, ax = plt.subplots(figsize=(9, 0.55 * len(ff) + 1.2)); R.plot_football(ff, c.price, ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
st.caption("Football field: value per share by method. White tick = Base/median. Peer multiples apply last fiscal year's EBITDA, EBIT and "
           "net income to the 25th-75th percentile of listed peers. The 52-week range is a market reference and carries no weight.")
st.write(R.ic_summary(c, res, implied, meta, rv))
if len(pm):
    st.markdown(f"**Peers** ({how}, closest in revenue; peers without a price or with negative earnings drop out of a multiple)")
    st.dataframe(pm.assign(mcap=pm.mcap / 1e9, ev=pm.ev / 1e9).rename(columns={"ticker": "Ticker", "name": "Company", "mcap": "Market cap ($bn)", "ev": "EV ($bn)",
                                                                               "ev_ebitda": "EV/EBITDA", "ev_ebit": "EV/EBIT", "pe": "P/E"})
                 .style.format({"Market cap ($bn)": "{:,.1f}", "EV ($bn)": "{:,.1f}", "EV/EBITDA": "{:.1f}", "EV/EBIT": "{:.1f}", "P/E": "{:.1f}"}, na_rep="n/a"),
                 use_container_width=True, hide_index=True)
else:
    st.info("No peer prices could be fetched (Yahoo Finance unavailable or no peers found), so the football field shows only the DCF ranges.")

# ---------------------------------------------------------------- 2. notes on the valuation
with st.expander("Notes on this valuation", expanded=False):
    st.write(f"Fiscal year ending {c.fy_end}. Baseline DCF with last year's growth and margin repeated: ${rn['per_share_today']:,.2f} per share.")
    if c.price == c.price:
        bv = rb["per_share_today"]
        st.write(f"The Base case is {abs(bv / c.price - 1):.0%} {'below' if bv < c.price else 'above'} the current price. "
                 "That is not a signal to buy or sell: a DCF built on fading growth and margins that return to their history often falls below prices "
                 "that already expect strong growth. The Market-implied tab shows what the price assumes.")
    if rb["clamped"]:
        st.warning("Terminal growth was limited so that it stays below WACC.")
    st.success(E.compare_text(c, rb, rn))
    if meta.get("g_own") == meta.get("g_own") and meta.get("g_own") is not None and meta["g_own"] < base.g_term - 0.015:
        st.info(f"Recent reinvestment (net capital spending, working capital and acquisitions) would support only about {meta['g_own']:.1%} growth a year "
                f"at this company's return on capital, below the {base.g_term:.1%} terminal rate"
                + (f"; acquisitions were {meta['acq_share']:.0%} of capital spending over the last five years" if meta.get("acq_share", 0) > 0.2 else "")
                + ". The terminal rate is kept at the economy-wide level (see 'Why this terminal growth?'); lower it in the sidebar if you expect the company to shrink.")
    if meta["cyclical"]:
        st.info("This company's EBIT margin has varied a lot recently, so it may be cyclical. The long-run margin is the 3-year average, which is only a rough normalisation.")
    st.markdown("**Which methods fit this company?**")
    st.dataframe(pd.DataFrame(R.select_methods(meta, c, meta["ebitda0"], meta["ni0"]), columns=["Method", "Assessment", "Why"]),
                 use_container_width=True, hide_index=True)

t1, t2, t3, t4, t5 = st.tabs(["Forecast and valuation", "Market-implied (reverse DCF)", "Why these assumptions?", "Download Excel model", "Evidence and limits"])
with t1:
    yrs = [f"FY{int(c.fy_end[:4]) + k}E" for k in range(1, n + 1)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].bar(["FY" + c.fy_end[:4]] + yrs, [c.revenue0 / 1e9] + list(rb["rev"] / 1e9), color=[GREY] + [BLUE] * n)
    ax[0].set_title("Revenue, Base case ($bn)"); ax[0].tick_params(axis="x", labelsize=7, rotation=45)
    ax[1].plot(yrs, rb["g"] * 100, color=BLUE, lw=2, label="Revenue growth, Base")
    ax[1].plot(yrs, rb["m"] * 100, color=ORANGE, lw=2, label="EBIT margin, Base")
    ax[1].plot(yrs, np.array(naive.g) * 100, color=BLUE, ls="--", lw=1, label="Growth, baseline")
    ax[1].plot(yrs, np.array(naive.m) * 100, color=ORANGE, ls="--", lw=1, label="Margin, baseline")
    ax[1].set_title("Growth and margin paths (%)"); ax[1].legend(fontsize=7); ax[1].tick_params(axis="x", labelsize=7, rotation=45)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    tbl = pd.DataFrame({"Revenue ($m)": rb["rev"] / 1e6, "Growth": rb["g"], "EBIT margin": rb["m"], "NOPAT ($m)": rb["nopat"] / 1e6,
                        "FCFF ($m)": rb["fcff"] / 1e6, "PV of FCFF ($m)": rb["fcff"] * rb["df"] / 1e6}, index=yrs)
    st.dataframe(tbl.style.format({"Revenue ($m)": "{:,.0f}", "Growth": "{:.1%}", "EBIT margin": "{:.1%}", "NOPAT ($m)": "{:,.0f}",
                                   "FCFF ($m)": "{:,.0f}", "PV of FCFF ($m)": "{:,.0f}"}), use_container_width=True)
    br = pd.DataFrame({"$ billions": [rb["ev"], -c.debt, -c.minority, -c.pension * (1 - c.tax), c.equity_inv, c.cash, rb["equity"]]},
                      index=["Enterprise value (DCF)", "Debt", "Non-controlling interests", "Pension deficit, after tax",
                             "Equity-method investments", "Cash", "Equity value"])
    br["$ billions"] = br["$ billions"] / 1e9
    st.markdown("**From enterprise value to equity value**")
    st.dataframe(br.style.format("{:,.2f}"), use_container_width=True)
    st.write(f"Terminal value is {rb['tv_share']:.0%} of enterprise value and implies an exit multiple of {rb['implied_exit_ebitda']:.1f}x EBITDA at the end of year {n}"
             + (f" (the market currently pays {D.market_multiples(c)['ev_ebitda']:.1f}x last year's EBITDA)." if c.price == c.price else "."))
    w, g, grid = D.sensitivity(c, base)
    sens = pd.DataFrame(grid, index=[f"WACC {x:.1%}" for x in w], columns=[f"g {x:.1%}" for x in g])
    st.markdown("**Base-case value per share today ($) by WACC and terminal growth**")
    st.dataframe(sens.style.format("{:,.2f}"), use_container_width=True)
with t2:
    rv = D.reverse_dcf(c, base)
    st.write(E.reverse_text(c, rv, base))
    if rv is not None:
        rvt = pd.DataFrame({"Market-implied": [rv["growth"], rv["margin"], rv["wacc"]],
                            "Base case": [rv["base_growth5"], rv["base_margin"], base.wacc]},
                           index=["Revenue growth, years 1-5", "EBIT margin, all years", "WACC"])
        st.dataframe(rvt.style.format("{:.1%}", na_rep="n/a"), use_container_width=True)
    if c.price == c.price:
        mm = D.market_multiples(c); gi = D.implied_exit_growth(c, base, mm["ev_ebitda"])
        st.write(f"Cross-check: if the company were sold at today's market multiple of {mm['ev_ebitda']:.1f}x EBITDA at the end of year {n}, "
                 f"the implied perpetual growth would be {'above the model range' if gi != gi else f'{gi:.1%}'}"
                 f" (model: {meta['g_term']:.1%}). A multiple that implies growth above the economy's is a sign the multiple, not the DCF, is the stretch.")
with t3:
    q = st.radio("Ask the model:", ["Why this revenue growth?", "Why this EBIT margin?", "Why this WACC?", "Why this terminal growth?"], horizontal=True)
    st.write({"Why this revenue growth?": E.why_growth(c, meta, base, score), "Why this EBIT margin?": E.why_margin(c, meta, base, score),
              "Why this WACC?": E.why_wacc(c, meta, base), "Why this terminal growth?": E.why_terminal(c, {**meta, "tv_share_base": rb["tv_share"]}, base)}[q])
    st.caption("Explanations are generated from rules and the numbers above, not by a language model, so they always match the model.")
with t4:
    st.write("The workbook has an Assumptions sheet (blue cells are inputs), one sheet per scenario, a sensitivity table and a summary. "
             "Every number after the inputs is a formula, so editing an assumption recalculates the valuation.")
    with tempfile.TemporaryDirectory() as d:
        path, _ = X.build_workbook(os.path.join(d, "x.xlsx"), c, scen, naive, meta, fcst_note=f"{main.cik.nunique()} US companies (2009-2026), a random sample that includes companies that were later delisted."
                                   + (f" Year 1 is updated with {nc['months']} months of reported results (10-Q filed {nc['filed'].date()})." if nc else ""))
        data = open(path, "rb").read()
    st.download_button("Download Excel model", data, file_name=f"AutoDCF_{c.ticker}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption(f"Source: {c.source}")
with t5:
    if ev is None:
        st.write("Evidence table not found: run the study scripts (see README).")
    else:
        st.markdown("**Out-of-sample forecast error by forecast year, holdout years 2018-2025 (mean absolute error; lower is better)**")
        lab = {"naive": "Repeat last year", "nfade": "Last year, straight-line fade (baseline)", "fade": "Year-1 forecast, straight-line fade", "ml": "Machine learning, year by year"}
        e = ev.assign(method=ev.method.map(lab)).pivot(index="method", columns="h", values="g_MAE").add_prefix("Growth, year ")
        e2 = ev.assign(method=ev.method.map(lab)).pivot(index="method", columns="h", values="m_MAE").add_prefix("Margin, year ")
        st.dataframe(pd.concat([e, e2], axis=1).style.format("{:.3f}"), use_container_width=True)
        pf = VAL["perfect_foresight"] if VAL else None
        p1 = VAL["perfect_foresight_year1"] if VAL else None
        un = VAL["uncertainty"] if VAL else None
        cov = pd.DataFrame(MH["coverage"]) if MH else None
        cg = float(cov[(cov.key == "growth") & (cov.h == 1)].inside.iloc[0]) if cov is not None and len(cov) else float("nan")
        cov_txt = ", ".join(f"{r.inside:.0%} in year {int(r.h)}" for r in cov[(cov.key == "growth") & (cov.n > 0)].itertuples()) if cov is not None and len(cov) else "n/a"
        if CON:
            a1, nc = CON["growth_year1"]["all"], CON["rows_without_consensus"]
            CH = CON.get("cumulative_revenue_by_horizon", {})          # FY3-FY5 are optional (second Bloomberg workbook)
            sy = {h: CH[h]["single_year_growth"] for h in ("3", "4", "5") if CH.get(h, {}).get("single_year_growth")}
            long_txt = ("For the growth of a single later year the two are close ("
                        + "; ".join(f"year {h}: {v['Machine learning']*100:.1f} vs {v['Analyst consensus']*100:.1f}" for h, v in sy.items())
                        + "; none statistically reliable). ") if sy else ""
            cum_txt = ", and it stays ahead on total revenue at every horizon" if len(CH) >= 2 else ""
            con_txt = (f"on the same {a1['n']:,} company-years, with consensus taken the day before the 10-K, Bloomberg analyst consensus forecasts next-year revenue growth better "
                       f"than the model (mean error {a1['Analyst consensus']['MAE']*100:.1f} vs {a1['Machine learning']['MAE']*100:.1f} percentage points; repeating last year: {a1['Repeat last year']['MAE']*100:.1f}), "
                       f"probably because analysts also have management guidance{cum_txt}. " + long_txt + "Combining the two did not beat consensus. "
                       f"About {1 - CON['coverage']['with_consensus']/CON['coverage']['holdout_rows']:.0%} of company-years ({1 - CON['coverage']['share_delisted']:.0%} of later-delisted companies) have no consensus at all; "
                       f"there the model cuts the error from {nc['MAE_naive']*100:.1f} to {nc['MAE_ml']*100:.1f} points. This is why the app uses today's consensus for years 1-2 where it exists.")
        else:
            con_txt = "not yet compared (run run_study_consensus.py with the filled Bloomberg workbook)."
        st.markdown(f"""
- **Sample:** a random draw of US companies that reported revenue above $100m in 2009-2016, so it includes companies that were later acquired or delisted (survivorship bias would otherwise flatter the results).
- **Information used:** annual filings, the latest quarter (Q4 = fiscal year minus nine months, from 10-Q filings) and macro conditions (10-year yield, curve slope, VIX, S&P 500 return), all known when the 10-K was filed. The feature set was chosen by a fixed rule on 2014-2017; 2018-2025 is the holdout. Optionally share-price variables; they make the forecast partly reflect the price, so they are off by default. Analyst consensus (Yahoo) replaces the model's revenue growth in years 1-2 where it exists; the historical Bloomberg comparison is below.
- **Valuation:** """ + (f"against a DCF computed with the realised next-year inputs (same WACC and terminal growth), the machine-learning forecast is closer than repeating last year in "
              f"{p1['ml_vs_naive']['share_closer']:.0%} of {p1['n']:,} company-years (median absolute log distance {p1['median_abs_logerr_ml']:.2f} against "
              f"{p1['median_abs_logerr_naive']:.2f}). Over five years all forecasts are far from the realised-input value (median {pf['median_abs_logerr_ml']:.2f}); "
              f"the year-by-year paths beat last year fading but not the year-1 forecast fading. "
              + ("Whether the five-year Bear-Bull value range has the intended coverage cannot be tested point in time within the sample." if not pf['bear_bull_value_coverage'].get('n') else f"The Bear-Bull range contained the realised-input five-year value {pf['bear_bull_value_coverage']['inside']:.0%} of the time.") if pf and p1 else "run run_valuation_study.py.") + f"""
- **Against analysts:** {con_txt}
- **Ranges:** Bear and Bull are scenarios built from the 20th and 80th percentile of past out-of-sample forecast errors. Judged point in time, those revenue intervals held {cov_txt} of outcomes (target 60%); five-year intervals cannot be tested within the sample. The app's Bear and Bull also shift WACC and terminal growth, so they are joint stress scenarios, not tested intervals.
- **What matters most:** """ + (f"the forecast range moves value by {un['median_forecast_range']:.0%} (median), one standard error of beta by {un['median_beta_1se']:.0%}, WACC ±1pp by {un['median_wacc_1pp']:.0%}." if un else "") + """
- **Current year:** when 10-Qs for the current fiscal year exist, year 1 is updated with them (switch in the sidebar). In tests on 2018-2025 this cut the year-1 growth error from about 13 to 4 percentage points after nine months.
- **Limits:** analysts forecast next-year revenue better than the model; financials are excluded; minorities, pensions and equity investments are taken at book value; finance leases and stock compensation are not modelled; values are as of the fiscal year end and rolled forward at the cost of equity less the dividend yield; there is no observable true value.
""")
st.divider(); st.caption(DISC)
