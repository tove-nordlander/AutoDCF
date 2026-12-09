"""From a ticker to a Company, three scenarios and a naive-baseline valuation."""
import json, datetime as dt, numpy as np, pandas as pd
from . import edgar, panel as P, model as M, dcf as D, nowcast as NC, extras as XT, consensus as CS

ERP = 0.05                 # Kroll recommended equity risk premium (paired with a normalised risk-free rate in practice)
G_TERM = 0.025             # long-run nominal growth: about 2% inflation plus a little real growth (same for every company)
PERSIST = 0.5              # share of today's excess return (ROIC - WACC) that persists on new investment

# Synthetic-rating table: interest coverage (EBIT / interest) -> credit spread. APPROXIMATE and illustrative: values are
# rounded from published large-company spread tables and are not market quotes.
SPREADS = [(8.5, "AAA", 0.0060), (6.5, "AA", 0.0080), (5.5, "A+", 0.0100), (4.25, "A", 0.0110), (3.0, "A-", 0.0125),
           (2.5, "BBB", 0.0150), (2.25, "BB+", 0.0200), (2.0, "BB", 0.0240), (1.75, "B+", 0.0300), (1.5, "B", 0.0360),
           (1.25, "B-", 0.0460), (0.8, "CCC", 0.0700), (0.65, "CC", 0.0900), (0.2, "C", 0.1200), (-1e9, "D", 0.1600)]

def synthetic_rating(ebit, interest):
    if not (pd.notna(ebit) and pd.notna(interest) and interest > 0):
        return None, "BBB", 0.0150
    cov = ebit / interest
    for lo, name, sp in SPREADS:
        if cov > lo:
            return float(cov), name, sp
    return float(cov), "D", 0.16

def ticker_map(path="data/company_tickers.json"):
    d = json.load(open(path))
    return {v["ticker"].upper(): (v["cik_str"], v["title"]) for v in d.values()}

def xs_asof(main, date):
    w = main[(main["filed"] < date) & (main["filed"] >= date - pd.Timedelta(days=365))]
    return float(w["g"].median()), float(w["margin"].median())

def market_inputs(ticker):
    """Price, beta (5y monthly vs SPY, with its standard error) and the 10-year Treasury yield from Yahoo Finance."""
    out = dict(price=np.nan, beta=1.0, beta_se=np.nan, rf=0.043, shares=np.nan, note=[])
    try:
        import yfinance as yf
        h = yf.download([ticker, "SPY"], period="5y", interval="1mo", auto_adjust=True, progress=False)["Close"].dropna()
        r = np.log(h).diff().dropna()
        if len(r) >= 36:
            x, y = r["SPY"].values, r[ticker].values
            b = np.cov(y, x)[0, 1] / x.var(ddof=1); e = y - y.mean() - b * (x - x.mean())
            out["beta"] = float(b)
            out["beta_se"] = float(np.sqrt(e.var(ddof=2) / ((len(x) - 1) * x.var(ddof=1))))
        else:
            out["note"].append("short price history: beta set to 1.0")
        out["price"] = float(yf.Ticker(ticker).fast_info["last_price"])
        try:
            out["shares"] = float(yf.Ticker(ticker).fast_info["shares"])
        except Exception:
            pass
        try:
            out["rf"] = float(yf.Ticker("^TNX").fast_info["last_price"]) / 100
        except Exception:
            out["note"].append("risk-free rate fallback 4.3%")
    except Exception:
        out["note"].append("Yahoo Finance unavailable: price missing, beta 1.0, risk-free 4.3%")
    out["beta_raw"] = float(out["beta"])
    out["beta"] = float(np.clip(0.67 * out["beta"] + 0.33, 0.6, 1.8))        # Blume adjustment towards 1
    return out

def build_paths(mode, n, g_ml, m_ml, g_last, m_last, g_term, m_lr):
    """Yearly paths for revenue growth and EBIT margin.
    ml    : direct forecasts for years 1-5; for n = 10, years 6-10 fade linearly to terminal growth / long-run margin.
    fade  : the year-1 forecast fades linearly to terminal growth / long-run margin in year n (as in AutoDCF v1).
    naive : last year's growth and margin fade linearly to the same end points."""
    k = np.arange(1, n + 1)
    if mode == "ml":
        g = np.array(g_ml[:min(n, 5)]); m = np.array(m_ml[:min(n, 5)])
        if n > 5:
            j = np.arange(6, n + 1)
            g = np.concatenate([g, g_ml[4] + (g_term - g_ml[4]) * (j - 5) / (n - 5)])
            m = np.concatenate([m, m_ml[4] + (m_lr - m_ml[4]) * (j - 5) / (n - 5)])
    else:
        g1, m1 = (g_ml[0], m_ml[0]) if mode == "fade" else (g_last, m_last)
        g = g1 + (g_term - g1) * (k - 1) / (n - 1); m = m1 + (m_lr - m1) * (k - 1) / (n - 1)
    return np.clip(g, -0.30, 0.60), np.clip(m, -0.50, 0.50)

def firm_roic(row):
    """Company return on invested capital: 5-year mean if available, else 3-year mean."""
    v = row.get("roic5"); return v if v is not None and pd.notna(v) else row.get("roic3")


def firm_reinv(row):
    """Reinvestment rate (net capex + working capital + acquisitions, / NOPAT): 5-year mean if available, else 3-year."""
    v = row.get("reinv5"); return v if v is not None and pd.notna(v) else row.get("reinv3")


def terminal_inputs(roic, wacc, g_term=G_TERM, persist=PERSIST, reinv=None):
    """Terminal value inputs (McKinsey/Koller value-driver approach).
    Growth: the same long-run nominal rate for every company (default 2.5% = about 2% inflation + a little real growth),
    because no company can outgrow the economy forever and company-specific history (acquisitions, buy-backs, one-off
    working-capital swings) is too noisy to set a perpetual rate. run_study_terminal.py tests this empirically.
    Company-specific: the return on new invested capital, RONIC = WACC + persist x (own ROIC - WACC), between WACC and 30%,
    which decides how much of terminal profit must be reinvested to grow (g / RONIC).
    g_own = own reinvestment rate x RONIC is the growth the company's recent investment would support; it is returned as a
    diagnostic only (the app warns when it is far below g_term)."""
    r = float(np.clip(roic, wacc, 0.40)) if roic is not None and pd.notna(roic) else wacc
    ronic = float(np.clip(wacc + persist * (r - wacc), wacc, 0.30))
    g_own = float(np.clip(reinv, -1, 1) * ronic) if reinv is not None and pd.notna(reinv) else float("nan")
    return float(g_term), ronic, g_own


def cum_to_growth_shifts(q_cum, g_path):
    """Cumulative log-revenue error quantiles (horizons 1..5) -> yearly growth shifts around the Base path:
    year h grows by (1+g_h) x exp(Q_h - Q_{h-1}) - 1 instead of g_h."""
    out = []
    for side in (0, 1):
        prev, col = 0.0, []
        for h, q in enumerate(q_cum):
            col.append((1 + g_path[h]) * (np.exp(q[side] - prev) - 1)); prev = q[side]
        out.append(col)
    return list(zip(out[0], out[1]))

def live_extras(row, cik, ticker):
    """Same variables as data/extras.csv for one live company; anything that cannot be fetched stays missing (XGBoost handles it)."""
    cols = XT.FEATS_Q + XT.FEATS_MKT + XT.FEATS_MACRO
    out = pd.DataFrame(np.nan, index=row.index, columns=cols)
    try:
        out.update(XT.quarterly_features(row))
    except Exception:
        pass
    try:                                                    # rates, curve, VIX and S&P 500 at the filing date (saved data/macro.csv)
        out.update(XT.macro_features(row, XT.fetch_macro()))
    except Exception:
        pass
    try:
        h = XT._hist(ticker)
        if h is not None:
            h = h.reset_index(); h.columns = ["date", "close", "split"]; h["ticker"] = ticker
            out.update(XT.market_features(row, h, {int(cik): ticker}))
    except Exception:
        pass
    return out.astype(float)

def build(ticker, main, models, quant, mkt=None, today=None, n=5, mode="ml", mid_year=False, g_term=G_TERM, erp=ERP,
          persist=PERSIST, use_nowcast=True, use_consensus=True, cons=None):
    ticker = ticker.upper(); tm = ticker_map()
    if ticker not in tm: raise ValueError(f"{ticker} not found in the SEC ticker list")
    cik, title = tm[ticker]
    raw = edgar.fetch_company(cik)
    if raw is None or raw.empty: raise ValueError("No annual XBRL data found on EDGAR for this company")
    if "sic" in raw and raw["sic"].between(6000, 6799).any():
        raise ValueError("Financial company (bank, insurer or REIT): a free-cash-flow-to-firm DCF does not describe it")
    sp = P.build_panel(raw)
    if sp.empty: raise ValueError("Not enough annual data (needs revenue above $100m and consecutive years)")
    row = sp.tail(1).copy()
    xg, xm = xs_asof(main, row["filed"].iloc[0])
    row["xs_g"], row["xs_margin"] = xg, xm
    row = row.join(live_extras(row, cik, ticker))                          # latest-quarter and market variables at the 10-K filing date
    r = row.iloc[0]
    if pd.isna(r["g"]) or pd.isna(r["margin"]):
        raise ValueError("Latest 10-K lacks revenue growth or operating income (EBIT) data")
    if pd.isna(r["g_l1"]): row["g_l1"] = r["g"]
    g_ml, m_ml = M.predict(models, row)
    g_ml = [float(np.clip(x, -0.30, 0.60)) for x in g_ml]; m_ml = [float(np.clip(x, -0.50, 0.50)) for x in m_ml]
    today = pd.Timestamp(today or dt.date.today())
    # nowcast: if 10-Qs for the current fiscal year were filed after the last 10-K, year 1 = known months + rest of year
    nc = None
    if use_nowcast:
        try:
            nc = NC.nowcast(NC.fetch_ytd(cik, max_age_days=3), r["end"], r["revenue"], r["ebit"], asof=today)
        except Exception:
            nc = None
        if nc is not None and nc["filed"] > r["filed"]:
            nc["g_model"], nc["m_model"] = g_ml[0], m_ml[0]
            g1, m1, rule = NC.combine(nc, g_ml[0], m_ml[0], float(np.clip(r["margin"], -0.5, 0.5)), NC.load_spec())
            nc["rule"] = rule
            g_ml[0] = float(np.clip(g1, -0.30, 0.60)); m_ml[0] = float(np.clip(m1, -0.50, 0.50))
        else:
            nc = None
    # analyst consensus (today, Yahoo): revenue growth for years 1-2 when it exists; the model's growth from year 3
    g_path = list(g_ml); cs = None
    if use_consensus:
        cs = cons if cons is not None else CS.live(ticker, float(r["revenue"]))
        if cs:
            g_path[0] = float(np.clip(cs["g1"], -0.30, 0.60)); g_path[1] = float(np.clip(cs["g2"], -0.30, 0.60))
    m_hist = [x for x in (r["margin"], r["margin_l1"], r["margin_l2"]) if pd.notna(x)]
    m_lr = float(np.clip(np.mean(m_hist), -0.2, 0.5))
    cyclical = bool(len(m_hist) >= 3 and (max(m_hist) - min(m_hist)) > max(0.03, 0.5 * abs(np.mean(m_hist))))
    mkt = mkt or market_inputs(ticker)
    tax = float(np.clip(r["tax"] / r["pretax"], 0.10, 0.30)) if pd.notna(r["tax"]) and pd.notna(r["pretax"]) and r["pretax"] > 0 else 0.21
    debt = float(np.nan_to_num(r["debt_lt"]) + np.nan_to_num(r["debt_st"])); cash = float(np.nan_to_num(r["cash"]))
    shares = float(r["shares"]) if pd.notna(r["shares"]) else mkt["shares"]
    cov, rating, spread = synthetic_rating(r["ebit"], r["interest"])
    kd = mkt["rf"] + spread
    ke = mkt["rf"] + mkt["beta"] * erp
    E = mkt["price"] * shares if pd.notna(mkt["price"]) and pd.notna(shares) else np.nan
    wd = float(np.clip(debt / (debt + E), 0, 0.6)) if pd.notna(E) else 0.2
    wacc = float((1 - wd) * ke + wd * kd * (1 - tax))
    g_term, ronic, g_own = terminal_inputs(firm_roic(r), wacc, g_term, persist, firm_reinv(r))
    fye = r["end"]
    pen = float(np.nan_to_num(r["pension_def"]))                            # underfunded status (or pension liability) = deficit
    c = D.Company(name=str(r["name"]), ticker=ticker, fy_end=str(fye.date()), revenue0=float(r["revenue"]),
                  growth0=float(r["g"]), margin0=float(r["margin"]), tax=tax,
                  da_rev=float(np.clip(r["da_rev"], 0, 0.3)) if pd.notna(r["da_rev"]) else 0.03,
                  capex_rev=float(np.clip(r["capex_rev"], 0, 0.3)) if pd.notna(r["capex_rev"]) else 0.04,
                  nwc_rev=float(np.clip(r["onwc_rev"], -0.15, 0.3)) if pd.notna(r["onwc_rev"]) else 0.0,
                  debt=debt, cash=cash, shares=shares, minority=float(max(np.nan_to_num(r["minority"]), 0)),
                  equity_inv=float(max(np.nan_to_num(r["equity_inv"]), 0)), pension=pen, price=mkt["price"], ke=ke,
                  years_since_fye=float((today - fye).days / 365.25),
                  div_yield=float(np.clip(abs(r["dividends"]) / E, 0, 0.10)) if pd.notna(E) and E > 0 and pd.notna(r.get("dividends")) else 0.0,
                  source=f"SEC EDGAR 10-K filed {r['filed'].date()}, accession {r['accn']}, CIK {cik:010d}")
    g_last = float(np.clip(r["g"], -0.30, 0.60)); m_last = float(np.clip(r["margin"], -0.50, 0.50))
    qg, qm = M.pick_quantiles(quant, "growth", row.iloc[0]), M.pick_quantiles(quant, "margin", row.iloc[0])
    mscale = max(abs(float(r["margin"])), 0.03)
    qm = [(a * mscale, b * mscale) for a, b in qm]                       # relative margin quantiles -> percentage points
    cq = CS.load_quantiles() if cs else None
    if cq:                                                                # consensus path: its measured (narrower) error range
        qg = [(a * c_["q20"] / m_["q20"], b * c_["q80"] / m_["q80"]) for (a, b), c_, m_ in zip(qg, cq["growth"], cq["ml_same_rows"])]
    if nc is not None:                                                    # months already reported: less year-1 uncertainty
        qq = nc["rule"].get("q20_80")
        cons_g1 = cs is not None and mode in ("ml", "fade")               # consensus, not the nowcast, supplies year-1 growth
        if qq:                                                            # measured errors of the nowcast (run_study_nowcast.py)
            if not cons_g1: qg = [tuple(np.log1p(qq["g"]))] + list(qg[1:])
            qm = [tuple(qq["m"])] + list(qm[1:])
        else:
            f = (12 - nc["months"]) / 12
            if not cons_g1: qg = [(qg[0][0] * f, qg[0][1] * f)] + list(qg[1:])
            qm = [(qm[0][0] * f, qm[0][1] * f)] + list(qm[1:])
    paths = {md: build_paths(md, n, g_path, m_ml, g_last, m_last, g_term, m_lr) for md in ("ml", "fade", "naive")}
    def mk(md, name):
        g, m = paths[md]
        return D.Scenario(name, list(g), list(m), g_term, wacc, ronic, mid_year)
    base0 = mk(mode, "Base")
    qg_cum = qg
    qg = cum_to_growth_shifts(qg_cum, base0.g)
    scen = D.make_scenarios(base0, qg, qm)
    naive = mk("naive", "Baseline (last year repeated)")
    alt = {md: mk(md, md) for md in ("ml", "fade")}
    meta = dict(g_ml=g_ml, m_ml=m_ml, last_growth=c.growth0, last_margin=c.margin0, m_lr=m_lr, wacc=wacc, ke=ke, kd=kd,
                wd=wd, beta=mkt["beta"], beta_raw=mkt.get("beta_raw", mkt["beta"]), beta_se=mkt.get("beta_se", np.nan), rf=mkt["rf"], erp=erp, rating=rating,
                coverage=cov, spread=spread, notes=mkt["note"], cik=cik, title=title, qg=qg, qm=qm, xs_g=xg, xs_margin=xm,
                g_term=g_term, g_own=g_own, ronic=ronic, roic_firm=float(firm_roic(r)) if pd.notna(firm_roic(r)) else None,
                reinv_firm=float(firm_reinv(r)) if pd.notna(firm_reinv(r)) else None,
                acq_share=float(np.nansum([abs(x) for x in sp.tail(5)["acquisitions"]]) / max(np.nansum([abs(x) for x in sp.tail(5)["capex"]]), 1.0))
                          if "acquisitions" in sp else 0.0, cyclical=cyclical, mode=mode, n=n,
                ni0=float(r['net_income']) if pd.notna(r['net_income']) else None, ebitda0=float(r['ebit'] + np.nan_to_num(r['da'])), alt=alt, sic=int(r["sic"]) if pd.notna(r["sic"]) else None, ebit0=float(r["ebit"]),
                interest0=float(r["interest"]) if pd.notna(r["interest"]) else None, nowcast=nc, consensus=cs, g_path=g_path)
    return c, scen, naive, meta


def peer_prices(tickers):
    """Latest close for a list of tickers (one Yahoo call) and the 1-year high/low of `tickers[0]` if requested separately."""
    try:
        import yfinance as yf
        h = yf.download(list(tickers), period="5d", interval="1d", auto_adjust=True, progress=False)["Close"]
        if isinstance(h, pd.Series): h = h.to_frame(list(tickers)[0])
        return {t: float(h[t].dropna().iloc[-1]) for t in h.columns if h[t].notna().any()}
    except Exception:
        return {}

def range_52w(ticker):
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="1y")["Close"].dropna()
        return (float(h.min()), float(h.max())) if len(h) > 100 else None
    except Exception:
        return None

def ticker_by_cik(path="data/company_tickers.json"):
    d = json.load(open(path)); out = {}
    for v in d.values(): out.setdefault(int(v["cik_str"]), v["ticker"].upper())
    return out


# ---------------------------------------------------------------- helpers shared by the valuation study and the backtest
def company_from_row(row):
    """Company inputs from one panel row with study defaults (no market data needed)."""
    tax = float(np.clip(row.tax / row.pretax, .1, .3)) if pd.notna(row.pretax) and row.pretax > 0 and pd.notna(row.tax) else .21
    z = lambda x: float(np.nan_to_num(x))
    return D.Company(str(row["name"]), "", str(pd.Timestamp(row.end).date()), row.revenue, row.g, row.margin, tax,
                     float(np.clip(z(row.da_rev), 0, .3)), float(np.clip(z(row.capex_rev), 0, .3)), float(np.clip(z(row.onwc_rev), -.15, .3)),
                     z(row.debt_lt) + z(row.debt_st), z(row.cash), float(row.shares) if row.shares > 0 else 1.0,
                     minority=max(z(row.minority), 0), equity_inv=max(z(row.equity_inv), 0), pension=z(row.pension_def))


def study_scenario(g, m, gt, ronic, w=0.08):
    """Scenario with common study assumptions (mid-year discounting, paths clipped as in the app)."""
    return D.Scenario("x", list(np.clip(g, -.3, .6)), list(np.clip(m, -.5, .5)), gt, w, max(ronic, w), True)
