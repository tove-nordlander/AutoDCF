"""Build the company-year panel (features known at the 10-K filing date, targets known one year later)."""
import glob
import numpy as np, pandas as pd

def load_raw(path="data/parsed/*.csv", sample="random"):
    """sample: 'random' (the study sample), 'largest_today' (survivor-biased comparison sample) or None (every parsed file)."""
    import os
    keep = set(pd.read_csv(f"data/sample_{sample}.csv")["cik"].astype(int)) if sample else None
    parts = []
    for f in glob.glob(path):
        if keep is not None and int(os.path.basename(f)[:-4]) not in keep: continue
        if os.path.getsize(f) <= 5: continue
        try:
            d = pd.read_csv(f, parse_dates=["filed", "end"])
            if len(d): parts.append(d)
        except Exception:
            pass
    return pd.concat(parts, ignore_index=True)

def sic_group(sic):
    """Two-digit SIC industry (treated as a category, not a number, in forecast.prep)."""
    return sic // 100 if pd.notna(sic) else np.nan

def build_panel(raw, min_rev=1e8):
    r = raw.copy()
    lag = (r["filed"] - r["end"]).dt.days
    for c in ("minority", "equity_inv", "pension", "pension_liab", "total_equity", "cur_assets_prev", "cur_liab_prev",
              "debt_lt", "debt_cur", "ltd_cur", "st_borrow", "debt_lt_total", "sti", "cash_sti", "shares_out", "shares_basic",
              "dividends", "tickers", "acquisitions"):
        if c not in r: r[c] = np.nan
    # non-current debt: the non-current tag if reported, else total long-term debt LESS its current maturities
    # (LongTermDebt includes the current part, which is also in debt_st: counting both would double-count it)
    r["debt_lt"] = np.where(r["debt_lt"].notna(), r["debt_lt"],
                            np.where(r["debt_lt_total"].notna(), (r["debt_lt_total"] - r["ltd_cur"].fillna(0)).clip(lower=0), np.nan))
    # cash-like assets: cash and equivalents plus short-term investments (or the combined tag when cash is missing)
    r["cash_only"] = r["cash"]
    r["cash"] = np.where(r["cash"].notna(), r["cash"] + r["sti"].fillna(0), r["cash_sti"])
    # shares at the balance-sheet date x diluted/basic ratio (weighted averages lag buy-backs); weighted diluted as fallback
    r["shares_wavg"] = r["shares"]
    ratio = (r["shares"] / r["shares_basic"]).clip(1.0, 1.15).fillna(1.0)
    pe = r["shares_out"] * ratio
    ok = r["shares_out"].gt(0) & (r["shares"].isna() | ((pe / r["shares"]).between(0.5, 2.0)))
    r["shares"] = np.where(ok, pe, r["shares"])
    r["listed_today"] = r["tickers"].fillna("").astype(str).str.len() > 0
    # current debt: the broad "DebtCurrent" tag if present, else current maturities of long-term debt plus short-term borrowings
    both_missing = r["ltd_cur"].isna() & r["st_borrow"].isna()
    r["debt_st"] = np.where(r["debt_cur"].notna(), r["debt_cur"], np.where(both_missing, np.nan, r["ltd_cur"].fillna(0) + r["st_borrow"].fillna(0)))
    r["pension_def"] = np.where(r["pension"].notna(), (-r["pension"]).clip(lower=0), r["pension_liab"].clip(lower=0))
    r = r[lag.between(20, 200)]                            # drop XBRL rows with a wrong period-end date
    r = r[(r.revenue > min_rev) & (r.revenue_prev > 0)]
    r = r[~r.sic.between(6000, 6799)]                      # banks, insurers, REITs: FCFF-DCF is not appropriate
    r = r.sort_values(["cik", "end"]).reset_index(drop=True)
    # keep only runs of consecutive fiscal years (about 365 days apart)
    gap = r.groupby("cik")["end"].diff().dt.days
    r["consec"] = gap.between(350, 380)
    r["g"] = r.revenue / r.revenue_prev - 1
    r["margin"] = r.ebit / r.revenue
    r["margin_prev"] = r.ebit_prev / r.revenue_prev
    r["capex_rev"] = r.capex.abs() / r.revenue
    r["da_rev"] = r.da / r.revenue
    r["cfo_rev"] = r.cfo / r.revenue
    r["nwc_rev"] = (r.cur_assets - r.cur_liab) / r.revenue          # ML feature (liquidity); the DCF uses operating NWC below
    # operating working capital for the DCF: current assets less cash and short-term investments, less current liabilities
    # other than debt. Cash is added separately in the equity bridge and current debt subtracted, so the broad definition
    # would count both twice.
    for c in ("cash_prev", "sti_prev", "cash_sti_prev", "debt_cur_prev", "ltd_cur_prev", "st_borrow_prev", "cur_assets_prev", "cur_liab_prev"):
        if c not in r: r[c] = np.nan
    cash_prev = np.where(r["cash_prev"].notna(), r["cash_prev"] + r["sti_prev"].fillna(0), r["cash_sti_prev"])
    debt_st_prev = np.where(r["debt_cur_prev"].notna(), r["debt_cur_prev"], r["ltd_cur_prev"].fillna(0) + r["st_borrow_prev"].fillna(0))
    onwc = (r.cur_assets - r.cash.fillna(0)) - (r.cur_liab - r.debt_st.fillna(0))
    onwc_prev = (r.cur_assets_prev - pd.Series(cash_prev, index=r.index).fillna(0)) - (r.cur_liab_prev - pd.Series(debt_st_prev, index=r.index).fillna(0))
    r["onwc_rev"] = onwc / r.revenue
    r["debt_assets"] = (r.debt_lt.fillna(0) + r.debt_st.fillna(0)) / r.assets
    r["cash_assets"] = r.cash / r.assets
    r["turnover"] = r.revenue / r.assets
    r["roa"] = r.net_income / r.assets
    r["ic"] = r.total_equity.fillna(r.equity + r.minority.fillna(0)) + r.debt_lt.fillna(0) + r.debt_st.fillna(0) - r.cash.fillna(0)
    nopat = r.ebit * 0.79                                                     # fixed 21% tax so that ROIC is comparable over time
    r["roic"] = np.where(r.ic > 0.05 * r.revenue, nopat / r.ic, np.nan)
    r["roic"] = r["roic"].clip(-0.5, 1.0)
    # reinvestment = net capex + change in working capital + acquisitions (growth that is bought rather than built)
    r["reinv"] = np.where(nopat > 0, ((r.capex.abs() - r.da.fillna(0)) + (onwc - onwc_prev).fillna(0)
                                      + r.acquisitions.abs().fillna(0)) / nopat, np.nan)
    r["reinv"] = r["reinv"].clip(-1, 2)
    r["ln_rev"] = np.log(r.revenue)
    r["ln_assets"] = np.log(r.assets)
    r["sic_grp"] = r.sic.apply(sic_group)
    g = r.groupby("cik")
    ok1 = r["consec"]                                                   # previous filing is the previous fiscal year
    ok2 = r["consec"] & g["consec"].shift(1).fillna(False).astype(bool)  # and the one before that too
    r["g_l1"] = np.where(ok1, g["g"].shift(1), np.nan)
    r["g_l2"] = np.where(ok2, g["g"].shift(2), np.nan)
    r["margin_l1"] = np.where(ok1, g["margin"].shift(1), np.nan)
    r["margin_l1"] = r["margin_l1"].fillna(r["margin_prev"])            # same-filing prior year as fallback
    r["margin_l2"] = np.where(ok2, g["margin"].shift(2), np.nan)
    oks = [np.ones(len(r), bool), ok1.values, ok2.values]                # lag k is usable if the last k gaps are one year each
    for k in (3, 4):
        oks.append(oks[-1] & g["consec"].shift(k - 1).fillna(False).astype(bool).values)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        for c in ("roic", "reinv"):                                     # 3- and 5-year means over consecutive fiscal years
            lags = [np.where(oks[k], g[c].shift(k), np.nan) if k else r[c].values for k in range(5)]
            r[c + "3"] = np.nanmean(np.vstack(lags[:3]), axis=0)
            r[c + "5"] = np.nanmean(np.vstack(lags), axis=0)
    # targets: next filing's growth and margin, only if the next filing is the next fiscal year
    nxt_ok = g["end"].shift(-1).sub(r["end"]).dt.days.between(350, 380)
    r["y_g"] = np.where(nxt_ok, g["g"].shift(-1), np.nan)
    r["y_margin"] = np.where(nxt_ok, g["margin"].shift(-1), np.nan)
    r["y_filed"] = np.where(nxt_ok, g["filed"].shift(-1), pd.NaT)
    r["y_filed"] = pd.to_datetime(r["y_filed"])
    # multi-horizon targets: revenue growth and EBIT margin h fiscal years ahead (h = 1..5), plus when that 10-K was filed
    for h in range(1, 6):
        ok_h = g["end"].shift(-h).sub(r["end"]).dt.days.between(350 * h, 380 * h)
        r[f"yg{h}"] = np.where(ok_h, g["g"].shift(-h), np.nan)
        r[f"ym{h}"] = np.where(ok_h, g["margin"].shift(-h), np.nan)
        r[f"yf{h}"] = pd.to_datetime(np.where(ok_h, g["filed"].shift(-h), pd.NaT))
    r["year"] = r.end.dt.year
    # point-in-time cross-section: median growth/margin of all filings made in the 365 days BEFORE this filing
    f = r["filed"].values.astype("datetime64[D]").astype(np.int64)
    order = np.argsort(f); fs = f[order]; gs = r["g"].values[order]; ms = r["margin"].values[order]
    xs_g = np.full(len(r), np.nan); xs_m = np.full(len(r), np.nan)
    for i, d in enumerate(f):
        lo, hi = np.searchsorted(fs, d - 365, "left"), np.searchsorted(fs, d, "left")
        if hi - lo >= 30:
            xs_g[i] = np.nanmedian(gs[lo:hi]); xs_m[i] = np.nanmedian(ms[lo:hi])
    r["xs_g"], r["xs_margin"] = xs_g, xs_m
    return r.sort_values(["cik", "end"]).reset_index(drop=True)


# Portable storage (CSV instead of pickle, so files open with any pandas version)
def save_panel(df, path="data/panel.csv"):
    df.to_csv(path, index=True)

def load_panel(path="data/panel.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=["filed", "end", "y_filed"] + [f"yf{h}" for h in range(1, 6)])

def save_res(res, tgt):
    res.to_csv(f"data/res_{tgt}.csv", index=True)

def load_res(tgt):
    return pd.read_csv(f"data/res_{tgt}.csv", index_col=0)


def load_panel_ext(path="data/panel.csv", extras="data/extras.csv"):
    """Panel plus the quarterly and market features (data/extras.csv, built by build_extras.py)."""
    import os
    d = load_panel(path)
    if not os.path.exists(extras): return d
    ex = pd.read_csv(extras, index_col=0)
    if "_cik" in ex:                                                  # the feature file must belong to this panel
        ok = ex.index.equals(d.index) and (ex["_cik"].values == d["cik"].values).all() and \
             (pd.to_datetime(ex["_end"]).values == pd.to_datetime(d["end"]).values).all()
        if not ok:
            raise ValueError("data/extras.csv does not match data/panel.csv: run build_extras.py after run_study.py")
        ex = ex.drop(columns=["_cik", "_end"])
    return d.join(ex)


def load_peer_pool(path="data/peer_pool.csv"):
    """Listed companies used as PEERS for relative valuation (not part of the study): every company with parsed filings
    that still has a ticker, i.e. today's 700 largest plus the listed companies of the random sample. Built once and cached."""
    import os
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=["filed", "end"])
    p = build_panel(load_raw(sample=None))
    p = p[p["listed_today"].astype(bool)].reset_index(drop=True)
    p.to_csv(path); return p
