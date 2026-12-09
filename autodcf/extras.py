"""Extra point-in-time features for the multi-horizon models.

quarterly: latest-quarter information from the 10-Q filings that came BEFORE the 10-K (Q4 = fiscal year minus 9-month year-to-date)
market:    price-based variables at the day before the 10-K filing (12-month return, volatility, EV/sales, ...)
macro:     10-year yield, yield-curve slope, VIX and S&P 500 return at the same date
Every number uses only information that was public the day before the 10-K was filed."""
import os, time, json
import numpy as np, pandas as pd
from . import edgar

QTAGS = {"revenue": edgar.CONCEPTS["revenue"], "ebit": edgar.CONCEPTS["ebit"]}
QDIR = "data/quarterly"

def parse_quarterly(facts):
    """Duration facts of 10-Q filings: 9-month year-to-date values (and the prior-year comparative in the same filing)."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, tags in QTAGS.items():
        for pri, tag in enumerate(tags):
            for e in (gaap.get(tag, {}).get("units", {}).get("USD") or []):
                if e.get("form") != "10-Q" or "start" not in e: continue
                days = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days
                if 255 <= days <= 290:
                    rows.append((concept, pri, e["accn"], e["filed"], e["start"], e["end"], e["val"]))
    if not rows: return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["concept", "pri", "accn", "filed", "start", "end", "val"])
    return d.sort_values("pri").drop_duplicates(["concept", "accn", "end"])

def fetch_quarterly(cik):
    path = f"{QDIR}/{cik}.csv"
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["filed", "end", "start"]) if os.path.getsize(path) > 5 else None
    facts = edgar._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    time.sleep(0.12)
    d = parse_quarterly(facts) if facts else pd.DataFrame()
    if d.empty:
        open(path, "w").write(""); return None
    d.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["filed", "end", "start"])

def _ytd(q, concept, fye, filed):
    """9-month YTD (current, prior year) from the latest 10-Q filed before `filed` whose period ends 70-110 days before the fiscal year end."""
    s = q[(q.concept == concept) & (q.filed < filed) & (q.end >= fye - pd.Timedelta(days=110)) & (q.end <= fye - pd.Timedelta(days=70))]
    if s.empty: return np.nan, np.nan
    acc = s.sort_values("filed").iloc[-1]["accn"]
    s = q[(q.concept == concept) & (q.accn == acc)]
    cur = s[s.end == s.end.max()]
    if cur.empty: return np.nan, np.nan
    e9 = cur.iloc[0]["end"]
    prev = s[(s.end >= e9 - pd.Timedelta(days=380)) & (s.end <= e9 - pd.Timedelta(days=350))]
    return float(cur.iloc[0]["val"]), (float(prev.iloc[0]["val"]) if len(prev) else np.nan)

def quarterly_features(panel):
    rows = []
    cache = {}
    for idx, r in panel.iterrows():
        cik = int(r["cik"])
        if cik not in cache: cache[cik] = fetch_quarterly(cik)
        q = cache[cik]
        out = dict(idx=idx, q4_g=np.nan, ytd_g=np.nan, q4_margin=np.nan, q4_dm=np.nan, ytd_dm=np.nan)
        if q is not None and len(q):
            rc, rp = _ytd(q, "revenue", r["end"], r["filed"])
            ec, ep = _ytd(q, "ebit", r["end"], r["filed"])
            if np.isfinite(rc) and np.isfinite(rp) and rp > 0 and 0.5 <= rc / r["revenue"] <= 0.95:
                q4c = r["revenue"] - rc; q4p = r["revenue_prev"] - rp
                out["ytd_g"] = rc / rp - 1
                if q4c > 0 and q4p > 0 and 0.5 <= rp / r["revenue_prev"] <= 0.95:
                    out["q4_g"] = q4c / q4p - 1
                    if np.isfinite(ec) and np.isfinite(ep) and pd.notna(r["ebit"]) and pd.notna(r["ebit_prev"]):
                        m4c = (r["ebit"] - ec) / q4c; m4p = (r["ebit_prev"] - ep) / q4p
                        out["q4_margin"] = m4c; out["q4_dm"] = m4c - m4p
                if np.isfinite(ec) and np.isfinite(ep): out["ytd_dm"] = ec / rc - ep / rp
        rows.append(out)
    d = pd.DataFrame(rows).set_index("idx")
    d["q4_g"] = d["q4_g"].clip(-0.6, 1.5); d["ytd_g"] = d["ytd_g"].clip(-0.6, 1.5)
    d["q4_margin"] = d["q4_margin"].clip(-1, 0.8); d["q4_dm"] = d["q4_dm"].clip(-0.5, 0.5); d["ytd_dm"] = d["ytd_dm"].clip(-0.5, 0.5)
    return d

# ---------------------------------------------------------------- market and macro
def _hist(ticker):
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="max", auto_adjust=False)
    if h is None or h.empty: return None
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    return h[["Close", "Stock Splits"]]

def fetch_prices(tickers, path="data/prices.csv.gz", download=False):
    """Daily close (split-adjusted by Yahoo) and split ratios, saved so that the study can be rerun offline.
    With the saved file present the study runs offline (download=False); download=True also fetches missing tickers."""
    old = None
    if os.path.exists(path):
        old = pd.read_csv(path, parse_dates=["date"]); old["split"] = old["split"].fillna(0.0)
        if not download: return old
        tickers = [t for t in tickers if t not in set(old["ticker"])]          # download only what is missing
        if not tickers: return old
    parts = [old] if old is not None else []
    for t in tickers:
        try:
            h = _hist(t)
        except Exception:
            h = None
        if h is not None:
            h = h.reset_index(); h.columns = ["date", "close", "split"]; h["ticker"] = t; parts.append(h)
        time.sleep(0.2)
    d = pd.concat(parts, ignore_index=True); d.to_csv(path, index=False)
    d["split"] = d["split"].fillna(0.0); return d

def fetch_macro(path="data/macro.csv"):
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    cols = {}
    for name, sym in (("y10", "^TNX"), ("y3m", "^IRX"), ("vix", "^VIX"), ("spx", "^GSPC")):
        h = _hist(sym)
        cols[name] = h["Close"]
    d = pd.DataFrame(cols).sort_index().ffill(); d.to_csv(path); return d

def market_features(panel, prices, tmap):
    """tmap: cik -> ticker. Prices are those of the last trading day BEFORE the filing date."""
    out = pd.DataFrame(index=panel.index, columns=["ret12", "ret1", "vol12", "from_high", "ev_sales", "ev_ebit", "earn_yield", "fcf_yield", "ln_mcap"], dtype=float)
    g = {t: x.sort_values("date").reset_index(drop=True) for t, x in prices.groupby("ticker")}
    for idx, r in panel.iterrows():
        t = tmap.get(int(r["cik"]))
        if t not in g: continue
        h = g[t]; dates = h["date"].values
        i = np.searchsorted(dates, np.datetime64(r["filed"]), side="left") - 1      # last trading day strictly before filing
        if i < 260 or (np.datetime64(r["filed"]) - dates[i]) / np.timedelta64(1, "D") > 7: continue
        p0 = h["close"].iloc[i]; win = h["close"].iloc[i - 252:i + 1]
        lr = np.log(win).diff().dropna()
        out.at[idx, "ret12"] = p0 / h["close"].iloc[i - 252] - 1
        out.at[idx, "ret1"] = p0 / h["close"].iloc[i - 21] - 1
        out.at[idx, "vol12"] = lr.std() * np.sqrt(252)
        out.at[idx, "from_high"] = p0 / win.max() - 1
        split_after = h["split"].iloc[i + 1:]; split_after = split_after[split_after > 0]
        raw = p0 * float(np.prod(split_after)) if len(split_after) else p0            # price as quoted on that day (Yahoo adjusts for later splits)
        sh = r.get("shares")
        if pd.notna(sh) and sh > 0:
            mcap = raw * sh
            ev = mcap + (0 if pd.isna(r["debt_lt"]) else r["debt_lt"]) + (0 if pd.isna(r["debt_st"]) else r["debt_st"]) - (0 if pd.isna(r["cash"]) else r["cash"])
            out.at[idx, "ln_mcap"] = np.log(mcap)
            out.at[idx, "ev_sales"] = ev / r["revenue"]
            if r["ebit"] > 0: out.at[idx, "ev_ebit"] = ev / r["ebit"]
            out.at[idx, "earn_yield"] = r["net_income"] / mcap
            out.at[idx, "fcf_yield"] = (r["cfo"] - abs(r["capex"])) / mcap if pd.notna(r["cfo"]) and pd.notna(r["capex"]) else np.nan
    out["ev_sales"] = out["ev_sales"].clip(0, 30); out["ev_ebit"] = out["ev_ebit"].clip(0, 100)
    out["earn_yield"] = out["earn_yield"].clip(-0.5, 0.5); out["fcf_yield"] = out["fcf_yield"].clip(-0.5, 0.5)
    return out

def macro_features(panel, macro):
    out = pd.DataFrame(index=panel.index, columns=["y10", "slope", "vix", "spx_ret12"], dtype=float)
    dates = macro.index.values
    for idx, f in panel["filed"].items():
        i = np.searchsorted(dates, np.datetime64(f), side="left") - 1
        if i < 260: continue
        m = macro.iloc[i]
        out.at[idx, "y10"] = m["y10"] / 100; out.at[idx, "slope"] = (m["y10"] - m["y3m"]) / 100
        out.at[idx, "vix"] = m["vix"]; out.at[idx, "spx_ret12"] = m["spx"] / macro["spx"].iloc[i - 252] - 1
    return out

FEATS_Q = ["q4_g", "ytd_g", "q4_margin", "q4_dm", "ytd_dm"]
FEATS_MKT = ["ret12", "ret1", "vol12", "from_high", "ev_sales", "ev_ebit", "earn_yield", "fcf_yield", "ln_mcap"]
FEATS_MACRO = ["y10", "slope", "vix", "spx_ret12"]
