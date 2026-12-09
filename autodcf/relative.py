"""Relative valuation with listed peers, football field data and a small rule-based method selector."""
import numpy as np, pandas as pd

MULT_LIMITS = {"ev_ebitda": (0, 60), "ev_ebit": (0, 80), "pe": (0, 100)}
LABEL = {"ev_ebitda": "EV/EBITDA", "ev_ebit": "EV/EBIT", "pe": "P/E"}


def latest_rows(main):
    return main.sort_values("end").groupby("cik").tail(1)


def select_peers(main, cik, sic, revenue, end, k=8, max_age_days=600):
    """Peers = other companies in the panel with the same 3-digit SIC code, widening to the 2-digit group when fewer than
    5 are found; the k closest in revenue (log distance). Only recent filings count."""
    last = latest_rows(main)
    pool = last[(last.cik != cik) & ((pd.Timestamp(end) - last["end"]).abs().dt.days <= max_age_days) & (last.shares > 0)]
    if sic is None or not np.isfinite(sic):
        return pool.iloc[0:0], "no SIC code"
    for digits, name in ((10, "3-digit SIC"), (100, "2-digit SIC")):
        grp = pool[(pool.sic // digits) == (int(sic) // digits)]
        if len(grp) >= 5 or digits == 100:
            grp = grp.assign(_d=(np.log(grp.revenue) - np.log(revenue)).abs()).sort_values("_d").head(k)
            return grp.drop(columns="_d"), name
    return pool.iloc[0:0], "none"


def peer_multiples(peers, prices, tickers):
    """peers: panel rows; prices: {ticker: price}; tickers: {cik: ticker}. Returns one row per peer with positive,
    plausible multiples (EV includes minorities, after-tax pension deficit, less equity investments and cash)."""
    rows = []
    for _, r in peers.iterrows():
        tk = tickers.get(int(r["cik"])); px = prices.get(tk) if tk else None
        if px is None or not np.isfinite(px) or px <= 0:
            continue
        mcap = px * r["shares"]
        claims = (np.nan_to_num(r["debt_lt"]) + np.nan_to_num(r["debt_st"]) + max(np.nan_to_num(r["minority"]), 0)
                  + np.nan_to_num(r["pension_def"]) * 0.79 - max(np.nan_to_num(r["equity_inv"]), 0) - np.nan_to_num(r["cash"]))
        ev = mcap + claims
        ebitda = r["ebit"] + np.nan_to_num(r["da"]); ebit = r["ebit"]; ni = r["net_income"]
        m = dict(ticker=tk, name=r["name"], mcap=mcap, ev=ev,
                 ev_ebitda=ev / ebitda if ebitda > 0 else np.nan, ev_ebit=ev / ebit if ebit > 0 else np.nan,
                 pe=mcap / ni if pd.notna(ni) and ni > 0 else np.nan)
        for k, (lo, hi) in MULT_LIMITS.items():
            if not (lo < m[k] < hi): m[k] = np.nan
        rows.append(m)
    return pd.DataFrame(rows)


def multiple_ranges(df):
    """Median and quartiles of each multiple (needs at least 3 peers with a value)."""
    out = {}
    for k in MULT_LIMITS:
        x = df[k].dropna() if k in df else pd.Series(dtype=float)
        if len(x) >= 3:
            out[k] = dict(q25=float(x.quantile(.25)), med=float(x.median()), q75=float(x.quantile(.75)), n=int(len(x)))
    return out


def implied_per_share(c, ebitda0, ebit0, ni0, ranges):
    """Value per share implied by applying peer multiples to the company's last-year metrics."""
    claims = c.debt + c.minority + c.pension * (1 - c.tax) - c.equity_inv - c.cash
    out = {}
    for k, rg in ranges.items():
        metric = {"ev_ebitda": ebitda0, "ev_ebit": ebit0, "pe": ni0}[k]
        if metric is None or not metric > 0:
            continue
        f = (lambda m: (m * metric - claims) / c.shares) if k != "pe" else (lambda m: m * metric / c.shares)
        out[k] = {q: float(f(rg[q])) for q in ("q25", "med", "q75")} | {"n": rg["n"]}
    return out


def football(c, res, sens_grid, implied, hist52=None):
    """Rows for the football field: DCF scenarios, DCF sensitivity, peer multiples, and the 52-week trading range (a
    market reference that carries no weight in the valuation)."""
    rows = [dict(label="DCF: Bear to Bull", low=res["Bear"]["per_share_today"], mid=res["Base"]["per_share_today"],
                 high=res["Bull"]["per_share_today"], kind="dcf"),
            dict(label="DCF Base: WACC and growth +/-1pp", low=float(np.min(sens_grid)), mid=res["Base"]["per_share_today"],
                 high=float(np.max(sens_grid)), kind="dcf")]
    for k, v in implied.items():
        rows.append(dict(label=f"Peers {LABEL[k]} (25th-75th pct, n={v['n']})", low=v["q25"], mid=v["med"], high=v["q75"], kind="rel"))
    if hist52:
        rows.append(dict(label="52-week trading range (reference)", low=hist52[0], mid=np.nan, high=hist52[1], kind="ref"))
    return pd.DataFrame(rows)


def plot_football(df, price=None, ax=None):
    import matplotlib.pyplot as plt
    col = {"dcf": "#257de0", "rel": "#f47230", "ref": "#8a8a8a"}
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 0.55 * len(df) + 1.2))
    for i, (_, r) in enumerate(df.iloc[::-1].iterrows()):
        ax.barh(i, r["high"] - r["low"], left=r["low"], color=col[r["kind"]], height=0.5)
        if np.isfinite(r["mid"]):
            ax.plot([r["mid"]] * 2, [i - 0.25, i + 0.25], color="white", lw=2)
        ax.text(r["low"], i + 0.33, f"{r['low']:,.0f}", fontsize=7, ha="center", va="bottom")
        ax.text(r["high"], i + 0.33, f"{r['high']:,.0f}", fontsize=7, ha="center", va="bottom")
    ax.set_yticks(range(len(df))); ax.set_yticklabels(df["label"].iloc[::-1], fontsize=8)
    if price is not None and np.isfinite(price):
        ax.axvline(price, color="black", ls="--", lw=1); ax.text(price, len(df) - 0.35, f" price {price:,.0f}", fontsize=8, va="bottom")
    ax.set_xlabel("Value per share ($)"); ax.spines[["top", "right"]].set_visible(False)
    return ax


def select_methods(meta, c, ebitda0, ni0):
    """Rule-based guidance on which methods fit this company. Returns a list of (method, status, reason)."""
    sic = meta.get("sic"); out = []
    ebit_pos = meta["ebit0"] > 0
    if sic is not None and 6000 <= sic <= 6799:
        return [("All methods here", "Not supported", "Banks, insurers and real-estate companies are valued on equity, book value or net asset value, not FCFF.")]
    if ebit_pos and c.margin0 > 0.02:
        out.append(("DCF (FCFF)", "Suitable", "Positive operating profit and a long enough history to forecast."))
    else:
        out.append(("DCF (FCFF)", "Weak", "Operating profit is negative or very thin, so a margin-based forecast and terminal value are unreliable."))
    if meta["cyclical"]:
        out.append(("Normalisation", "Needed", "The margin has swung widely: the model uses the 3-year average as a rough mid-cycle margin; check the Bear/Bull range."))
    if max(meta["last_growth"], meta["g_ml"][0]) > 0.20:
        out.append(("Horizon", "Use 10 years", "Growth is well above the economy's, so a 5-year horizon would cut the high-growth period short."))
    out.append(("EV/EBITDA, EV/EBIT", "Suitable" if ebitda0 > 0 else "Not meaningful", "Compare with peers of similar size and industry." if ebitda0 > 0 else "EBITDA is not positive."))
    out.append(("P/E", "Suitable" if ni0 and ni0 > 0 else "Not meaningful", "Use only with similar leverage across peers." if ni0 and ni0 > 0 else "Net income is not positive."))
    return out


def ic_summary(c, res, implied, meta, rv=None):
    """Investment-committee style paragraph from the numbers (rules, not a language model)."""
    b = res["Base"]["per_share_today"]; lo = res["Bear"]["per_share_today"]; hi = res["Bull"]["per_share_today"]
    t = [f"{c.name}: the DCF Base case is ${b:,.0f} per share (Bear ${lo:,.0f}, Bull ${hi:,.0f}), with {res['Base']['tv_share']:.0%} of value in the terminal value."]
    if "ev_ebitda" in implied:
        v = implied["ev_ebitda"]; t.append(f"Peer EV/EBITDA multiples imply ${v['q25']:,.0f}-${v['q75']:,.0f} (median ${v['med']:,.0f}).")
    if c.price == c.price:
        pos = "below" if c.price < lo else "above" if c.price > hi else "within"
        t.append(f"The price of ${c.price:,.0f} is {pos} the DCF Bear-Bull range.")
        if rv and rv.get("growth") is not None:
            t.append(f"To justify the price with everything else unchanged, revenue would have to grow about {rv['growth']:.0%} a year for five years (Base: {rv['base_growth5']:.0%}).")
    t.append("Estimates depend on simple models and public data; they are not predictions or advice.")
    return " ".join(t)
