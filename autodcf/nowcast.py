"""Nowcast of the current fiscal year from 10-Q filings made after the last 10-K (used by the app for year 1).

The models forecast from the last annual report. During the following year companies publish year-to-date (YTD) figures
after 3, 6 and 9 months. The nowcast combines the known months with an estimate of the rest of the year:
    revenue, rest of year = revenue of the same months last year x (1 + YTD revenue growth)
    EBIT margin, rest of year = margin of the same months last year + YTD change in margin
so the seasonal pattern of the remaining quarter(s) is kept. Year 1 = known months + rest of year. Years 2-5 still come
from the models. run_study_nowcast.py tests how much this lowers the year-1 error with 3, 6 and 9 months known.
"""
import os, time
import numpy as np, pandas as pd
from . import edgar

QTAGS = {"revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                     "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
         "ebit": ["OperatingIncomeLoss"]}
WINDOWS = {3: (80, 100), 6: (170, 195), 9: (255, 290)}       # YTD length in days -> months


def parse_ytd(facts):
    """All 10-Q year-to-date facts (3, 6 and 9 months) for revenue and operating income."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, tags in QTAGS.items():
        for pri, tag in enumerate(tags):
            for e in (gaap.get(tag, {}).get("units", {}).get("USD") or []):
                if e.get("form") != "10-Q" or "start" not in e: continue
                days = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days
                for m, (lo, hi) in WINDOWS.items():
                    if lo <= days <= hi:
                        rows.append((concept, pri, e["accn"], e["filed"], e["start"], e["end"], m, e["val"]))
    if not rows: return pd.DataFrame(columns=["concept", "pri", "accn", "filed", "start", "end", "months", "val"])
    d = pd.DataFrame(rows, columns=["concept", "pri", "accn", "filed", "start", "end", "months", "val"])
    d = d.sort_values("pri").drop_duplicates(["concept", "accn", "start", "end"])
    for c in ("filed", "start", "end"): d[c] = pd.to_datetime(d[c])
    return d


def fetch_ytd(cik, path="data/quarterly_ytd", max_age_days=None):
    """Cached YTD facts for one company; re-downloaded when the cache is older than max_age_days (None = never)."""
    os.makedirs(path, exist_ok=True)
    f = f"{path}/{int(cik)}.csv"
    fresh = os.path.exists(f) and (max_age_days is None or time.time() - os.path.getmtime(f) < max_age_days * 86400)
    if fresh:
        d = pd.read_csv(f, parse_dates=["filed", "start", "end"]) if os.path.getsize(f) > 5 else pd.DataFrame()
        return d
    facts = edgar._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"); time.sleep(0.12)
    if facts is None:
        return pd.read_csv(f, parse_dates=["filed", "start", "end"]) if os.path.exists(f) and os.path.getsize(f) > 5 else pd.DataFrame()
    d = parse_ytd(facts); d.to_csv(f, index=False)
    return d


def nowcast(q, fye, rev_last, ebit_last, asof=None, months=None, after=None):
    """Year-1 growth and EBIT margin for the fiscal year after `fye`, using the latest 10-Q filed on or before `asof`.
    q: parse_ytd output for the company. months: force 3, 6 or 9 (for the historical test). Returns dict or None."""
    if q is None or len(q) == 0 or not (rev_last > 0): return None
    start = pd.Timestamp(fye) + pd.Timedelta(days=1)
    s = q[(q.start - start).abs().dt.days.le(10)]
    if asof is not None: s = s[s.filed <= pd.Timestamp(asof)]
    if after is not None: s = s[s.filed > pd.Timestamp(after)]         # only 10-Qs filed after the 10-K being updated
    if months is not None: s = s[s.months == months]
    s = s[s.concept == "revenue"]
    if s.empty: return None
    s = s[s.months == s.months.max()]                         # most months known ...
    cur = s.sort_values("filed").iloc[0]                       # ... in the FIRST filing that reported them (later 10-Qs repeat
                                                               # the period only as the prior-year comparative)
    same = q[(q.accn == cur.accn) & (q.months == cur.months)]
    def val(concept, prior):
        x = same[same.concept == concept]
        if prior:
            x = x[(x.start - (cur.start - pd.DateOffset(years=1))).abs().dt.days.le(10)]
        else:
            x = x[(x.start - cur.start).abs().dt.days.le(10)]
        return float(x.val.iloc[0]) if len(x) else np.nan
    rc, rp, ec, ep = val("revenue", False), val("revenue", True), val("ebit", False), val("ebit", True)
    if not (rp > 0 and rc > 0) or not (0.1 <= rp / rev_last <= 0.95): return None
    g_ytd = rc / rp - 1
    rev_rest = (rev_last - rp) * (1 + g_ytd)
    rev_fy = rc + rev_rest
    out = dict(g1=float(rev_fy / rev_last - 1), m1=np.nan, m1_seasonal=np.nan, months=int(cur.months), filed=cur.filed, end=cur.end,
               g_ytd=float(g_ytd), rev_ytd=rc)
    if np.isfinite(ec) and np.isfinite(ep) and pd.notna(ebit_last) and rev_last - rp > 0:
        m_rest_last = (ebit_last - ep) / (rev_last - rp)
        dm = ec / rc - ep / rp
        ebit_fy = ec + (m_rest_last + dm) * rev_rest
        out.update(m1_seasonal=float(ebit_fy / rev_fy), m_ytd=float(ec / rc), m_ytd_prior=float(ep / rp), dm_ytd=float(dm))
    return out


def combine(nc, g_model, m_model, m_last, spec):
    """Year-1 growth and margin from the nowcast ingredients and the model forecast, using the rule chosen on the
    validation years (data/nowcast_spec.json). Rules: 'ytd' = year-to-date value; 'blend' = months/12 x year-to-date +
    (1 - months/12) x model; 'model+change' = model + year-to-date change against the same months last year;
    'last+change' = last year + year-to-date change; 'seasonal' = known months + rest of year as last year (margin)."""
    k = str(nc["months"]); rule = spec.get(k, {"g": "ytd", "m": "blend"}); w = nc["months"] / 12
    g = {"ytd": nc["g_ytd"], "blend": w * nc["g_ytd"] + (1 - w) * g_model, "model": g_model}[rule["g"]]
    m = m_model
    if "m_ytd" in nc:
        m = {"ytd": nc["m_ytd"], "blend": w * nc["m_ytd"] + (1 - w) * m_model, "model+change": m_model + nc["dm_ytd"],
             "last+change": m_last + nc["dm_ytd"], "seasonal": nc["m1_seasonal"], "model": m_model}[rule["m"]]
    return float(g), float(m), rule


def load_spec(path="data/nowcast_spec.json"):
    import json
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return {}
