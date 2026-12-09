"""Today's analyst revenue consensus (Yahoo Finance) for the current and next fiscal year.

Used by the app for revenue growth in years 1-2 when analysts cover the company: on 2018-2025 data (Bloomberg BEst, same
dates as the model) consensus for years 1-2 followed by the model's growth for years 3-5 had a lower cumulative revenue
error than the model alone (run_study_consensus.py). Margins stay with the model: Yahoo has no EBIT consensus, and
Bloomberg's EBIT consensus is often adjusted.
"""
import json, os
import numpy as np, pandas as pd


def align(est, revenue0, tol=0.03):
    """est: Yahoo revenue_estimate table (index 0y, +1y; columns avg, numberOfAnalysts, yearAgoRevenue).
    The current-year estimate ('0y') is year 1 only if its prior-year revenue is the last 10-K revenue (within `tol`);
    otherwise Yahoo has rolled to another fiscal year or uses another revenue definition, and nothing is returned."""
    if est is None or len(est) == 0 or "0y" not in est.index or "+1y" not in est.index:
        return None
    a0, a1 = float(est.loc["0y", "avg"]), float(est.loc["+1y", "avg"])
    prior = float(est.loc["0y"].get("yearAgoRevenue", np.nan))
    if not (np.isfinite(a0) and np.isfinite(a1) and a0 > 0 and a1 > 0 and np.isfinite(prior) and prior > 0):
        return None
    if abs(prior / revenue0 - 1) > tol:
        return None
    n0 = est.loc["0y"].get("numberOfAnalysts", np.nan); n1 = est.loc["+1y"].get("numberOfAnalysts", np.nan)
    return {"g1": a0 / prior - 1, "g2": a1 / a0 - 1, "rev1": a0 * revenue0 / prior, "rev2": a1 * revenue0 / prior,
            "n1": int(n0) if pd.notna(n0) else None, "n2": int(n1) if pd.notna(n1) else None,
            "prior_yahoo": prior, "source": "Yahoo Finance analyst revenue estimates (average)"}


def live(ticker, revenue0):
    """Today's consensus for `ticker`, aligned to the last 10-K revenue; None if unavailable or not aligned."""
    try:
        import yfinance as yf
        return align(yf.Ticker(ticker).revenue_estimate, revenue0)
    except Exception:
        return None


def load_quantiles(path="data/consensus_quantiles.json"):
    return json.load(open(path)) if os.path.exists(path) else None
