"""Transparent FCFF DCF (5 or 10 explicit years) with scenarios, a full equity bridge, company-specific terminal value,
reverse DCF and an implied exit multiple. The Excel workbook in excel.py reproduces the same arithmetic with formulas.

Reinvestment consistency: CapEx as a share of revenue fades linearly from last year's ratio to the ratio at which
year-N net investment equals (terminal growth / RONIC) x NOPAT, so the last explicit year and the terminal value describe
the same steady state (no jump in free cash flow between year N and year N+1).
Leases: under ASC 842 operating-lease cost is an operating expense, so leases are already in EBIT and FCFF and are not
added to debt."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq

MIN_SPREAD = 0.005                     # WACC must exceed terminal growth by at least this much


@dataclass
class Company:
    name: str; ticker: str; fy_end: str
    revenue0: float; growth0: float; margin0: float
    tax: float; da_rev: float; capex_rev: float; nwc_rev: float
    debt: float; cash: float; shares: float
    minority: float = 0.0              # non-controlling interests, book value
    equity_inv: float = 0.0            # equity-method investments, carrying value
    pension: float = 0.0               # pension deficit (positive = underfunded), deducted after tax
    price: float = float("nan"); ke: float = 0.09; years_since_fye: float = 0.0
    source: str = ""
    div_yield: float = 0.0             # last year's dividends / market value: value is rolled forward at ke - dividend yield


@dataclass
class Scenario:
    """Explicit yearly paths for revenue growth and EBIT margin (length N = 5 or 10) plus terminal-value inputs."""
    name: str
    g: list                            # revenue growth, years 1..N
    m: list                            # EBIT margin, years 1..N
    g_term: float                      # terminal growth after year N
    wacc: float
    ronic: float                       # return on new invested capital in the terminal value
    mid_year: bool = False             # discount cash flows at t - 0.5
    capex: list = None                 # optional fixed CapEx/revenue path (used by the sensitivity table); None = fade

    @property
    def n(self):
        return len(self.g)


def fade(start, end, n, hold=1):
    """Linear path from `start` in year `hold`... n: constant for `hold` years, then a straight line to `end` in year n."""
    k = np.arange(1, n + 1)
    return np.where(k <= hold, start, start + (end - start) * (k - hold) / max(n - hold, 1))


def make_paths(g1, m1, g_term, m_lr, n):
    """Base-case paths: the year-1 forecast fades linearly to the terminal growth and long-run margin in year n."""
    k = np.arange(1, n + 1)
    return (g1 + (g_term - g1) * (k - 1) / (n - 1)), (m1 + (m_lr - m1) * (k - 1) / (n - 1))


def _shift_path(q, n, s_term):
    """Per-year shifts: the empirical error quantile for horizons 1..5, then a straight line to `s_term` in year n."""
    q = list(q)
    out = [q[i] if i < len(q) else q[-1] for i in range(min(n, 5))]
    if n > 5:
        s5 = out[-1]
        out += [s5 + (s_term - s5) * (i - 5) / (n - 5) for i in range(6, n + 1)]
    return np.array(out)


def make_scenarios(base, qg, qm, dwacc=0.005, dgt=0.005):
    """Bear/Bull shift the Base paths by the 20th/80th percentile of past forecast errors at each horizon (qg, qm:
    lists of (q20, q80) for horizons 1..5; later years taper to -/+ dgt in growth and half the year-5 margin shift),
    terminal growth -/+ dgt and WACC +/- dwacc."""
    n = base.n

    def sc(name, side, dw, dt):
        dg = _shift_path([q[side] for q in qg], n, dt)
        dm = _shift_path([q[side] for q in qm], n, 0.5 * qm[min(n, 5) - 1][side])
        wacc = base.wacc + dw
        return replace(base, name=name, g=list(np.asarray(base.g) + dg), m=list(np.asarray(base.m) + dm),
                       g_term=base.g_term + dt, wacc=wacc, ronic=max(base.ronic, wacc))
    return {"Bear": sc("Bear", 0, +dwacc, -dgt), "Base": replace(base, name="Base"),
            "Bull": sc("Bull", 1, -dwacc, +dgt)}


def run(c: Company, s: Scenario):
    n = s.n; k = np.arange(1, n + 1)
    g = np.asarray(s.g, float); m = np.asarray(s.m, float)
    rev = c.revenue0 * np.cumprod(1 + g)
    prev = np.concatenate([[c.revenue0], rev[:-1]])
    ebit = rev * m; nopat = ebit * (1 - c.tax)
    gt = min(s.g_term, s.wacc - MIN_SPREAD)
    ronic = max(s.ronic, gt + 1e-6)
    if s.capex is not None:
        capex_rev = np.asarray(s.capex, float)
    else:
        cx_n = capex_target(c, gt, ronic, rev, m)
        capex_rev = c.capex_rev + (cx_n - c.capex_rev) * (k - 1) / max(n - 1, 1)
    fcff = nopat + rev * c.da_rev - rev * capex_rev - c.nwc_rev * (rev - prev)
    t = k - 0.5 if s.mid_year else k.astype(float)
    df = 1 / (1 + s.wacc) ** t
    nopat_t = rev[-1] * (1 + gt) * m[-1] * (1 - c.tax)
    reinv = gt / ronic
    tv = nopat_t * (1 - reinv) / (s.wacc - gt)                 # Gordon value in the "flow timing" of the model
    df_tv = 1 / (1 + s.wacc) ** ((n - 0.5) if s.mid_year else n)
    ev = float((fcff * df).sum() + tv * df_tv)
    eq = (ev - c.debt - c.minority - c.pension * (1 - c.tax) + c.equity_inv + c.cash)
    ps = max(eq, 0.0) / c.shares                                 # limited liability: a share cannot be worth less than zero
    roll = (1 + c.ke - c.div_yield) ** c.years_since_fye      # dividends paid since the year end have left the firm
    tv_year_end = tv * ((1 + s.wacc) ** 0.5 if s.mid_year else 1.0)       # an exit multiple is a price at year N
    ebitda_n = rev[-1] * (m[-1] + c.da_rev)
    return dict(g=g, m=m, rev=rev, ebit=ebit, nopat=nopat, fcff=fcff, capex_rev=capex_rev, fcff_next=nopat_t * (1 - reinv),
                df=df, tv=tv, pv_tv=tv * df_tv, ev=ev, equity=eq,
                per_share=ps, per_share_today=ps * roll, roll=roll, reinv_rate=reinv, g_term_used=gt, ronic_used=ronic,
                tv_share=float(tv * df_tv / ev) if ev > 0 else float("nan"),
                implied_exit_ebitda=float(tv_year_end / ebitda_n) if ebitda_n > 0 else float("nan"),
                clamped=bool(s.g_term > gt))


def capex_target(c: Company, gt, ronic, rev, m):
    """Year-N CapEx/revenue at which net investment (CapEx - D&A + change in NWC) equals gt/RONIC x NOPAT (clipped 0-30%)."""
    nopat_n = rev[-1] * m[-1] * (1 - c.tax)
    dnwc_n = c.nwc_rev * (rev[-1] - (rev[-2] if len(rev) > 1 else c.revenue0))
    capex_n = gt / ronic * nopat_n + rev[-1] * c.da_rev - dnwc_n
    return float(np.clip(capex_n / rev[-1], 0.0, 0.30))


def value_today(c, s):
    return run(c, s)["per_share_today"]


def market_ev(c: Company):
    """Enterprise value at the market price, with the same bridge items as the DCF (nan without a price)."""
    if not (c.price == c.price) or c.price <= 0:
        return float("nan")
    return c.price * c.shares + c.debt + c.minority + c.pension * (1 - c.tax) - c.equity_inv - c.cash


def market_multiples(c: Company):
    ebitda0 = c.revenue0 * (c.margin0 + c.da_rev); ev = market_ev(c)
    return dict(ev=ev, ev_ebitda=ev / ebitda0 if ebitda0 > 0 else float("nan"),
                ev_ebit=ev / (c.revenue0 * c.margin0) if c.margin0 > 0 else float("nan"))


def implied_exit_growth(c: Company, s: Scenario, ev_ebitda):
    """Perpetual growth implied by an exit multiple on year-N EBITDA (the multiple is a price at the end of year N)."""
    r = run(c, s); n = s.n
    ebitda_n = r["rev"][-1] * (r["m"][-1] + c.da_rev)
    tv = ev_ebitda * ebitda_n / ((1 + s.wacc) ** 0.5 if s.mid_year else 1.0)   # back to the model's flow timing
    nopat_n = r["nopat"][-1]
    # TV = NOPAT_{N}(1+g)(1-g/RONIC)/(WACC-g): solve for g on [-2%, WACC-0.5%]
    f = lambda gg: nopat_n * (1 + gg) * (1 - gg / s.ronic) / (s.wacc - gg) - tv
    try:
        return brentq(f, -0.02, s.wacc - MIN_SPREAD)
    except ValueError:
        return float("nan")


def sensitivity(c: Company, s: Scenario, dw=(-0.01, -0.005, 0, 0.005, 0.01), dg=(-0.01, -0.005, 0, 0.005, 0.01)):
    """Value per share today for WACC and terminal growth, holding the explicit-period cash flows (including the Base
    CapEx path) fixed, exactly as the Excel Sensitivity sheet does."""
    out = np.zeros((len(dw), len(dg)))
    cx = list(run(c, s)["capex_rev"])
    for i, a in enumerate(dw):
        for j, b in enumerate(dg):
            out[i, j] = value_today(c, replace(s, wacc=s.wacc + a, g_term=s.g_term + b, ronic=max(s.ronic, s.wacc + a), capex=cx))
    return np.array([s.wacc + a for a in dw]), np.array([s.g_term + b for b in dg]), out


# ----------------------------------------------------------------------------------------------- reverse DCF
def _solve(f, lo, hi):
    try:
        if f(lo) * f(hi) > 0:
            return None
        return float(brentq(f, lo, hi))
    except Exception:
        return None


def reverse_dcf(c: Company, base: Scenario):
    """What the market price implies, one assumption at a time, everything else as in the Base case:
    (1) constant revenue growth for 5 years (then fading to terminal growth when N = 10), (2) a constant EBIT margin,
    (3) the discount rate."""
    price = c.price
    if not (price == price) or price <= 0:
        return None
    n = base.n
    def with_growth(G):
        g = fade(G, base.g_term, n, hold=5)
        return replace(base, g=list(g))
    def with_margin(M):
        return replace(base, m=[M] * n)
    res = {}
    res["growth"] = _solve(lambda G: value_today(c, with_growth(G)) - price, -0.25, 0.80)
    res["margin"] = _solve(lambda M: value_today(c, with_margin(M)) - price, -0.20, 0.80)
    res["wacc"] = _solve(lambda w: value_today(c, replace(base, wacc=w, ronic=max(base.ronic, w))) - price,
                         base.g_term + 0.01, 0.30)
    res["base_growth5"] = float(np.mean(base.g[:5])); res["base_margin"] = float(np.mean(base.m))
    return res
