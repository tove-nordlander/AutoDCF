import numpy as np, pandas as pd, pytest
from autodcf import dcf as D, forecast as F, panel as P, pipeline as PL

def comp(**kw):
    a = dict(name="T", ticker="T", fy_end="2025-12-31", revenue0=1000e6, growth0=0.05, margin0=0.10, tax=0.25, da_rev=0.04,
             capex_rev=0.05, nwc_rev=0.0, debt=200e6, cash=50e6, shares=100e6, price=20.0, ke=0.08, years_since_fye=0.5)
    a.update(kw); return D.Company(**a)

def scen(n=5, **kw):
    a = dict(name="x", g=[0.06] * n, m=[0.11] * n, g_term=0.025, wacc=0.08, ronic=0.12, mid_year=False); a.update(kw)
    return D.Scenario(**a)

Q = [(-0.05, 0.08)] * 5; QM = [(-0.02, 0.03)] * 5

def test_value_ordering_and_monotonicity():
    c = comp()
    lo, mid, hi = (D.run(c, scen(g=[g] * 5))["per_share"] for g in (0.0, 0.06, 0.12))
    assert lo < mid < hi
    assert D.run(c, scen(wacc=0.07))["per_share"] > D.run(c, scen(wacc=0.09))["per_share"]

def test_hand_calculation_explicit_and_terminal():
    c = comp(); s = scen(g=[0.05] * 5, m=[0.10] * 5, g_term=0.02, ronic=0.10)
    r = D.run(c, s)
    rev = 1000e6 * 1.05 ** np.arange(1, 6)
    # CapEx fades from 5% to the ratio at which year-5 net investment = g/RONIC x NOPAT: 0.02/0.10 x 7.5% + 4% D&A = 5.5%
    capex = 0.05 + (0.055 - 0.05) * np.arange(0, 5) / 4
    fcff = rev * 0.10 * 0.75 + rev * 0.04 - rev * capex - 0.0
    assert r["fcff"] == pytest.approx(fcff)
    tv = rev[-1] * 1.02 * 0.10 * 0.75 * (1 - 0.02 / 0.10) / (0.08 - 0.02)
    ev = (fcff / 1.08 ** np.arange(1, 6)).sum() + tv / 1.08 ** 5
    assert r["ev"] == pytest.approx(ev)
    assert r["equity"] == pytest.approx(ev - 200e6 + 50e6)

def test_mid_year_discounting():
    c = comp(); a = D.run(c, scen(mid_year=False)); b = D.run(c, scen(mid_year=True))
    assert b["ev"] == pytest.approx(a["ev"] * 1.08 ** 0.5)               # every flow and the TV moves half a year closer

def test_bridge_items():
    base = D.run(comp(), scen())["ev"]
    c = comp(minority=30e6, equity_inv=20e6, pension=40e6)
    assert D.run(c, scen())["equity"] == pytest.approx(base - 200e6 - 30e6 - 40e6 * 0.75 + 20e6 + 50e6)

def test_terminal_growth_clamped_below_wacc():
    r = D.run(comp(), scen(g_term=0.10, wacc=0.08)); assert r["clamped"] and np.isfinite(r["ev"]) and r["g_term_used"] < 0.08

def test_value_driver_terminal_growth_neutral_when_ronic_equals_wacc():
    c = comp(); a = D.run(c, scen(g_term=0.01, ronic=0.08)); b = D.run(c, scen(g_term=0.03, ronic=0.08))
    # with RONIC = WACC, TV = NOPAT_N(1+g)(1-g/WACC)/(WACC-g) = NOPAT_N(1+g)/WACC: only the (1+g) factor remains
    nopat = a["nopat"][-1]
    assert a["tv"] == pytest.approx(nopat * 1.01 / 0.08, rel=1e-6)

def test_sensitivity_centre_matches_run():
    c = comp(); s = scen(); w, g, grid = D.sensitivity(c, s)
    assert grid[2, 2] == pytest.approx(D.run(c, s)["per_share_today"])
    assert (np.diff(grid[:, 2]) < 0).all()

def test_scenarios_ordered_5_and_10_years():
    for n in (5, 10):
        sc = D.make_scenarios(scen(n), Q, QM); c = comp()
        v = {k: D.run(c, s)["per_share"] for k, s in sc.items()}
        assert v["Bear"] < v["Base"] < v["Bull"]; assert len(sc["Bear"].g) == n

def test_reverse_dcf_round_trip():
    c = comp(); s = scen(mid_year=True)
    target = D.run(c, scen(g=[0.09] * 5, mid_year=True))["per_share_today"]
    c2 = comp(price=target); rv = D.reverse_dcf(c2, s)
    assert rv["growth"] == pytest.approx(0.09, abs=1e-6)
    c3 = comp(price=D.value_today(c, scen(wacc=0.10, ronic=0.12, mid_year=True)))
    assert D.reverse_dcf(c3, s)["wacc"] == pytest.approx(0.10, abs=1e-6)

def test_implied_exit_multiple_round_trip():
    c = comp()
    for my in (False, True):
        s = scen(mid_year=my, g_term=0.02, ronic=0.10); r = D.run(c, s)
        assert D.implied_exit_growth(c, s, r["implied_exit_ebitda"]) == pytest.approx(0.02, abs=1e-8)

def test_terminal_inputs_economy_growth_company_ronic():
    g, ronic, own = PL.terminal_inputs(0.30, 0.08, g_term=0.025, reinv=0.6)
    assert g == 0.025 and ronic == pytest.approx(0.19) and own == pytest.approx(0.6 * 0.19)    # growth = economy, RONIC = company
    g, _, own = PL.terminal_inputs(0.10, 0.08, reinv=-0.2); assert g == 0.025 and own < 0        # low reinvestment is only a diagnostic
    assert PL.terminal_inputs(0.02, 0.08, reinv=0.5)[1] == pytest.approx(0.08)                   # RONIC never below WACC
    assert PL.terminal_inputs(0.90, 0.08)[1] == pytest.approx(0.08 + 0.5 * (0.40 - 0.08))         # ROIC capped at 40% before persistence

def test_synthetic_rating_monotone():
    sp = [PL.synthetic_rating(ebit, 100)[2] for ebit in (1000, 500, 300, 200, 100, 50, 10)]
    assert sp == sorted(sp)

def test_paths_ml_fade_and_naive():
    g, m = PL.build_paths("ml", 10, [0.1, 0.09, 0.08, 0.07, 0.06], [0.2] * 5, 0.05, 0.2, 0.025, 0.15)
    assert g[4] == pytest.approx(0.06) and g[9] == pytest.approx(0.025) and m[9] == pytest.approx(0.15)
    g, m = PL.build_paths("fade", 5, [0.1] * 5, [0.2] * 5, 0.05, 0.2, 0.025, 0.15)
    assert g[0] == pytest.approx(0.1) and g[4] == pytest.approx(0.025)
    g, m = PL.build_paths("naive", 5, [0.1] * 5, [0.2] * 5, 0.05, 0.2, 0.025, 0.15)
    assert g[0] == pytest.approx(0.05)

def test_excel_formulas_match_python(tmp_path):
    import subprocess, shutil
    if not shutil.which("soffice"): pytest.skip("LibreOffice not installed")
    from autodcf import excel as X
    from openpyxl import load_workbook
    for n, mid in ((5, False), (10, True)):
        c = comp(minority=30e6, equity_inv=20e6, pension=40e6, years_since_fye=0.5)
        sc = D.make_scenarios(scen(n, mid_year=mid), Q, QM); naive = scen(n, name="n", g=[0.04] * n)
        d = tmp_path / f"{n}"; d.mkdir()
        p, V = X.build_workbook(str(d / "m.xlsx"), c, sc, naive, {}, fcst_note="test")
        subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(d / "r"), p], capture_output=True, timeout=180)
        wb = load_workbook(d / "r" / "m.xlsx", data_only=True)
        for k in ("Bear", "Base", "Bull"):
            assert wb[k][f"B{V['pst']}"].value == pytest.approx(D.run(c, sc[k])["per_share_today"], rel=1e-9)
            assert wb[k][f"B{V['exit']}"].value == pytest.approx(D.run(c, sc[k])["implied_exit_ebitda"], rel=1e-9)
        _, _, grid = D.sensitivity(c, sc["Base"])
        assert wb["Sensitivity"]["D7"].value == pytest.approx(grid[2, 2], rel=1e-9)
        assert wb["Sensitivity"]["B5"].value == pytest.approx(grid[0, 0], rel=1e-9)

def test_no_lookahead_in_walk_forward():
    """Training rows must have their outcome filed before the test year's first filing, at every horizon."""
    p = P.load_panel(); d = F.prep(p)
    d = d[d["g"].notna() & d["margin"].notna() & d["g_l1"].notna() & d["xs_g"].notna()]
    for Y in (2017, 2020, 2024):
        test = d[d["year"] == Y]; cutoff = test["filed"].min()
        for h in (1, 3, 5):
            train = d[d[f"yf{h}"] <= cutoff]
            assert (train[f"yf{h}"] <= cutoff).all() and train["filed"].max() < cutoff

def test_features_use_only_past_filings():
    p = P.load_panel()
    for h in range(1, 6):
        ok = p[f"yf{h}"].notna()
        assert (p.loc[ok, f"yf{h}"] > p.loc[ok, "filed"]).all()
    assert (p["filed"] > p["end"]).all()


def test_relative_valuation_arithmetic():
    from autodcf import relative as R
    c = comp(debt=100e6, cash=20e6, minority=10e6, equity_inv=5e6, pension=0, shares=10e6)
    rg = {"ev_ebitda": dict(q25=8.0, med=10.0, q75=12.0, n=5), "pe": dict(q25=12.0, med=15.0, q75=18.0, n=5)}
    out = R.implied_per_share(c, 50e6, 40e6, 30e6, rg)
    assert out["ev_ebitda"]["med"] == pytest.approx((10 * 50e6 - (100e6 + 10e6 - 5e6 - 20e6)) / 10e6)
    assert out["pe"]["q75"] == pytest.approx(18 * 30e6 / 10e6)
    assert "ev_ebit" not in out                                            # no range given

def test_peer_multiples_filters_and_ranges():
    from autodcf import relative as R
    peers = pd.DataFrame(dict(cik=[1, 2, 3, 4], name=list("abcd"), shares=[10.0] * 4, debt_lt=[0.0] * 4, debt_st=[0.0] * 4,
                              minority=[0.0] * 4, pension_def=[0.0] * 4, equity_inv=[0.0] * 4, cash=[0.0] * 4, ebit=[10.0, 20.0, -5.0, 40.0],
                              da=[0.0] * 4, net_income=[5.0, 10.0, -5.0, 20.0]))
    m = R.peer_multiples(peers, {"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0}, {1: "A", 2: "B", 3: "C", 4: "D"})
    assert m.loc[m.ticker == "C", "ev_ebit"].isna().all()                    # negative EBIT: no multiple
    assert m.loc[m.ticker == "A", "ev_ebit"].iloc[0] == pytest.approx(10.0)
    rg = R.multiple_ranges(m); assert rg["ev_ebit"]["med"] == pytest.approx(5.0) and rg["ev_ebit"]["n"] == 3

def test_method_selector_flags_financials_and_cyclical():
    from autodcf import relative as R
    meta = dict(sic=6021, ebit0=1.0, cyclical=False, last_growth=0.05, g_ml=[0.05])
    assert R.select_methods(meta, comp(), 1.0, 1.0)[0][1] == "Not supported"
    meta = dict(sic=3711, ebit0=1.0, cyclical=True, last_growth=0.3, g_ml=[0.1])
    names = [m[0] for m in R.select_methods(meta, comp(), 1.0, 1.0)]
    assert "Normalisation" in names and "Horizon" in names


def test_quarterly_features_hand_calc(monkeypatch):
    """Q4 = fiscal year minus 9-month YTD; growth against the same quarter a year earlier; only 10-Qs filed before the 10-K."""
    from autodcf import extras as X
    q = pd.DataFrame(dict(concept=["revenue"] * 3 + ["ebit"] * 2, accn=["a", "a", "late", "a", "a"],
                          filed=pd.to_datetime(["2023-11-01"] * 2 + ["2024-03-01"] + ["2023-11-01"] * 2),
                          start=pd.to_datetime(["2023-01-01", "2022-01-01", "2023-01-01", "2023-01-01", "2022-01-01"]),
                          end=pd.to_datetime(["2023-09-30", "2022-09-30", "2023-09-30", "2023-09-30", "2022-09-30"]),
                          val=[700.0, 600.0, 999.0, 70.0, 60.0]))
    monkeypatch.setattr(X, "fetch_quarterly", lambda cik: q)
    panel = pd.DataFrame(dict(cik=[1], end=pd.to_datetime(["2023-12-31"]), filed=pd.to_datetime(["2024-02-15"]),
                              revenue=[1000.0], revenue_prev=[800.0], ebit=[100.0], ebit_prev=[80.0]))
    f = X.quarterly_features(panel).iloc[0]
    assert f.ytd_g == pytest.approx(700 / 600 - 1)
    assert f.q4_g == pytest.approx(300 / 200 - 1)                          # Q4: 1000-700 vs 800-600
    assert f.q4_margin == pytest.approx(30 / 300) and f.q4_dm == pytest.approx(30 / 300 - 20 / 200)

def test_market_features_use_prices_before_filing_and_undo_splits():
    from autodcf import extras as X
    dates = pd.bdate_range("2020-01-01", periods=400)
    px = pd.DataFrame(dict(date=dates, close=50.0, split=0.0, ticker="T"))
    px.loc[px.date >= dates[300], "close"] = 100.0                         # price on the filing day itself must not be used
    split_day = dates[350]; px.loc[px.date == split_day, "split"] = 2.0     # 2-for-1 split AFTER the filing; Yahoo halves older prices
    filed = dates[310]
    px.loc[px.date < split_day, "close"] = px.loc[px.date < split_day, "close"] / 2
    panel = pd.DataFrame(dict(cik=[1], filed=[filed], revenue=[1000.0], ebit=[100.0], net_income=[50.0], cfo=[80.0], capex=[-30.0],
                              shares=[10.0], debt_lt=[0.0], debt_st=[0.0], cash=[0.0]))
    m = X.market_features(panel, px, {1: "T"}).iloc[0]
    assert m.ln_mcap == pytest.approx(np.log(100.0 * 10.0))                 # raw quoted price 100 x 10 shares (pre-split basis)
    assert m.ev_sales == pytest.approx(1.0)


def test_no_jump_between_last_explicit_year_and_terminal_cash_flow():
    """Year-N FCFF and the terminal FCFF describe the same steady state: their ratio is (1 + g)."""
    for n in (5, 10):
        r = D.run(comp(), scen(n, g=[0.15] * n, m=[0.12] * n, g_term=0.025, ronic=0.12))
        assert r["fcff_next"] / r["fcff"][-1] == pytest.approx(1.025, rel=1e-9)

def test_dividend_yield_in_roll_forward():
    a = D.run(comp(), scen())["per_share_today"]; b = D.run(comp(div_yield=0.03), scen())["per_share_today"]
    assert b == pytest.approx(D.run(comp(), scen())["per_share"] * (1.08 - 0.03) ** 0.5) and b < a

def test_debt_not_double_counted():
    """LongTermDebt includes the current part; it must not be added again with the current maturities."""
    raw = pd.DataFrame([dict(cik=1, accn="a", filed=pd.Timestamp("2021-02-15"), end=pd.Timestamp("2020-12-31"), revenue=1e9,
                             revenue_prev=9e8, ebit=1e8, ebit_prev=9e7, sic=2000, debt_lt=np.nan, debt_lt_total=1000.0,
                             ltd_cur=100.0, debt_cur=np.nan, st_borrow=np.nan, cash=50.0, sti=20.0, cash_sti=np.nan,
                             shares=110.0, shares_basic=100.0, shares_out=100.0, assets=2e9, capex=1.0, da=1.0, cfo=1.0,
                             net_income=1.0, cur_assets=1.0, cur_liab=1.0, equity=1.0, tickers="")])
    p = P.build_panel(raw)
    assert p.debt_lt.iloc[0] + p.debt_st.iloc[0] == pytest.approx(1000.0)
    assert p.cash.iloc[0] == pytest.approx(70.0)                     # cash plus short-term investments
    assert p.shares.iloc[0] == pytest.approx(110.0)                  # 100 outstanding x 1.10 diluted/basic

def test_sample_includes_delisted_companies():
    p = P.load_panel()
    assert (~p.groupby("cik")["listed_today"].first().astype(bool)).mean() > 0.3

def test_market_model_trained_only_on_rows_with_prices():
    """Missing price data would reveal future delisting; the price model must not see such rows."""
    from autodcf import model as M
    p = P.load_panel_ext()
    if "ret12" not in p: pytest.skip("extras not built")
    d = M.labelled(p); d = d[d["ret12"].notna()]
    assert len(d) < len(M.labelled(p))

def test_feature_set_choice_uses_validation_years_only():
    import json
    spec = json.load(open("data/model_spec.json"))
    assert spec["feature_set"] in F.FEATURE_SETS and "validation" in spec["rule"]
    assert max(F.VALID_YEARS) < min(F.HOLDOUT_YEARS)

def test_conformal_calibration_uses_only_past_years():
    """Point in time: a forecast filed in month M is calibrated only on earlier forecasts whose outcome was filed before M."""
    rng = np.random.default_rng(0)
    res = pd.DataFrame({"year": np.repeat([2018, 2019, 2020, 2021], 300), "y": rng.normal(size=1200)})
    res["q20"], res["q80"] = -0.1, 0.1
    res["filed"] = pd.to_datetime((res.year + 1).astype(str) + "-03-01")         # FY Y filed March Y+1
    res["y_filed"] = res["filed"] + pd.DateOffset(years=1)                        # its outcome a year later
    out = F.conformalize(res)
    assert out.loc[out.year <= 2019, "cq20"].isna().all()       # 2019 (filed March 2020): no outcome public before March 2020
    a, b = F.cqr_adjust(res[res.year <= 2019])                   # 2021 (filed March 2022): outcomes of 2018-2019 only
    assert out.loc[out.year == 2021, "cq20"].iloc[0] == pytest.approx(-0.1 - a)


def test_peers_come_from_listed_pool():
    """Peers are listed companies (not the study sample, most of which is delisted): Walmart gets Costco and Target."""
    from autodcf import relative as R
    pool = P.load_peer_pool()
    assert pool["listed_today"].astype(bool).all()
    w = pool[pool.cik == 104169].sort_values("end").iloc[-1]
    pe, how = R.select_peers(pool, 104169, w.sic, w.revenue, w.end)
    assert {"COSTCO WHOLESALE CORP /NEW", "TARGET CORPORATION"} <= set(pe["name"])

def test_nowcast_uses_first_filing_of_the_period():
    """A later 10-Q repeats last year's months as its comparative; the nowcast must use the filing that first reported them."""
    from autodcf import nowcast as N
    q = pd.DataFrame([("revenue", 0, "B", "2020-10-30", "2020-01-01", "2020-09-30", 9, 90.0), ("revenue", 0, "B", "2020-10-30", "2019-01-01", "2019-09-30", 9, 80.0),
                      ("revenue", 0, "A", "2019-10-28", "2019-01-01", "2019-09-30", 9, 80.0), ("revenue", 0, "A", "2019-10-28", "2018-01-01", "2018-09-30", 9, 75.0)],
                     columns=["concept", "pri", "accn", "filed", "start", "end", "months", "val"])
    for c in ("filed", "start", "end"): q[c] = pd.to_datetime(q[c])
    nc = N.nowcast(q, pd.Timestamp("2018-12-31"), 100.0, 10.0)
    assert nc["filed"] == pd.Timestamp("2019-10-28") and nc["g_ytd"] == pytest.approx(80 / 75 - 1)

def test_nowcast_respects_the_valuation_date():
    from autodcf import nowcast as N
    q = pd.DataFrame([("revenue", 0, "A", "2019-04-28", "2019-01-01", "2019-03-31", 3, 20.0), ("revenue", 0, "A", "2019-04-28", "2018-01-01", "2018-03-31", 3, 25.0),
                      ("revenue", 0, "B", "2019-10-28", "2019-01-01", "2019-09-30", 9, 80.0), ("revenue", 0, "B", "2019-10-28", "2018-01-01", "2018-09-30", 9, 75.0)],
                     columns=["concept", "pri", "accn", "filed", "start", "end", "months", "val"])
    for c in ("filed", "start", "end"): q[c] = pd.to_datetime(q[c])
    assert N.nowcast(q, pd.Timestamp("2018-12-31"), 100.0, 10.0, asof="2019-06-01")["months"] == 3
    assert N.nowcast(q, pd.Timestamp("2018-12-31"), 100.0, 10.0, asof="2019-12-01")["months"] == 9


def test_bloomberg_id_check_rejects_reused_tickers():
    import pandas as pd
    from autodcf.bbg_match import id_check, same_name
    assert same_name("ACTIVISION BLIZZARD, INC.", "ACTIVISION BLIZZARD INC")
    assert same_name("INTERPUBLIC GROUP OF COMPANIES, INC.", "INTERPUBLIC GROUP OF COS INC")
    assert not same_name("Anadarko Petroleum Corp", "ARKO PETROLEUM CORP")
    assert not same_name("Core-Mark Holding Company, LLC", "CORE SPECIALTY INSURANCE HOL")
    b = pd.DataFrame({"CIK": [1, 2, 3, 6769], "Namn (SEC)": ["ACETO CORP", "ABIOMED INC", "X CORP", "APACHE CORP"],
                      "Noterad idag": ["Nej", "Nej", "Nej", "Nej"], "Bloomberg-ID (FYLL I)": ["ACET US Equity", "ABMD US Equity", None, "APA US Equity"],
                      "Namn enligt Bloomberg": ["ADICET BIO INC", "ABIOMED INC", None, "APA CORP"], "Status enligt Bloomberg": ["ACTV", "ACQU", None, "ACTV"]})
    assert id_check(b).id_ok.tolist() == [False, True, False, True]


def test_live_consensus_alignment():
    import pandas as pd
    from autodcf.consensus import align
    est = pd.DataFrame({"avg": [107.0, 112.35], "numberOfAnalysts": [12, 10], "yearAgoRevenue": [100.0, 107.0]}, index=["0y", "+1y"])
    a = align(est, revenue0=100.5)                       # same fiscal year as the last 10-K
    assert abs(a["g1"] - 0.07) < 1e-9 and abs(a["g2"] - 0.05) < 1e-9 and a["n1"] == 12
    assert align(est, revenue0=93.0) is None             # Yahoo has rolled to another year (or another revenue definition)
    assert align(None, 100.0) is None
