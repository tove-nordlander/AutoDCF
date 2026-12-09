"""SEC EDGAR download and point-in-time annual extraction.

For every 10-K we keep, per concept, the value for the fiscal year the filing covers AND the prior-year value
reported in the SAME filing (consistent accounting basis, as it was known on the filing date).

The study sample is drawn from SEC XBRL "frames" (every company that reported revenue above $100m in any calendar
year 2009-2016), so it includes companies that were later acquired, merged or delisted (see build_universe)."""
import json, os, time, datetime as dt
import requests, pandas as pd

# SEC fair-access policy: a descriptive User-Agent with a real contact address. Set SEC_USER_AGENT to your own.
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "AutoDCF capstone research autodcf.research@gmail.com")}
CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "ebit": ["OperatingIncomeLoss"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet", "Depreciation"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "acquisitions": ["PaymentsToAcquireBusinessesNetOfCashAcquired", "PaymentsToAcquireBusinessesGross"],   # growth bought, not built
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "net_income": ["NetIncomeLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "interest": ["InterestExpense", "InterestExpenseDebt", "InterestExpenseNonoperating", "InterestAndDebtExpense",
                 "InterestExpenseLongTermDebt", "InterestPaidNet", "InterestPaid"],
    "assets": ["Assets"],
    "cur_assets": ["AssetsCurrent"],
    "cur_liab": ["LiabilitiesCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "sti": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
    "cash_sti": ["CashCashEquivalentsAndShortTermInvestments"],         # combined tag: used only when "cash" is missing
    # non-current debt only; tags that INCLUDE current maturities are kept apart (debt_lt_total) to avoid double counting
    "debt_lt": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermNotesPayable", "SeniorNotes"],
    "debt_lt_total": ["LongTermDebt", "DebtAndCapitalLeaseObligations"],
    "debt_cur": ["DebtCurrent"],
    "ltd_cur": ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    "st_borrow": ["ShortTermBorrowings", "CommercialPaper", "ShortTermBankLoansAndNotesPayable", "OtherShortTermBorrowings"],
    "pension_liab": ["DefinedBenefitPensionPlanLiabilitiesNoncurrent", "PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent"],
    "equity": ["StockholdersEquity"],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "shares_basic": ["WeightedAverageNumberOfSharesOutstandingBasic"],
    "shares_out": ["CommonStockSharesOutstanding"],                       # at the balance-sheet date
    "dividends": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "minority": ["MinorityInterest"],
    "equity_inv": ["EquityMethodInvestments"],
    "pension": ["DefinedBenefitPlanFundedStatusOfPlan"],          # negative = underfunded
    "total_equity": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
STOCK = {"assets", "cur_assets", "cur_liab", "cash", "sti", "cash_sti", "debt_lt_total", "shares_out", "debt_lt", "debt_cur", "ltd_cur", "st_borrow", "pension_liab", "equity", "minority", "equity_inv", "pension", "total_equity"}   # balance-sheet (instant) concepts

def _get(url, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=40)
            if r.status_code == 200: return r.json()
            if r.status_code in (404,): return None
        except Exception:
            pass
        time.sleep(1 + i)
    return None

def parse_facts(facts):
    """-> DataFrame rows (accn, filed, end, concept, cur, prev)."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, tags in CONCEPTS.items():
        for pri, tag in enumerate(tags):
            units = gaap.get(tag, {}).get("units", {})
            ent = units.get("USD") or units.get("shares") or []
            by_accn = {}
            for e in ent:
                if e.get("form") != "10-K" or e.get("fp") != "FY": continue
                end = pd.Timestamp(e["end"])
                if concept in STOCK:
                    by_accn.setdefault(e["accn"], []).append((end, e["val"], e["filed"], end))
                else:
                    if "start" not in e: continue
                    days = (end - pd.Timestamp(e["start"])).days
                    if not 340 <= days <= 380: continue
                    by_accn.setdefault(e["accn"], []).append((end, e["val"], e["filed"], end))
            for accn, lst in by_accn.items():
                lst.sort(key=lambda x: x[0])
                cur_end, cur_val, filed, _ = lst[-1]
                prev = [x for x in lst if 350 <= (cur_end - x[0]).days <= 380]
                rows.append((accn, filed, cur_end, concept, pri, cur_val, prev[0][1] if prev else None))
    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["accn", "filed", "end", "concept", "pri", "cur", "prev"])
    # a fact is the filing's current-year value only if it ends on the filing's fiscal year end (from revenue/EBIT); a tag
    # that the filing reports only for the comparative year must not fill the current year, so the next tag is tried
    fy = df[df.concept.isin(["revenue", "ebit"])].groupby("accn")["end"].max().rename("fy_end")
    df = df.join(fy, on="accn")
    df = df[df.fy_end.isna() | ((df.end - df.fy_end).abs().dt.days <= 10)].drop(columns="fy_end")
    df = df.sort_values("pri").drop_duplicates(["accn", "concept"])          # best tag per concept per filing
    wide_cur = df.pivot(index="accn", columns="concept", values="cur")
    wide_prev = df.pivot(index="accn", columns="concept", values="prev").add_suffix("_prev")
    flow = df[df.concept.isin(["revenue", "ebit"])]
    meta = df.groupby("accn").agg(filed=("filed", "first")).join(flow.groupby("accn")["end"].max())
    out = meta.join(wide_cur).join(wide_prev).reset_index()
    out = out[out["end"].notna()]
    for c in CONCEPTS:
        for col in (c, c + "_prev"):
            if col not in out: out[col] = float("nan")
    out["filed"] = pd.to_datetime(out["filed"])
    # a 10-K must be the first filing for its fiscal-year end: keep the earliest filing per end date
    out = out.sort_values("filed").drop_duplicates("end")
    return out

def fetch_company(cik, outdir="data/parsed", qdir="data/quarterly"):
    """Annual 10-K rows (data/parsed) and, from the same download, the 10-Q year-to-date facts (data/quarterly)."""
    os.makedirs(outdir, exist_ok=True); os.makedirs(qdir, exist_ok=True)
    path = f"{outdir}/{cik}.csv"
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["filed", "end"]) if os.path.getsize(path) > 5 else None
    facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    time.sleep(0.12)
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json") if facts is not None else None
    time.sleep(0.12)
    if facts is None:                     # download failed (or no such company): not cached, so a transient error is retried
        return None
    from .extras import parse_quarterly
    q = parse_quarterly(facts)
    qpath = f"{qdir}/{cik}.csv"
    if q.empty: open(qpath, "w").write("")
    else: q.to_csv(qpath, index=False)
    df = parse_facts(facts)
    if df.empty:
        open(path, "w").write(""); return None
    df.insert(0, "cik", cik)
    df["sic"] = int(sub["sic"]) if sub and sub.get("sic") else None
    df["name"] = facts.get("entityName")
    df["tickers"] = ",".join(sub.get("tickers", []) or []) if sub else ""
    df.to_csv(path, index=False)
    return df


def build_universe(path="data/universe_2009_2016.csv", years=range(2009, 2017), min_rev=1e8):
    """Every company that reported annual revenue above `min_rev` in any calendar year in `years` (XBRL frames API).
    Built from data as it existed then, so companies that later failed or were acquired are included."""
    rows = []
    for y in years:
        for tag in ["Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet", "SalesRevenueServicesNet"]:
            d = _get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{y}.json"); time.sleep(0.15)
            if d: rows += [(x["cik"], x["entityName"], y, x["val"]) for x in d["data"]]
    d = pd.DataFrame(rows, columns=["cik", "name", "cy", "val"])
    u = d[d.val > min_rev].groupby("cik").agg(name=("name", "first"), first_cy=("cy", "min"), max_rev=("val", "max")).reset_index()
    u.to_csv(path, index=False)
    return u
