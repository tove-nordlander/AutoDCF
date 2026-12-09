"""Write a FAKE filled Bloomberg consensus workbook (same layout as the template) to test run_study_consensus.py.
The numbers are simulated: never use them as results.   python tests/simulate_consensus.py out.xlsx"""
import sys, numpy as np, pandas as pd
from openpyxl import load_workbook


def simulate(template, out, seed=0):
    rng = np.random.default_rng(seed)
    panel = pd.read_csv("data/panel.csv", index_col=0, parse_dates=["end"])
    nxt = panel.sort_values(["cik", "end"]).groupby("cik")[["revenue", "ebit"]].shift(-1)
    nxt2 = panel.sort_values(["cik", "end"]).groupby("cik")["revenue"].shift(-2)
    look = panel.assign(rn=nxt.revenue, en=nxt.ebit, rn2=nxt2).set_index(["cik", "end"])
    wb = load_workbook(template); K = wb["Konsensus"]
    hdr = {c.value: c.column for c in K[1]}
    for row in K.iter_rows(min_row=2):
        cik, end = row[hdr["CIK"] - 1].value, pd.Timestamp(row[hdr["Räkenskapsår slut (senaste 10-K)"] - 1].value)
        for name in [h for h in hdr if h.startswith(("Omsättning", "EBIT", "Antal", "Periodslut", "Bloomberg"))]:
            row[hdr[name] - 1].value = None
        if (cik, end) not in look.index or rng.random() < 0.25: continue          # no coverage
        x = look.loc[(cik, end)]
        if isinstance(x, pd.DataFrame): x = x.iloc[0]
        if pd.isna(x.rn): continue
        s1 = x.rn / 1e6 * (1 + rng.normal(0, 0.06)); s2 = (x.rn2 if pd.notna(x.rn2) else x.rn * 1.04) / 1e6 * (1 + rng.normal(0, 0.10))
        rolled = rng.random() > 0.05
        row[hdr["Bloomberg-ID"] - 1].value = f"SIM{cik} US Equity"
        row[hdr["Omsättning FY1"] - 1].value = s1 if rolled else x.revenue / 1e6
        row[hdr["Omsättning FY2"] - 1].value = s2 if rolled else s1
        if "Omsättning FY3" in hdr: row[hdr["Omsättning FY3"] - 1].value = s2 * 1.04
        row[hdr["EBIT FY1"] - 1].value = (x.en / 1e6 * (1 + rng.normal(0, 0.1))) if pd.notna(x.en) else None
        row[hdr["Antal estimat FY1"] - 1].value = int(rng.integers(1, 25))
        row[hdr["Periodslut FY1"] - 1].value = (end + pd.DateOffset(years=1 if rolled else 0)).date()
    for ws in wb.worksheets:                                   # values only, as after "paste as values"
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and c.value.startswith("="): c.value = None
    K = wb["Konsensus"]
    wb.save(out)


if __name__ == "__main__":
    simulate("outputs/AutoDCF_Bloomberg_konsensus.xlsx", sys.argv[1] if len(sys.argv) > 1 else "/tmp/sim_consensus.xlsx")
