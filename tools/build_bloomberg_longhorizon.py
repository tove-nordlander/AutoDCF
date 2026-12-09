"""Add-on Bloomberg workbook: consensus revenue for FY3, FY4 and FY5 on the same dates as the main consensus file.

    python tools/build_bloomberg_longhorizon.py data/AutoDCF_Bloomberg_konsensus_filled.xlsx

Uses the company-years and the CHECKED Bloomberg IDs of the filled main workbook (autodcf/bbg_match.py), holdout years
2018-2023 only (later years have no three-year outcome yet). Each row asks for absolute fiscal years (e.g. 2022Y).
"""
import sys, pandas as pd, numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
sys.path.insert(0, ".")
from autodcf.bbg_match import id_check

src = sys.argv[1] if len(sys.argv) > 1 else "data/AutoDCF_Bloomberg_konsensus_filled.xlsx"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/AutoDCF_Bloomberg_FY3_FY5.xlsx"
k = pd.read_excel(src, sheet_name="Konsensus"); b = pd.read_excel(src, sheet_name="Bolag")
ids = id_check(b).merge(b[["CIK", "Bloomberg-ID (FYLL I)"]], left_on="cik", right_on="CIK")
ok = ids[ids.id_ok].set_index("cik")["Bloomberg-ID (FYLL I)"]
k["end"] = pd.to_datetime(k["Räkenskapsår slut (senaste 10-K)"]); k["date"] = pd.to_datetime(k["Konsensusdatum (dagen före)"])
k = k[k.CIK.isin(ok.index) & (k.end.dt.year <= 2023)].copy()
k["fy1"] = (k.end + pd.Timedelta(days=365)).dt.year; k["rev"] = k["Faktisk omsättning senaste år ($m)"]
k = k.sort_values(["Prioritet", "CIK", "end"]).reset_index(drop=True)

F = "Arial"; H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="14213D")
N = Font(name=F); B = Font(name=F, bold=True); T = Font(name=F, bold=True, size=14); WR = Alignment(wrap_text=True, vertical="top")
wb = Workbook(); I = wb.active; I.title = "Instructions"
lines = [("AutoDCF: consensus FY3-FY5 (add-on)", T), ("", N),
         ("1. Open this file on the Bloomberg computer (Bloomberg tab visible in Excel).", N),
         ("2. Go to the sheet FY3_FY5 and press Bloomberg > Refresh Worksheet. Wait until no '#N/A Requesting Data...' is left.", N),
         ("3. '#N/A N/A' is normal: few analysts publish estimates 3-5 years ahead, especially for small companies.", N),
         ("4. Then: Ctrl+A, Ctrl+C, Home > Paste > Paste Values. Save as AutoDCF_Bloomberg_FY3_FY5_filled.xlsx and send it.", N), ("", N),
         ("Quick test in an empty cell (should give a number):", B),
         ('=BDH("ABT US Equity";"BEST_SALES";"2019-02-21";"2019-02-21";"BEST_FPERIOD_OVERRIDE";"2021Y";"Fill";"P";"Days";"A";"Dts";"H")', N), ("", N),
         (f"Rows: {len(k):,} company-years (2018-2023 fiscal years, only companies whose Bloomberg ID passed the name check). "
          "Same consensus date as the main file (the day before the 10-K).", N)]
for i, (t, f) in enumerate(lines, 1):
    I.cell(i, 1, t).font = f
I.column_dimensions["A"].width = 130

S = wb.create_sheet("FY3_FY5")
hdr = ["CIK", "Name", "Fiscal year end (last 10-K)", "Consensus date", "Bloomberg ID", "Actual revenue last year ($m)",
       "FY3 (year)", "FY4 (year)", "FY5 (year)", "Revenue FY3", "Revenue FY4", "Revenue FY5", "No. estimates FY3", "No. estimates FY5"]
for j, h in enumerate(hdr, 1):
    c = S.cell(1, j, h); c.font = H; c.fill = HF; c.alignment = WR
S.row_dimensions[1].height = 45
for i, r in enumerate(k.itertuples(index=False), 2):
    vals = [int(r.CIK), r.Namn, r.end.date(), r.date.date(), ok[r.CIK], r.rev, f"{r.fy1 + 2}Y", f"{r.fy1 + 3}Y", f"{r.fy1 + 4}Y"]
    for j, v in enumerate(vals, 1):
        c = S.cell(i, j, v); c.font = N
        if j in (3, 4): c.number_format = "yyyy-mm-dd"
    for j, (fld, yc) in enumerate((("BEST_SALES", "G"), ("BEST_SALES", "H"), ("BEST_SALES", "I"), ("BEST_SALES_NUMEST", "G"), ("BEST_SALES_NUMEST", "I")), 10):
        S.cell(i, j, f'=BDH($E{i},"{fld}",$D{i},$D{i},"BEST_FPERIOD_OVERRIDE",${yc}{i},"Fill","P","Days","A","Dts","H")').font = N
for col, w in zip("ABCDEFGHIJKLMN", (9, 32, 12, 12, 16, 12, 9, 9, 9, 12, 12, 12, 11, 11)):
    S.column_dimensions[col].width = w
S.freeze_panes = "C2"; S.auto_filter.ref = f"A1:N{len(k) + 1}"
wb.save(out)
print("saved", out, len(k), "rows,", k.CIK.nunique(), "companies; by year:", k.end.dt.year.value_counts().sort_index().to_dict())
