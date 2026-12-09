"""Editable Excel workbook: every number after the inputs is a formula, so changing an assumption recalculates the model."""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as CL
from . import dcf as D

BLUE = Font(color="0000FF"); BOLD = Font(bold=True); HDR = PatternFill("solid", fgColor="14213D"); HF = Font(bold=True, color="FFFFFF")
SC_COL = {"Bear": "B", "Base": "C", "Bull": "D"}
DISC = ("Educational tool, not investment advice. Estimates from simple models and historical data; they are not "
        "predictions or guaranteed returns. Values are as of the last fiscal year end unless stated. Investing involves risk.")

def _hdr(ws, row, labels, col=1):
    for i, t in enumerate(labels):
        c = ws.cell(row, col + i, t); c.fill = HDR; c.font = HF; c.alignment = Alignment(horizontal="center", wrap_text=True)

def build_workbook(path, c: D.Company, scen, naive, meta, fcst_note=""):
    n = scen["Base"].n
    wb = Workbook(); S = wb.active; S.title = "Summary"
    A = wb.create_sheet("Assumptions"); ref = {}
    A["A1"] = f"{c.name} ({c.ticker}): assumptions"; A["A1"].font = Font(bold=True, size=14)
    A["A2"] = "Blue cells are inputs: change them and every sheet recalculates. Amounts in $ millions except per-share data."
    _hdr(A, 4, ["Scenario inputs", "Bear", "Base", "Bull", "Notes"])
    srows = [("Terminal growth", "g_term", "Nominal growth after the explicit period: economy-wide, 2.5% by default (editable); the company enters through RONIC."),
             ("WACC", "wacc", "CAPM cost of equity (adjusted beta) and synthetic-rating cost of debt, market weights. Bear +0.5pp, Bull -0.5pp."),
             ("Return on new invested capital (RONIC)", "ronic", "Terminal value: reinvestment needed = growth / RONIC. Base: WACC + share of own excess ROIC.")]
    for i, (lab, attr, note) in enumerate(srows):
        r = 5 + i; ref[attr] = r; A.cell(r, 1, lab)
        for sc, col in SC_COL.items():
            cell = A[f"{col}{r}"]; cell.value = float(getattr(scen[sc], attr)); cell.font = BLUE; cell.number_format = "0.0%"
        A.cell(r, 5, note)
    r0 = 9
    for key, title, note in (("g", "Revenue growth path", "Base: machine-learning forecast for years 1-5 (years 1-2 from today's analyst consensus when available; year 1 updated with 10-Qs), or the chosen path method. Bear/Bull: shifted by past 20th/80th percentile forecast errors."),
                             ("m", "EBIT margin path", "Same logic for the operating margin; later years move towards the 3-year mean margin.")):
        _hdr(A, r0, [title, "Bear", "Base", "Bull", "Notes"]); A.cell(r0, 5, note).font = Font(italic=True)
        ref[key] = r0 + 1
        for k in range(n):
            A.cell(r0 + 1 + k, 1, f"Year {k + 1}")
            for sc, col in SC_COL.items():
                cell = A[f"{col}{r0 + 1 + k}"]; cell.value = float(getattr(scen[sc], key)[k]); cell.font = BLUE; cell.number_format = "0.0%"
        r0 += n + 2
    _hdr(A, r0, ["Company inputs", "Value", "", "", "Notes"]); r0 += 1
    comp = [("fy", "Last fiscal year end", c.fy_end, "@", "Latest 10-K"),
            ("rev0", "Last-year revenue ($m)", c.revenue0 / 1e6, "#,##0", "As reported in the 10-K"),
            ("g0", "Last-year revenue growth", c.growth0, "0.0%", "Same filing, same accounting basis"),
            ("m0", "Last-year EBIT margin", c.margin0, "0.0%", "Operating income / revenue"),
            ("tax", "Tax rate", c.tax, "0.0%", "Effective rate, limited to 10-30%"),
            ("da", "D&A % of revenue", c.da_rev, "0.0%", "Last year, held constant"),
            ("capex", "CapEx % of revenue (last year)", c.capex_rev, "0.0%", "Fades to the level consistent with the terminal reinvestment rate by the last explicit year"),
            ("nwc", "Operating working capital % of revenue", c.nwc_rev, "0.0%", "Current assets excl. cash and short-term investments, less current liabilities excl. debt"),
            ("mid", "Mid-year discounting (1 = on, 0 = off)", 1 if scen["Base"].mid_year else 0, "0", "Cash flows arrive during the year: discounted at t - 0.5"),
            ("debt", "Debt ($m)", c.debt / 1e6, "#,##0", "Long-term plus current debt. Operating leases are in operating costs under US GAAP, so not deducted again"),
            ("minority", "Non-controlling interests ($m)", c.minority / 1e6, "#,##0", "Book value, deducted"),
            ("pension", "Pension deficit, pre-tax ($m)", c.pension / 1e6, "#,##0", "Underfunded status, deducted after tax"),
            ("eqinv", "Equity-method investments ($m)", c.equity_inv / 1e6, "#,##0", "Carrying value, added (their profit is not in EBIT)"),
            ("cash", "Cash and short-term investments ($m)", c.cash / 1e6, "#,##0", "Cash, equivalents and short-term investments"),
            ("shares", "Diluted shares (m)", c.shares / 1e6, "#,##0.0", "Shares outstanding at the balance-sheet date x diluted/basic ratio"),
            ("price", "Current share price ($)", None if c.price != c.price else c.price, "0.00", "Yahoo Finance"),
            ("ke", "Cost of equity", c.ke, "0.0%", "CAPM: risk-free + adjusted beta x equity risk premium"),
            ("yrs", "Years since fiscal year end", c.years_since_fye, "0.00", "Values are rolled forward at the cost of equity less the dividend yield"),
            ("dy", "Dividend yield", c.div_yield, "0.0%", "Last year's dividends / market value of equity")]
    for i, (key, lab, v, fmt, note) in enumerate(comp):
        r = r0 + i; ref[key] = r; A.cell(r, 1, lab); cell = A.cell(r, 2, v); cell.number_format = fmt; cell.font = BLUE; A.cell(r, 5, note)
    r = r0 + len(comp)
    ref["bridge"] = r; A.cell(r, 1, "Net claims between EV and equity ($m)")
    A.cell(r, 2, f"=B{ref['debt']}+B{ref['minority']}+B{ref['pension']}*(1-B{ref['tax']})-B{ref['eqinv']}-B{ref['cash']}").number_format = "#,##0"
    A.cell(r, 5, "Debt + minorities + after-tax pension deficit - equity investments - cash")
    A.cell(r + 2, 1, "Source").font = BOLD; A.cell(r + 2, 2, c.source)
    A.column_dimensions["A"].width = 44
    for col in "BCD": A.column_dimensions[col].width = 16
    A.column_dimensions["E"].width = 100
    a = lambda key, col: f"Assumptions!${col}${ref[key]}"
    G = lambda key: f"Assumptions!$B${ref[key]}"
    # ------------------------------------------------------------ scenario sheets
    last = CL(2 + n)                                                      # last year column
    V = {}                                                                # valuation row numbers
    for sc, col in SC_COL.items():
        ws = wb.create_sheet(sc)
        ws["A1"] = f"{c.name}: {n}-year FCFF DCF, {sc} scenario ($ millions)"; ws["A1"].font = Font(bold=True, size=14)
        fy = int(c.fy_end[:4])
        _hdr(ws, 3, ["", f"FY{fy} (actual)"] + [f"FY{fy + k}E" for k in range(1, n + 1)])
        ws["A4"] = "Year index"
        for j in range(n + 1): ws.cell(4, 2 + j, j)
        labels = ["Revenue growth", "Revenue", "EBIT margin", "EBIT", "Tax rate", "NOPAT", "D&A", "CapEx",
                  "Change in net working capital", "Free cash flow to the firm (FCFF)", "Discount timing (years)", "Discount factor", "PV of FCFF"]
        for i, t in enumerate(labels): ws.cell(5 + i, 1, t)
        ws["B5"] = f"={G('g0')}"; ws["B6"] = f"={G('rev0')}"; ws["B7"] = f"={G('m0')}"; ws["B8"] = "=B6*B7"
        for j in range(1, n + 1):
            L = CL(2 + j); Pv = CL(1 + j)
            ws[f"{L}5"] = f"=Assumptions!{col}{ref['g'] + j - 1}"
            ws[f"{L}6"] = f"={Pv}6*(1+{L}5)"
            ws[f"{L}7"] = f"=Assumptions!{col}{ref['m'] + j - 1}"
            ws[f"{L}8"] = f"={L}6*{L}7"
            ws[f"{L}9"] = f"={G('tax')}"
            ws[f"{L}10"] = f"={L}8*(1-{L}9)"
            ws[f"{L}11"] = f"={L}6*{G('da')}"
            ws[f"{L}12"] = None                                            # filled below, once the valuation rows are known
            ws[f"{L}13"] = f"={G('nwc')}*({L}6-{Pv}6)"
            ws[f"{L}14"] = f"={L}10+{L}11-{L}12-{L}13"
            ws[f"{L}15"] = f"={L}$4-0.5*{G('mid')}"
            ws[f"{L}16"] = f"=1/(1+{a('wacc', col)})^{L}15"
            ws[f"{L}17"] = f"={L}14*{L}16"
        for r in (5, 7, 9):
            for j in range(n + 1): ws.cell(r, 2 + j).number_format = "0.0%"
        for r in (6, 8, 10, 11, 12, 13, 14, 17):
            for j in range(n + 1): ws.cell(r, 2 + j).number_format = "#,##0"
        for j in range(n + 1):
            ws.cell(15, 2 + j).number_format = "0.0"; ws.cell(16, 2 + j).number_format = "0.000"
        ws["A14"].font = BOLD
        gt, wc, rn = a("g_term", col), a("wacc", col), a("ronic", col)
        val = [("sumpv", f"Sum of PV of FCFF, years 1-{n}", f"=SUM(C17:{last}17)", "#,##0"),
               ("gused", "Terminal growth used (below WACC by at least 0.5pp)", f"=MIN({gt},{wc}-0.005)", "0.0%"),
               ("ronicu", "RONIC used (at least terminal growth)", f"=MAX({rn},B{{gused}}+0.000001)", "0.0%"),
               ("cxt", f"CapEx % of revenue in year {n} consistent with terminal reinvestment",
                f"=MAX(0,MIN(0.3,(B{{gused}}/B{{ronicu}}*{last}10+{last}11-{last}13)/{last}6))", "0.0%"),
               ("tnopat", f"Terminal NOPAT (year {n + 1})", f"={last}6*(1+B{{gused}})*{last}7*(1-{last}9)", "#,##0"),
               ("reinv", "Terminal reinvestment rate (growth / RONIC)", "=B{gused}/B{ronicu}", "0.0%"),
               ("tfcff", "Terminal FCFF", "=B{tnopat}*(1-B{reinv})", "#,##0"),
               ("tv", "Terminal value (Gordon, value-driver form)", f"=B{{tfcff}}/({wc}-B{{gused}})", "#,##0"),
               ("pvtv", "PV of terminal value", f"=B{{tv}}/(1+{wc})^({n}-0.5*{G('mid')})", "#,##0"),
               ("ev", "Enterprise value", "=B{sumpv}+B{pvtv}", "#,##0"),
               ("claims", "Less: net claims (debt, minorities, pensions, less equity inv., cash)", f"=-Assumptions!B{ref['bridge']}", "#,##0"),
               ("eq", "Equity value", "=B{ev}+B{claims}", "#,##0"),
               ("sh", "Diluted shares (m)", f"={G('shares')}", "#,##0.0"),
               ("ps", "Value per share at fiscal year end ($, not below zero)", "=MAX(0,B{eq})/B{sh}", "0.00"),
               ("pst", "Value per share today ($)", f"=B{{ps}}*(1+{G('ke')}-{G('dy')})^{G('yrs')}", "0.00"),
               ("px", "Current share price ($)", f"={G('price')}", "0.00"),
               ("vs", "Estimated value vs price", '=IFERROR(B{pst}/B{px}-1,"n/a")', "0%"),
               ("tvs", "Terminal value share of enterprise value", "=B{pvtv}/B{ev}", "0%"),
               ("exit", "Implied exit multiple (EV/EBITDA at end of explicit period)", f"=B{{tv}}*(1+{wc})^(0.5*{G('mid')})/({last}6*({last}7+{G('da')}))", "0.0x")]
        ws["A19"] = "Valuation"; ws["A19"].font = BOLD
        rows = {k: 20 + i for i, (k, *_ ) in enumerate(val)}
        for i, (k, lab, f, fmt) in enumerate(val):
            ws.cell(20 + i, 1, lab); cell = ws.cell(20 + i, 2, f.format(**rows)); cell.number_format = fmt
        for j in range(1, n + 1):                                         # CapEx path fades to the consistent year-N ratio
            L = CL(2 + j)
            ws[f"{L}12"] = f"={L}6*({G('capex')}+($B${rows['cxt']}-{G('capex')})*({L}$4-1)/MAX({n}-1,1))"
        ws[f"A{rows['pst']}"].font = BOLD; ws[f"B{rows['pst']}"].font = BOLD
        ws.column_dimensions["A"].width = 58
        for j in range(2, n + 3): ws.column_dimensions[CL(j)].width = 14
        V = rows
    # ------------------------------------------------------------ sensitivity (base)
    T = wb.create_sheet("Sensitivity")
    T["A1"] = "Base scenario: value per share today ($) by WACC and terminal growth"; T["A1"].font = Font(bold=True, size=14)
    T["A2"] = "Explicit-period cash flows are held fixed; terminal growth and WACC change the terminal value and the discounting."
    T["A4"] = "WACC \\ terminal growth"; T["A4"].font = BOLD
    ds = [-0.01, -0.005, 0, 0.005, 0.01]
    for j, dg in enumerate(ds):
        T.cell(4, 2 + j, f"={a('g_term', 'C')}+({dg})").number_format = "0.0%"; T.cell(4, 2 + j).font = BOLD
    for i, dw in enumerate(ds):
        T.cell(5 + i, 1, f"={a('wacc', 'C')}+({dw})").number_format = "0.0%"; T.cell(5 + i, 1).font = BOLD
        for j in range(5):
            gcol = CL(2 + j); w = f"$A{5+i}"
            gg = f"MIN({gcol}$4,{w}-0.005)"; rr = f"MAX(MAX({a('ronic', 'C')},{w}),{gg}+0.000001)"
            f = (f"=MAX(0,(SUMPRODUCT(Base!$C$14:${last}$14/(1+{w})^Base!$C$15:${last}$15)"
                 f"+Base!${last}$6*(1+{gg})*Base!${last}$7*(1-Base!${last}$9)*(1-{gg}/{rr})/({w}-{gg})/(1+{w})^({n}-0.5*{G('mid')}))"
                 f"-Assumptions!$B${ref['bridge']})/{G('shares')}*(1+{G('ke')}-{G('dy')})^{G('yrs')}")
            T.cell(5 + i, 2 + j, f).number_format = "0.00"
    T.column_dimensions["A"].width = 26
    # ------------------------------------------------------------ summary
    S["A1"] = f"{c.name} ({c.ticker}): AutoDCF valuation summary"; S["A1"].font = Font(bold=True, size=14)
    S["A2"] = DISC; S["A2"].alignment = Alignment(wrap_text=True); S.row_dimensions[2].height = 48; S.merge_cells("A2:E2")
    _hdr(S, 4, ["", "Bear", "Base", "Bull", "Baseline (last year repeated; static snapshot)"])
    for i, (lab, key, fmt) in enumerate((("Value per share today ($)", "pst", "0.00"), ("Enterprise value ($m)", "ev", "#,##0"),
                                         ("Terminal value share of EV", "tvs", "0%"), ("Implied exit EV/EBITDA", "exit", "0.0x"))):
        S.cell(5 + i, 1, lab)
        for sc, col in SC_COL.items():
            S[f"{col}{5+i}"] = f"={sc}!B{V[key]}"; S[f"{col}{5+i}"].number_format = fmt
    rn = D.run(c, naive)
    S["E5"] = rn["per_share_today"]; S["E6"] = rn["ev"] / 1e6; S["E7"] = rn["tv_share"]; S["E8"] = rn["implied_exit_ebitda"]
    for r_, fmt in ((5, "0.00"), (6, "#,##0"), (7, "0%"), (8, "0.0x")): S[f"E{r_}"].number_format = fmt
    S["A9"] = "Current share price ($)"; S["C9"] = f"={G('price')}"; S["C9"].number_format = "0.00"
    S["A11"] = "Year-1 revenue growth"; S["A12"] = "Year-1 EBIT margin"; S["A13"] = "WACC"; S["A14"] = "Terminal growth"
    for sc, col in SC_COL.items():
        for r_, rr in ((11, ref["g"]), (12, ref["m"]), (13, ref["wacc"]), (14, ref["g_term"])):
            S[f"{col}{r_}"] = f"=Assumptions!{col}{rr}"; S[f"{col}{r_}"].number_format = "0.0%"
    S["E11"] = naive.g[0]; S["E12"] = naive.m[0]; S["E13"] = naive.wacc; S["E14"] = naive.g_term
    for r_ in (11, 12, 13, 14): S[f"E{r_}"].number_format = "0.0%"
    S["A16"] = "How the forecast was made"; S["A16"].font = BOLD
    notes = [f"Growth and EBIT margin for the Base case come from XGBoost models (one per forecast year, 1-5) trained on annual SEC filings of {fcst_note}",
             "The baseline column repeats last year's growth and margin instead (fading to the same end points); all other inputs are identical.",
             "Bear and Bull shift the paths by the 20th and 80th percentile of out-of-sample forecast errors at each horizon for companies with a similar recent change.",
             "The Baseline column is computed outside Excel and does not update when you change assumptions.",
             "A DCF depends heavily on WACC and terminal growth: see the Sensitivity sheet. Treat results as a range, not a price target."]
    for i, t in enumerate(notes):
        S.cell(17 + i, 1, t).alignment = Alignment(wrap_text=True); S.merge_cells(start_row=17 + i, start_column=1, end_row=17 + i, end_column=5)
        S.row_dimensions[17 + i].height = 32
    S.column_dimensions["A"].width = 38
    for col in "BCDE": S.column_dimensions[col].width = 20
    wb.move_sheet("Sensitivity", offset=0)
    wb.save(path)
    wb._autodcf_rows = V
    return path, V
