"""Bloomberg data-request workbook (run after run_study_mh.py):  python tools/build_bloomberg_template.py

Sheet Konsensus: one row per company-year for which the study has an out-of-sample ML forecast. Each row fetches analyst
consensus (BEst) on the day BEFORE the 10-K was filed, the same information date as the ML forecast, so the comparison is
like for like. Sheet Kurser_*: monthly prices and market values for every company, including delisted ones (Yahoo has none).
Swedish instructions on the first sheet. Formulas only work on a Bloomberg terminal (Excel add-in); elsewhere they show #NAME?.
"""
import os, sys, pandas as pd, numpy as np
FOCUS = "--konsensus" in sys.argv     # consensus-focused version: test period only, 5 fields, prices only for delisted companies
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as L
from openpyxl.comments import Comment
from openpyxl.worksheet.datavalidation import DataValidation

F = "Arial"
H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="14213D")
B = Font(name=F, bold=True); N = Font(name=F); BLUE = Font(name=F, color="0000FF"); GREEN = Font(name=F, color="008000")
T = Font(name=F, bold=True, size=14); SUB = Font(name=F, bold=True, size=11)
Y = PatternFill("solid", fgColor="FFFF00"); WR = Alignment(wrap_text=True, vertical="top")

panel = pd.read_csv("data/panel.csv", index_col=0, parse_dates=["filed", "end"])
res = pd.read_csv("data/res_mh.csv", index_col=0)
VALID, HOLD = range(2014, 2018), range(2018, 2026)
co = pd.read_csv("data/company_list_bloomberg.csv") if os.path.exists("data/company_list_bloomberg.csv") else None
first = panel.groupby("cik")["end"].min()
last = panel.sort_values("filed").groupby("cik").tail(1).set_index("cik")
comp = pd.DataFrame({"cik": last.index, "name": last["name"].values, "listed": last["listed_today"].astype(bool).values,
                     "ticker": last["tickers"].fillna("").astype(str).str.split(",").str[0].values,
                     "first_end": first.reindex(last.index).values, "last_filed": last["filed"].values, "fy_month": last["end"].dt.month.values})
if co is not None:
    comp = comp.merge(co[["cik", "hist_ticker"]], on="cik", how="left")
else:
    comp["hist_ticker"] = ""
comp["hist_ticker"] = comp["hist_ticker"].fillna("")
comp = comp.sort_values(["listed", "name"], ascending=[False, True]).reset_index(drop=True)
crow = {int(c): i + 2 for i, c in enumerate(comp.cik)}

rows = panel.loc[res.index][["cik", "name", "end", "filed", "revenue", "ebit", "listed_today", "year"]].copy()
rows["date"] = rows["filed"] - pd.Timedelta(days=1)
rows["prio"] = np.where(rows.year.isin(HOLD) & rows.listed_today.astype(bool), 1, np.where(rows.year.isin(HOLD), 2, 3))
rows = rows.sort_values(["prio", "cik", "end"]).reset_index()
if FOCUS:
    rows = rows[rows.prio <= 2].reset_index(drop=True)
    comp = comp[comp.cik.isin(rows.cik)].reset_index(drop=True)
wb = Workbook()

# ------------------------------------------------------------------ Parametrar
P = wb.active; P.title = "Parametrar"
P["A1"] = "Parametrar för alla Bloomberg-formler"; P["A1"].font = T
P["A2"] = "Gula celler är indata. Om ett fältnamn är fel i FLDS: ändra det här, så uppdateras alla flikar."; P["A2"].font = N
par = [("Konsensus omsättning", "BEST_SALES", "Konsensus (medel) för omsättning. Standardfält."),
       ("Konsensus EBIT", "BEST_EBIT", "Ofta justerat (inte GAAP): jämför med försiktighet."),
       ("Antal estimat, omsättning", "BEST_SALES_NUMEST", "Antal analytiker bakom omsättningskonsensus (bekräftat i FLDS)."),
       ("Periodslut som FY1 avser", "BEST_PERIOD_END_DATE", "Slutdatum för det räkenskapsår konsensus avser (kontroll att rätt år hämtas)."),
       ("Override-fält", "BEST_FPERIOD_OVERRIDE", "Väljer vilket räkenskapsår konsensus avser."),
       ("FY1 (används inte längre)", "1FY", "Ersatt av absolut räkenskapsår per rad (kolumnerna längst till höger på Konsensus), eftersom 1FY i BDH räknas från dagens datum."),
       ("FY2 (används inte längre)", "2FY", ""), ("FY3 (används inte längre)", "3FY", ""),
       ("Kurs", "PX_LAST", "Stängningskurs."), ("Börsvärde", "CUR_MKT_CAP", "Börsvärde (normalt i miljoner)."),
       ("Totalavkastningsindex", "TOT_RETURN_INDEX_GROSS_DVDS", "Avkastning inklusive utdelningar."),
       ("Startdatum kurser", "20080101", "ÅÅÅÅMMDD (ett år före första prognosen, för 12-månadersavkastning)."),
       ("Slutdatum kurser", "20261130", "ÅÅÅÅMMDD.")]
for i, (a, b, c) in enumerate(par):
    r = 4 + i; P.cell(r, 1, a).font = B; x = P.cell(r, 2, b); x.font = BLUE; x.fill = Y; P.cell(r, 3, c).font = N
P.column_dimensions["A"].width = 30; P.column_dimensions["B"].width = 32; P.column_dimensions["C"].width = 100
PR = {k: f"Parametrar!$B${4 + i}" for i, k in enumerate(["sales", "ebit", "numest", "pend", "ovr", "fy1", "fy2", "fy3", "px", "mcap", "tri", "start", "end"])}

# ------------------------------------------------------------------ Bolag
C = wb.create_sheet("Bolag", 0)
hdr = ["CIK", "Namn (SEC)", "Noterad idag", "Ticker idag", "Historisk ticker (XBRL)", "Första räkenskapsår", "Senaste 10-K",
       "Räkenskapsår slutar (månad)", "Bloomberg-ID (FYLL I)", "Namn enligt Bloomberg", "Status enligt Bloomberg", "Kontroll"]
for j, h in enumerate(hdr, 1):
    c = C.cell(1, j, h); c.font = H; c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical="center")
for i, r in comp.iterrows():
    k = i + 2
    vals = [int(r.cik), r["name"], "Ja" if r.listed else "Nej", r.ticker, r.hist_ticker, pd.Timestamp(r.first_end).date(),
            pd.Timestamp(r.last_filed).date(), int(r.fy_month)]
    for j, v in enumerate(vals, 1):
        x = C.cell(k, j, v); x.font = N
        if j in (6, 7): x.number_format = "yyyy-mm-dd"
    idc = C.cell(k, 9, f"{r.ticker} US Equity" if r.ticker else None); idc.font = BLUE; idc.fill = Y
    C.cell(k, 10, f'=IF(I{k}="","",BDP(I{k},"NAME"))').font = N
    C.cell(k, 11, f'=IF(I{k}="","",BDP(I{k},"MARKET_STATUS"))').font = N
    C.cell(k, 12, f'=IF(OR(I{k}="",J{k}=""),"",IF(ISNUMBER(SEARCH(LEFT(B{k},6),J{k})),"OK","KONTROLLERA"))').font = N
C.freeze_panes = "C2"; C.auto_filter.ref = f"A1:L{len(comp) + 1}"; C.row_dimensions[1].height = 42
for j, w in enumerate([10, 38, 11, 12, 16, 14, 14, 12, 24, 34, 14, 14], 1): C.column_dimensions[L(j)].width = w
C["I1"].comment = Comment("Noterade bolag är förifyllda. Avnoterade: sök namnet eller den historiska tickern i Bloomberg, välj aktien med "
                          "status Delisted/Acquired och skriv in dess ID, t.ex. 'ABC US Equity' eller '1234567D US Equity'.", "AutoDCF")

# ------------------------------------------------------------------ Konsensus (one row per company-year, date = day before the 10-K)
K = wb.create_sheet("Konsensus", 1)
FIELDS = [("Omsättning FY1", "sales", "fy1"), ("Omsättning FY2", "sales", "fy2"), ("Omsättning FY3", "sales", "fy3"),
          ("EBIT FY1", "ebit", "fy1"), ("EBIT FY2", "ebit", "fy2"), ("Antal estimat FY1", "numest", "fy1"), ("Periodslut FY1", "pend", "fy1")]
if FOCUS:
    FIELDS = [f for f in FIELDS if f[0] not in ("Omsättning FY3", "EBIT FY2")]
kh = ["Prioritet", "CIK", "Namn", "Räkenskapsår slut (senaste 10-K)", "10-K inlämnad", "Konsensusdatum (dagen före)",
      "Faktisk omsättning senaste år ($m)", "Faktisk EBIT senaste år ($m)", "Bloomberg-ID"] + [f[0] for f in FIELDS] + ["Konsensustillväxt FY1 (kontroll)"]
LASTF = 9 + len(FIELDS); CHK = LASTF + 1; YC1, YC2 = CHK + 1, CHK + 2      # absolute fiscal-year overrides, e.g. "2019Y"
kh += ["FY1 (räkenskapsår)", "FY2 (räkenskapsår)"]
for j, h in enumerate(kh, 1):
    c = K.cell(1, j, h); c.font = H; c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical="center")
def bdh(idcol, r, field, ovr=None):
    # ABSOLUTE fiscal year per row: a relative "1FY" is resolved from today's date in BDH, not from the historical date
    o = f',{PR["ovr"]},{ovr}' if ovr else ""
    return f'=IF(${idcol}{r}="","",BDH(${idcol}{r},{field},$F{r},$F{r}{o},"Fill","P","Days","A","Dts","H"))'
for i, x in rows.iterrows():
    k = i + 2
    vals = [int(x.prio), int(x.cik), x["name"], x.end.date(), x.filed.date(), x.date.date(), x.revenue / 1e6,
            (x.ebit / 1e6) if pd.notna(x.ebit) else None]
    for j, v in enumerate(vals, 1):
        c = K.cell(k, j, v); c.font = N
        if j in (4, 5, 6): c.number_format = "yyyy-mm-dd"
        if j in (7, 8): c.number_format = "#,##0"
    K.cell(k, 9, f'=INDEX(Bolag!$I:$I,MATCH($B{k},Bolag!$A:$A,0))&""').font = GREEN
    fy1 = (pd.Timestamp(x.end) + pd.Timedelta(days=365)).year                       # fiscal year after the last 10-K
    K.cell(k, YC1, f"{fy1}Y").font = N; K.cell(k, YC2, f"{fy1 + 1}Y").font = N
    for j, (lab, fld, ov) in enumerate(FIELDS, 10):
        c = K.cell(k, j, bdh("I", k, PR[fld], f"${L(YC1)}{k}" if ov == "fy1" else f"${L(YC2)}{k}")); c.font = N
        c.number_format = "yyyy-mm-dd" if fld == "pend" else "#,##0"
    c = K.cell(k, CHK, f'=IFERROR(J{k}/G{k}-1,"")'); c.number_format = "0.0%"; c.font = N
K.freeze_panes = "D2"; K.auto_filter.ref = f"A1:{L(YC2)}{len(rows) + 1}"; K.row_dimensions[1].height = 54
for j, w in enumerate([9, 10, 34, 13, 12, 13, 14, 14, 22] + [14] * len(FIELDS) + [13, 11, 11], 1): K.column_dimensions[L(j)].width = w
K[f"{L(CHK)}1"].comment = Comment("Kontroll: ska ligga nära bolagets tillväxt. Värden runt -100% eller +100 000% betyder att enheten skiljer sig "
                          "(Bloomberg anger normalt miljoner) eller att FY1 avser fel år.", "AutoDCF")

# ------------------------------------------------------------------ monthly prices (two columns per company)
BROW = {int(c): i + 2 for i, c in enumerate(comp.cik)}     # row of each company on the Bolag sheet

def price_sheet(title, field, note):
    S = wb.create_sheet(title)
    S["A1"] = note; S["A1"].font = SUB
    S["A2"] = "Rad 3: CIK. Rad 4: Bloomberg-ID (från fliken Bolag). Rad 5: namn. Rad 6 och nedåt: datum och värde."; S["A2"].font = N
    for i, r in comp.iterrows():
        k = BROW[int(r.cik)]; cd, cv = 1 + 2 * i, 2 + 2 * i
        S.cell(3, cd, "CIK").font = B; S.cell(3, cv, f"=Bolag!A{k}").font = GREEN
        S.cell(4, cd, "ID").font = B; S.cell(4, cv, f"=Bolag!I{k}").font = GREEN
        S.cell(5, cd, "Namn").font = B; S.cell(5, cv, f"=Bolag!B{k}").font = GREEN
        S.cell(6, cd, f'=IF({L(cv)}4="","",BDH({L(cv)}4,{field},{PR["start"]},{PR["end"]},"Per","M","Fill","P","Days","A"))').font = N
        S.column_dimensions[L(cd)].width = 11; S.column_dimensions[L(cv)].width = 14
    S.freeze_panes = "A6"
if FOCUS:                                    # listed companies already have Yahoo prices: Bloomberg only for the delisted
    all_comp = comp; comp = comp[~comp.listed].reset_index(drop=True)
    price_sheet("VALFRI_Börsvärde_Mån", PR["mcap"], "VALFRITT: börsvärde per månad, bara avnoterade bolag (noterade har vi från Yahoo)")
    price_sheet("VALFRI_TotAvk_Mån", PR["tri"], "VALFRITT: totalavkastningsindex per månad, bara avnoterade bolag")
    comp = all_comp
else:
    price_sheet("Börsvärde_Mån", PR["mcap"], "Börsvärde per månad (för EV/omsättning och storlek, även för avnoterade bolag)")
    price_sheet("TotAvk_Mån", PR["tri"], "Totalavkastningsindex per månad (för 12-månadersavkastning och volatilitet)")
    price_sheet("Kurs_Mån", PR["px"], "Kurs per månad (kontroll)")

# ------------------------------------------------------------------ Instruktioner
I = wb.create_sheet("Instruktioner", 0)
I.column_dimensions["A"].width = 4; I.column_dimensions["B"].width = 125
n1, n2, n3 = (rows.prio == 1).sum(), (rows.prio == 2).sum(), (rows.prio == 3).sum()
lines = [
 ("T", "AutoDCF: datahämtning från Bloomberg"),
 ("", f"Mallen hämtar (1) analytikerkonsensus för {len(rows):,} bolagsår, var och en på dagen före bolagets 10-K, alltså samma dag som "
      f"ML-prognosen görs, och (2) månadsvis börsvärde och totalavkastning för alla {len(comp):,} bolag, även avnoterade, som Yahoo saknar. "
      f"Konsensus är det viktigaste. Kurserna behövs för att testa kursvariablerna utan survivorship bias."),
 ("H", "Innan du börjar"),
 ("1", "Logga in på en Bloomberg-terminal och öppna Excel. Fliken 'Bloomberg' ska finnas i menyraden; annars: 'Install Office Add-ins' från Startmenyn."),
 ("2", "Spara en kopia lokalt (Arkiv > Spara som). Utanför Bloomberg visar formlerna #NAME?, vilket är normalt."),
 ("3", "Stäng av automatisk uppdatering medan du arbetar (Bloomberg-fliken > Refresh > inaktivera auto-refresh; namnet varierar mellan versioner)."),
 ("H", "Steg 1: kontrollera fältnamnen (5 minuter)"),
 ("4", "Skriv FLDS <GO> och sök fälten på fliken Parametrar. BEST_SALES, BEST_EBIT, PX_LAST, CUR_MKT_CAP och TOT_RETURN_INDEX_GROSS_DVDS är standardfält."),
 ("5", "Två fält är markerade OSÄKERT (antal estimat och periodslut för FY1). Hitta rätt namn i FLDS och skriv in dem i de gula cellerna på Parametrar."),
 ("6", "Testa i en tom cell (svenska/spanska Excel: semikolon): =BDH(\"ABT US Equity\";\"BEST_SALES\";\"2019-02-21\";\"2019-02-21\";\"BEST_FPERIOD_OVERRIDE\";\"2019Y\";\"Fill\";\"P\";\"Days\";\"A\";\"Dts\";\"H\"). "
       "Du ska få cirka 31 900 (Abbotts omsättning 2019 i miljoner dollar). Varje rad på Konsensus frågar efter ett ABSOLUT räkenskapsår (t.ex. 2019Y), eftersom 1FY räknas från dagens datum."),
 ("H", "Steg 2: Bloomberg-ID för avnoterade bolag (fliken Bolag, kolumn I)"),
 ("7", "Noterade bolag är förifyllda. Kolumn J och K visar namn och status enligt Bloomberg och kolumn L säger OK eller KONTROLLERA. Filtrera på KONTROLLERA och rätta."),
 ("8", "Avnoterade bolag (kolumn C = Nej): kolumn E visar tickern från bolagets senaste årsredovisning. Sök namnet eller den gamla tickern i Bloomberg, välj aktien "
       "med status Delisted eller Acquired och skriv in dess ID, ofta på formen '1234567D US Equity'."),
 ("9", "Snabbt första försök: skriv =E2&\" US Equity\" i kolumn I för avnoterade bolag och kopiera nedåt. Lita bara på rader där kolumn L = OK; den gamla tickern kan ha tagits över av ett annat bolag."),
 ("H", "Steg 3: hämta konsensus (fliken Konsensus)"),
 ("10", f"Raderna är sorterade efter prioritet: 1 = testperioden 2018–2025, bolag som är noterade idag ({n1:,} rader); 2 = testperioden, avnoterade bolag ({n2:,})"
        + (f"; 3 = valideringsåren 2014–2017 ({n3:,})" if n3 else "") + ". Börja med prioritet 1. Bolagsår utan Bloomberg-ID hoppas över automatiskt."),
 ("11", f"Markera kolumnerna J–{L(LASTF)} för de rader du vill hämta och välj Bloomberg > Refresh > 'Refresh Selected'. Hämta gärna 1 000–2 000 rader i taget."),
 ("12", f"Kontrollera kolumn {L(CHK)} (konsensustillväxt): den ska ligga i samma storleksordning som bolagets tillväxt. Värden nära -100% eller väldigt stora tal betyder fel enhet eller fel räkenskapsår."),
 ("13", f"Kolumn {L(LASTF)} (periodslut FY1) ska vara ungefär ett år efter kolumn D. Om den är samma som kolumn D har Bloomberg ännu inte rullat FY1, och då avser FY2 det år vi vill ha. Jag hanterar det i analysen, men det är bra att veta."),
 ("H", "Steg 4: hämta kurser" + (" (VALFRITT, bara om tid finns över)" if FOCUS else " (flikarna Börsvärde_Mån, TotAvk_Mån, Kurs_Mån)")),
 ("14", ("Flikarna VALFRI_* innehåller bara avnoterade bolag, eftersom vi redan har kurser för noterade bolag från Yahoo. Markera rad 6 och välj 'Refresh Selected'. "
         "Konsensus är viktigare: gör detta sist.") if FOCUS else
        "Markera rad 6 på en flik i taget och välj 'Refresh Selected'. Börsvärde och totalavkastning är viktigast; Kurs_Mån är bara en kontroll och kan hoppas över."),
 ("15", "Bloomberg har en daglig datagräns per användare. Kursflikarna är stora (cirka 220 månader per bolag). Vid meddelande om datagräns: spara och fortsätt dagen efter eller på en annan terminal."),
 ("H", "Steg 5: spara och skicka"),
 ("16", "När en flik är klar: markera hela fliken, kopiera och klistra in som värden. Spara som .xlsx och ladda upp filen i chatten. Ändra inte radernas eller kolumnernas ordning."),
 ("17", "Flikar du inte hann med kan du lämna tomma. Skriv gärna vilka fältnamn du ändrade på Parametrar."),
 ("H", "Vad datan används till"),
 ("", "Konsensus: ML, naiv prognos, avtoning och analytiker jämförs på exakt samma bolagsår och samma informationsdatum, med samma felmått och parvisa test. "
      "Omsättningstillväxt är huvudmåttet; EBIT-konsensus är ofta justerad och jämförs med försiktighet. Antal estimat visar täckningen och gör det möjligt "
      "att testa en kombination av ML och konsensus."),
 ("", "Kurser: kursvariablerna (12-månadersavkastning, volatilitet, EV/omsättning) för alla bolag, även avnoterade, så att testet av dem inte bara gäller överlevande bolag."),
 ("H", "Teckenförklaring"),
 ("Y", "Gul cell med blå text: indata du kan ändra (Bloomberg-ID och parametrar)."),
 ("G", "Grön text: länk till en annan flik. Svart text: formel eller data."),
]
r = 1
for kind, text in lines:
    if kind == "T": I.cell(r, 2, text).font = T
    elif kind == "H": r += 1; I.cell(r, 2, text).font = SUB
    elif kind == "Y": c = I.cell(r, 2, text); c.font = BLUE; c.fill = Y
    elif kind == "G": I.cell(r, 2, text).font = GREEN
    else:
        if kind: I.cell(r, 1, int(kind)).font = B
        c = I.cell(r, 2, text); c.font = N; c.alignment = WR
        I.row_dimensions[r].height = 15 * max(1, -(-len(text) // 140))
    r += 1
wb.active = 0
os.makedirs("outputs", exist_ok=True)
wb.save("outputs/AutoDCF_Bloomberg_konsensus.xlsx" if FOCUS else "outputs/AutoDCF_Bloomberg_datamall.xlsx")
print("saved:", len(comp), "companies,", len(rows), "company-years (priority 1/2/3:", n1, n2, n3, ")")
