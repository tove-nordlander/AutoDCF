"""Identity check for Bloomberg IDs of delisted companies (built from historical tickers, which are sometimes reused)."""
import re
from difflib import SequenceMatcher
import pandas as pd

STOP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LLC", "PLC", "LP", "L", "P", "HOLDINGS", "HOLDING",
        "GROUP", "THE", "INTERNATIONAL", "INTL", "DE", "A", "CL", "CLASS", "NV", "SA", "AG", "TRUST", "PARTNERS"}
# verified renames / reorganisations: the Bloomberg security is the same business under a new name
KNOWN_SAME = {1459417: "2U, LLC = 2U INC", 1159281: "AlerisLife = Five Star Senior Living (renamed 2022)",
              6769: "Apache = APA Corp (holding-company reorganisation 2021)",
              # acquired companies whose own security Bloomberg renamed after the deal (same history up to the deal)
              1124941: "Beacon Roofing = QXO Building Products (acquired 2025)", 811532: "Cedar Fair = Six Flags (merger 2024, Cedar Fair the legal survivor)",
              1168054: "Cimarex = Coterra Energy Operating (acquired 2021)", 858470: "Coterra = Cabot Oil & Gas (renamed 2021)",
              225648: "Covanta = Reworld (renamed after take-private)", 1028215: "KMG Chemicals = CMC Materials KMG (acquired 2018)",
              1617898: "KLX = Boeing Distribution Services (acquired 2018)", 16099: "LUB Liquidating Trust = Luby's",
              1370702: "Quantenna = ON Semiconductor Connectivity (acquired 2019)", 1082923: "Stamps.com = Auctane (renamed after take-private)",
              1916384: "Spirit Aviation Holdings = Spirit Airlines (holding-company reorganisation 2025)", 1606268: "Via Renewables = Spark Energy (renamed 2021)", 1412347: "Westmoreland Resource Partners = Oxford Resource Partners (renamed 2015)"}


def norm(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("&", " AND "))
    return [w for w in s.split() if w not in STOP]


def same_name(sec, bbg):
    a, b = norm(sec), norm(bbg)
    if not a or not b:
        return False
    if a == b or a[:2] == b[:2] and len(a) >= 2 and len(b) >= 2:
        return True
    if a[0] == b[0] and (len(a) == 1 or len(b) == 1) and len(a[0]) >= 4:
        return True
    first = SequenceMatcher(None, a[0], b[0]).ratio()
    return first >= 0.8 and SequenceMatcher(None, " ".join(a), " ".join(b)).ratio() >= 0.75


def id_check(bolag):
    """One row per company: ok (bool) and reason. Listed-today companies use today's ticker and pass."""
    rows = []
    for _, r in bolag.iterrows():
        cik = int(r["CIK"]); listed = str(r["Noterad idag"]).strip() == "Ja"
        bid, nm, st = r.get("Bloomberg-ID (FYLL I)"), r.get("Namn enligt Bloomberg"), r.get("Status enligt Bloomberg")
        if pd.isna(bid) or str(bid).strip() == "":
            ok, why = False, "no Bloomberg ID"
        elif str(nm).startswith("#N/A") or pd.isna(nm):
            ok, why = False, "invalid security"
        elif listed:
            ok, why = True, "listed today"
        elif cik in KNOWN_SAME:
            ok, why = True, "known rename: " + KNOWN_SAME[cik]
        elif same_name(r["Namn (SEC)"], nm):
            ok, why = True, "name match"
        else:
            ok, why = False, "different company (ticker reused)"
        rows.append({"cik": cik, "id_ok": ok, "id_reason": why, "bbg_name": nm, "bbg_status": st})
    return pd.DataFrame(rows)
