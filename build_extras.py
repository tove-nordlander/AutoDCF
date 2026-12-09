"""Step 2: quarterly (10-Q), market and macro features at each 10-K filing date -> data/extras.csv.
10-Q facts come from the EDGAR download (data/quarterly); prices from Yahoo Finance (data/prices.csv.gz, only companies that
are still listed: price variables are therefore missing for delisted companies, see run_study_ext.py).
Runs offline on the saved prices; `python build_extras.py --download` also fetches prices for tickers not yet saved."""
import json, sys, numpy as np, pandas as pd
from autodcf.panel import load_panel
from autodcf import extras as X
panel = load_panel()
tk = json.load(open("data/company_tickers.json"))
tmap = {}
for v in tk.values(): tmap.setdefault(int(v["cik_str"]), v["ticker"])      # first listing per CIK = the main share class
ciks = sorted(panel.cik.unique())
print("companies", len(ciks), "with ticker", sum(c in tmap for c in ciks), flush=True)
q = X.quarterly_features(panel); print("quarterly done", q.notna().mean().round(2).to_dict(), flush=True)
prices = X.fetch_prices(sorted({tmap[c] for c in ciks if c in tmap}), download="--download" in sys.argv)   # offline by default
print("prices", prices.ticker.nunique(), flush=True)
macro = X.fetch_macro(); print("macro", macro.index.min(), macro.index.max(), flush=True)
m = X.market_features(panel, prices, tmap); mc = X.macro_features(panel, macro)
ex = pd.concat([q, m, mc], axis=1)
ex["_cik"], ex["_end"] = panel["cik"], panel["end"]                 # keys: checked when the file is joined to the panel
ex.to_csv("data/extras.csv")
print(ex.notna().mean().round(2).to_string()); print(ex.describe().T.round(3).to_string())
