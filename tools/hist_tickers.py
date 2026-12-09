import re, time, json, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
UA = {"User-Agent": "AutoDCF capstone research autodcf.research@gmail.com"}
p = pd.read_csv("data/panel.csv", index_col=0, parse_dates=["filed", "end"])
last = p.sort_values("filed").groupby("cik").tail(1)[["cik", "name", "accn", "filed", "end", "tickers", "listed_today"]]
first = p.groupby("cik")["end"].min().rename("first_fy_end")
def job(row):
    url = f"https://www.sec.gov/Archives/edgar/data/{int(row.cik)}/{row.accn.replace('-', '')}/index.json"
    for i in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=30); time.sleep(0.25)
            if r.ok:
                names = [x["name"] for x in r.json()["directory"]["item"]]
                for n in names:
                    m = re.match(r"^([a-z][a-z0-9.]{0,5})-(\d{8})(_htm)?\.xml$", n)
                    if m: return int(row.cik), m.group(1).upper()
                return int(row.cik), ""
        except Exception:
            time.sleep(2)
    return int(row.cik), ""
with ThreadPoolExecutor(3) as ex:
    out = dict(ex.map(job, [r for _, r in last.iterrows()]))
last["hist_ticker"] = last.cik.map(out)
last = last.join(first, on="cik")
last.to_csv("data/company_list_bloomberg.csv", index=False)
print(len(last), "found hist ticker:", (last.hist_ticker != "").mean().round(3),
      "| delisted with hist ticker:", (last[~last.listed_today].hist_ticker != "").mean().round(3))
