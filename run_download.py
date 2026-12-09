"""Download and parse the 10-K and 10-Q data for the study sample (one EDGAR request per company gives both).

Main sample: a random draw (seed 2026) from every company that reported revenue above $100m in any calendar year
2009-2016 (SEC XBRL frames), so firms that later failed, were acquired or delisted are included.
Comparison sample (--largest): the N largest companies listed today (the order of the SEC ticker file), which is
the survivor-biased sample used in the first draft.

    python run_download.py            # main random sample (2,000 companies) + comparison sample (700); about 40 minutes
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from autodcf.edgar import fetch_company, build_universe

N_RANDOM, N_LARGEST, SEED = 2000, 700, 2026
os.makedirs("data/parsed", exist_ok=True)

uni_path = "data/universe_2009_2016.csv"
uni = pd.read_csv(uni_path) if os.path.exists(uni_path) else build_universe(uni_path)
rand = uni.sample(n=min(N_RANDOM, len(uni)), random_state=SEED)["cik"].astype(int).tolist()

tk = json.load(open("data/company_tickers.json"))
largest, seen = [], set()
for k in sorted(tk, key=int):
    c = tk[k]["cik_str"]
    if c not in seen: seen.add(c); largest.append(c)
largest = largest[:N_LARGEST]

pd.DataFrame({"cik": rand, "sample": "random"}).to_csv("data/sample_random.csv", index=False)
pd.DataFrame({"cik": largest, "sample": "largest_today"}).to_csv("data/sample_largest_today.csv", index=False)

todo = list(dict.fromkeys(rand + largest))
def job(c):
    try:
        df = fetch_company(c); return c, (0 if df is None else len(df))
    except Exception as e:
        return c, repr(e)[:80]
with ThreadPoolExecutor(3) as ex:                 # 3 workers x ~2 requests/s stays under SEC's 10 requests/s
    for i, (c, n) in enumerate(ex.map(job, todo)):
        if i % 100 == 0: print(i, len(todo), c, n, flush=True)
print("done")
