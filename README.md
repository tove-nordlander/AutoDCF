# AutoDCF

**Can machine-learning forecasts of revenue growth and operating margin improve a transparent discounted-cash-flow (DCF) valuation, and can a beginner understand and edit the result?**

Capstone project, *AI for Finance* (MiF AG-2), IE University. Project type A: free application (industry focus).

Author: Tove Rosenmüller Nordlander · Repository: https://github.com/tove-nordlander/AutoDCF

AutoDCF reads annual (10-K) and quarterly (10-Q) filings from SEC EDGAR, forecasts revenue growth and EBIT margin **one to five years ahead** with machine learning, and feeds the forecasts into an FCFF DCF (5 or 10 years, mid-year discounting, company-specific terminal value, full equity bridge) with Bear / Base / Bull ranges. It adds a reverse DCF, an implied exit multiple, peer multiples with a football field, a rule-based method selector and an Excel model whose cells are live formulas. A web app explains every assumption in plain English.

> **Educational tool, not investment advice.** Valuations are estimates from simple models and historical data. They are not predictions or price targets, and investing involves risk.

## What is in this repository (and what runs)

This repository is the complete public package: code, tests, the notebook, the parsed SEC filings, quarterly facts, prices and macro series in `data/`, and every result in `outputs/`. After `pip install -r requirements.txt` every historical study step below recomputes from the included data files without internet, and a clean run from an empty folder reproduces every recomputable result file exactly. The `data/` folder is required: a copy with code only cannot run the study or train the app's models. Results based on licensed Bloomberg data are included as saved results in `outputs/`; the Bloomberg workbooks themselves are not public (see *Licensed data* below). The live app needs internet for current prices, beta, peers, today's consensus and new filings.

**Publishing with Git** (the web uploader limits single files to 25 MB, and `data/prices.csv.gz` is larger, so use Git):

```bash
cd AutoDCF                      # the unzipped folder
git init && git add . && git commit -m "AutoDCF capstone"
git branch -M main
git remote add origin https://github.com/tove-nordlander/AutoDCF.git
git push -u origin main
git clone https://github.com/tove-nordlander/AutoDCF.git ../AutoDCF-check && cd ../AutoDCF-check && pip install -r requirements.txt && pytest -q   # check the published version
```

`.gitignore` already excludes the licensed Bloomberg files.

## Design choices that protect the evidence

* **Reduced survivorship bias:** the sample is a random draw (seed 2026) of 2,000 of the 4,381 companies that reported revenue above $100m in any year 2009-2016 (SEC XBRL frames). Panel: 13,614 company-years, 1,541 US non-financial companies; 60% are absent from SEC's current ticker list (acquired, merged or delisted). It is a historical SEC cohort: chosen with hindsight about which companies reported in 2009-2016, and long-horizon tests need later filings, so companies that stopped reporting are under-represented at long horizons.
* **Point in time:** every feature uses only filings made before the forecast date (the 10-K filing date); restatements cannot leak back.
* **Fixed selection rule:** every choice (model, feature set, nowcast rule) is made by a rule in the code on the validation years 2014-2017; the holdout years 2018-2025 are only reported.
* **Point-in-time calibration:** Bear/Bull ranges, conformal intervals and learned consensus weights for a test year use only earlier forecasts whose outcome had already been filed when that year's first forecast was made.
* **No look-ahead through missing data:** Yahoo has prices only for companies that are still listed. A model that sees price variables is therefore trained and tested only on companies with prices, otherwise "no price data" would reveal a later delisting.
* **No circularity by default:** the app's forecasts use filings only. Price variables are an optional switch, because with the price as an input, comparing the DCF value with the price becomes partly circular.

## Main findings (holdout 2018-2025, reproduced by the scripts below)

* **One year ahead (nine models):** XGBoost lowers the growth MAE from 18.1 pp (repeat last year) to 13.4 pp, better in 8 of 8 years, and beats OLS and Ridge (p = 0.028 and 0.044). Tuning made no reliable difference (untuned XGBoost 13.2 pp, p = 0.146), so the multi-horizon models and the app use fixed parameters. Ridge does not see the industry code, so the gap to Ridge mixes non-linearity and industry effects.
* **Feature blocks:** chosen by the rule on the validation years: `+quarterly+macro` (validation score 1.9422 against 1.9472 for the quarterly block alone). One-year growth MAE 12.5 pp on the holdout, better than the base features in all 8 years (p = 0.004); the quarterly block alone would have scored 12.4 pp, so a validation difference this small is noise.
* **Price variables (listed companies only):** 11.7 to 11.1 pp one year ahead. Off by default (circularity).
* **One to five years ahead:** machine learning beats last year fading at years 1-3 (year 3: 14.9 vs 16.6 pp) and gives the lowest error in cumulative revenue at every horizon (year 5: 0.27 vs 0.29 for the year-1 forecast fading and 0.39 for last year fading). For single-year growth from year 3, a straight-line fade of the year-1 forecast is as good.
* **Valuation, year-1 forecast:** against a DCF computed with the realised next-year outcome (common WACC 8%, terminal growth 2.5%), the median absolute log distance falls from 0.22 (repeat last year) to 0.17; the ML value is closer in 63% of company-years and in 8 of 8 years.
* **Valuation, five-year paths:** all forecasts are far from the realised-input value (median absolute log distance 0.42-0.45); the ML paths are slightly better than last year fading (company-bootstrap interval [-0.072, -0.003], 3 of 4 years) and no better than the year-1 ML forecast fading.
* **Ranges (point in time):** Bear/Bull use out-of-sample error quantiles, and each forecast is judged with quantiles from errors whose outcome was filed before it was made. Year 1: 59% of revenue outcomes inside the 20-80 range (n = 4,682); Year 2: 54% of revenue outcomes inside the 20-80 range (n = 3,857); Year 3: 56% of revenue outcomes inside the 20-80 range (n = 2,493); Year 4: 49% of revenue outcomes inside the 20-80 range (n = 667) (target 60%). Five-year ranges cannot be tested point in time within the sample (the first five-year forecasts are from 2018), so the five-year Bear-Bull values are scenario ranges.
* **What moves a DCF value (median):** the Bear-Bull forecast range 89%, ML instead of a fade 21%-23%, one standard error of beta 20%, WACC ±1 pp 18%, terminal growth ±1 pp 1% (for most companies new investment earns close to its cost of capital, so growth adds little value).
* **Terminal growth:** company history does not predict long-run growth. Reinvestment (including acquisitions and operating working capital) x return on capital explains under 2% of the variation in revenue growth over the next five years, and its error (8.0-9.3 pp) is larger than that of a constant 2.5% (6.8 pp). Terminal growth is therefore economy-wide (2.5%, editable); the company-specific part is the return on new capital, which sets how much must be reinvested.
* **Nowcast of the current year (app):** once 10-Qs filed after the 10-K exist, year 1 uses them (rule chosen on 2014-2017, tested on 2018-2025, 500 companies). On the same company-years, the year-1 growth error falls from 11.9 to 7.2 pp after 6 months and from 12.4 to 4.5 pp after 9 months; the margin error from 6.7 to 6.0, 6.8 to 4.8 and 6.8 to 2.4 pp after 3, 6 and 9 months.
* **Against analyst consensus (Bloomberg BEst, same company-years, consensus taken the day before each 10-K):** on 3,952 holdout company-years consensus forecasts next-year revenue growth better than the model (MAE 9.7 vs 11.7 pp; repeat last year 17.2 pp), probably through management guidance. Combining the two did not beat consensus. 16% of company-years (48% of later-delisted firms) have no consensus; there the model cuts the error from 22.7 to 16.8 pp.
* **Longer horizons against consensus (FY3-FY5 from Bloomberg, consensus taken the day before the 10-K):** consensus has the lower cumulative-revenue error at every horizon, because its early edge carries over; the gap varies between 1.8 and 3.2 points (|log| error ML vs consensus: year 1 10.9 vs 9.1%, year 5 26.5 vs 24.0%, n = 3,953 to 613). For the growth of a single later year the two are close: year 3 14.6 vs 14.1 pp, year 4 12.1 vs 13.1, year 5 9.4 vs 10.2 (year-level p = 0.38, 0.19, 0.05). Long-range consensus is thin (median 1 analyst for FY5).
* **Consensus in the app:** when analysts cover a company, revenue growth in years 1-2 follows today's consensus (Yahoo Finance; aligned to the last 10-K, otherwise not used) and the model takes over from year 3; Bear/Bull for revenue use the measured errors of that path. Switch in the sidebar.
* **Portfolio test (2018-2026, including delisted companies):** monthly long-short quintiles, 20 bp per one-way trade; membership is decided with formation-date data, a missing next-month return counts as 0% (this affects about 0.6 held positions a month; assuming -100% instead gives the ML-based DCF a net Sharpe of 0.09), turnover is measured against drifted weights and t-statistics use Newey-West errors. Delisted companies use Bloomberg market values and total returns (155 companies with a checked ID, about 49 of 475 stocks a month); listed ones use Yahoo. No statistically reliable positive net premium under either missing-return assumption (the -100% sensitivity changes returns only; turnover and costs are kept from the base case): net Sharpe -0.22 for the ML-based DCF (t = -0.71, max drawdown -40%, turnover 41% a month), -0.59 for the naive DCF, -0.95 for the earnings yield and -0.11 for the forecast revision; none of the DCF signals differs significantly from zero. Survivors only (outputs/backtest_survivors.json): ML DCF -0.16, naive -0.54, earnings yield -1.04.

## Demo check: Home Depot equity bridge

The inputs the app uses for Home Depot were reconciled to the XBRL tags of its 10-K for the year ended 1 February 2026 (filed 18 March 2026):

| Input | App | 10-K tags |
|---|---|---|
| Debt | $55,772m | long-term debt and finance leases, non-current $46,341m + current $4,967m (together = `DebtAndCapitalLeaseObligations` $51,308m) + commercial paper $4,464m; operating leases excluded (ASC 842, cost already in EBIT) |
| Cash | $1,389m | `CashAndCashEquivalentsAtCarryingValue` $1,389m; no short-term investments or restricted cash reported |
| Shares | 998m | 996m outstanding x diluted/basic ratio 995/993 |
| Minorities, pension deficit, equity investments | 0 | none reported |
| Operating working capital | 6.1% of revenue | ($34,391m - $1,389m) - ($32,424m - $4,967m - $4,464m) = $10,009m |
| CapEx path | 2.2% -> 3.1% of revenue | fades to the terminal reinvestment level; the 0-30% bounds do not bind |

## Run the web app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the address Streamlit prints (normally http://localhost:8501), type a US ticker (for example `WMT`, `KO`, `HD`) and press Enter. Prices, beta and the risk-free rate come from Yahoo Finance; filings from SEC EDGAR (a new company is downloaded on first use and cached in `data/parsed/` and `data/quarterly/`).

**SEC fair-access policy:** set your own contact address before downloading: `export SEC_USER_AGENT="AutoDCF research your.name@example.com"`.

## Reproduce the study

The repository includes the parsed filings, quarterly facts, prices and macro series, so every historical study step runs without internet (about 10 minutes in total on two CPU cores).

```bash
python run_study.py               # 1. panel + one-year comparison of nine models, tuning, conformal intervals, robustness
python build_extras.py            # 2. latest-quarter, market and macro features at each filing date
python run_study_ext.py           # 3. pre-registered choice of feature blocks; price variables on listed companies
python run_study_mh.py            # 4. one-to-five-year forecasts, Bear/Bull quantiles and their coverage, SHAP
python run_valuation_study.py     # 5. perfect-foresight valuation tests, what moves a DCF value
python run_backtest.py data/AutoDCF_Bloomberg_konsensus_filled.xlsx   # 6. long-short portfolio test (without the licensed file: survivors only, saved as outputs/backtest_survivors.json)
python run_study_terminal.py      # 7. does reinvestment x ROIC predict long-run growth? (terminal growth)
python run_study_consensus.py data/AutoDCF_Bloomberg_konsensus_filled.xlsx data/AutoDCF_Bloomberg_FY3_FY5_filled.xlsx   # 8. ML vs analyst consensus, 1-5 years
python run_study_nowcast.py       # 9. year-1 nowcast from 10-Qs (saved year-to-date facts in data/quarterly_ytd)
python tools/readme_results.py    # 10. rewrite the README's result bullets from outputs/*.json
python run_football_demo.py WMT KO HD   # football-field figures (needs internet for prices)
pytest -q                         # 37 tests
```

**Licensed data:** steps 6 and 8 use Bloomberg files that cannot be published. Without them, step 8 keeps the reported results and step 6 writes a survivors-only version to a separate file, so the numbers in the manuscript are never overwritten. Every other step reproduces from the public data in the repository.

To rebuild the inputs from the internet: `python run_download.py` (SEC EDGAR, about 45-70 minutes for 2,482 companies, annual and quarterly in one pass). The notebook `AutoDCF_Analysis.ipynb` walks through every table and figure (it also runs in Google Colab).

**Analyst consensus:** `python tools/build_bloomberg_template.py --konsensus` writes a Bloomberg Excel workbook (instructions in Swedish on the first sheet) that fetches BEst consensus on the day before each 10-K is filed. Each row asks for an absolute fiscal year (e.g. `2019Y`), because a relative `1FY` in BDH is resolved from today's date. Delisted companies get Bloomberg IDs from their old tickers; `autodcf/bbg_match.py` keeps an ID only if Bloomberg's name matches the SEC name (or a verified rename) and consensus revenue is within 0.5-2x reported revenue, which removes tickers later reused by another security. `tools/build_bloomberg_longhorizon.py` builds an add-on workbook for FY3-FY5 on the same dates and IDs. The filled workbooks (values only) are `data/AutoDCF_Bloomberg_konsensus_filled.xlsx` and `data/AutoDCF_Bloomberg_FY3_FY5_filled.xlsx`; Bloomberg data are licensed, so do not publish it in a public repository.

## Repository layout

| Path | Content |
|---|---|
| `autodcf/edgar.py` | XBRL download, point-in-time 10-K parsing, 10-Q facts, sample universe from SEC frames |
| `autodcf/panel.py` | Feature panel and targets 1-5 years ahead; debt without double counting, cash incl. short-term investments, period-end shares |
| `autodcf/extras.py` | Latest-quarter, market and macro features at the filing date |
| `autodcf/forecast.py` | One-year model comparison (tuning, selection, conformal intervals) and multi-horizon walk-forward, feature-set selection, tests |
| `autodcf/bbg_match.py` | Checks that Bloomberg IDs from historical tickers belong to the right company |
| `autodcf/consensus.py` | Today's analyst revenue consensus (Yahoo), aligned to the last 10-K |
| `autodcf/nowcast.py` | Year-1 nowcast from 10-Q year-to-date figures (rule chosen on validation years) |
| `autodcf/model.py` | Final models, Bear/Bull error quantiles and their out-of-sample coverage, SHAP |
| `autodcf/dcf.py` | FCFF DCF (5/10 years, mid-year), reinvestment-consistent CapEx, equity bridge, reverse DCF, exit multiple, sensitivity |
| `autodcf/pipeline.py` | Ticker to scenarios: paths, economy-wide terminal growth and company-specific RONIC, adjusted beta, synthetic-rating cost of debt |
| `autodcf/relative.py` | Peers, multiples, football field, method selector |
| `autodcf/excel.py`, `autodcf/explain.py` | Excel export with live formulas; rule-based explanations (no language model at run time) |
| `app.py` | Streamlit app |
| `run_*.py`, `build_extras.py` | Scripts that reproduce every number; results in `outputs/` |
| `tools/` | Bloomberg template, historical tickers for delisted companies |
| `tests/` | Look-ahead, DCF hand calculations, Excel vs Python, bridge, calibration and app tests |

## Modelling conventions

* Operating leases are not added to debt: under ASC 842 the lease cost is already deducted in EBIT and therefore in FCFF.
* Equity = EV - debt - non-controlling interests - after-tax pension deficit + equity investments + cash and short-term investments; not below zero (limited liability).
* Terminal value (value-driver form): growth g = 2.5% for every company (editable); RONIC = WACC + half of the company's excess 5-year ROIC (between WACC and 30%); reinvestment = g / RONIC.
* CapEx fades to the level consistent with the terminal reinvestment rate (g / RONIC), so the last explicit year and the terminal value describe the same steady state.
* Working capital in the DCF is operating (current assets excl. cash and short-term investments, less current liabilities excl. debt), because cash and debt enter the equity bridge. Reinvestment includes acquisitions (net capex + change in operating working capital + acquisitions); the app warns when recent reinvestment would support much less growth than the terminal rate.
* Values are rolled forward from the fiscal year end at the cost of equity less the dividend yield.

## Limitations

Intrinsic value is unobservable (the valuation tests use the actual outcome as the reference); the portfolio test lacks delisted companies without a valid Bloomberg ID and uses price returns for listed companies but total returns for delisted ones; analysts forecast next-year revenue better than the model, and the consensus comparison covers companies with a Bloomberg ID; financial companies are excluded; minorities, pensions and equity investments are taken at book value; stock-based compensation, finance leases, R&D and acquisitions are not modelled; Bear/Bull are joint stress cases, so for companies whose margin changed sharply last year they can be very wide; peer sets come from SIC codes and are small; DCF values for high-multiple companies lie far below market prices.

## Generative AI statement

Claude (Anthropic) assisted with code, analysis design, critical reviews and writing. I have reviewed, run and understood all of it and take responsibility for the content.
