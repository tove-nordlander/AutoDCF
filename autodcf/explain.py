"""Plain-language, rule-based explanations of the assumptions (no generative model is used at run time)."""
import numpy as np

def _s(score, key, default=float("nan")):
    return score.get(key, default)

def why_growth(c, meta, base, score):
    g = meta["g_ml"]; d = g[0] - meta["last_growth"]
    direction = "lower" if d < -0.002 else "higher" if d > 0.002 else "about the same as"
    mode = {"ml": "Years 1-5 use the model's own forecast for each year",
            "fade": "The year-1 forecast fades in a straight line to the terminal rate",
            "naive": "Last year's growth fades in a straight line to the terminal rate"}[meta["mode"]]
    txt = (f"Revenue growth in year 1 is {base.g[0]:.1%}. The machine-learning model forecasts {g[0]:.1%}, which is {direction} last year's "
           f"{meta['last_growth']:.1%} (the median company grew {meta['xs_g']:.1%} over the past year); for year 5 it forecasts {g[4]:.1%}. "
           f"It looks at {c.name}'s recent growth and margins, its latest quarter, capital intensity, leverage, size and industry, and at the "
           f"median growth of other companies that reported in the past year. "
           f"{mode}; with a 10-year horizon, years 6-10 fade to the terminal rate of {base.g_term:.1%}. ")
    if "g1_ml" in score:
        txt += (f"In tests on filings it had not seen, its average growth error was {score['g1_ml']:.1%} one year ahead "
                f"(repeating last year: {score['g1_nfade']:.1%}) and {score['g5_ml']:.1%} five years ahead (repeating: {score['g5_nfade']:.1%}). ")
    cs, mode = meta.get("consensus"), meta.get("mode", "ml")
    if cs and mode == "ml":
        txt += (f"Because analysts cover the company, the Base case uses their average revenue estimates for years 1-2 instead ({cs['g1']:.1%} and {cs['g2']:.1%}"
                f"{', ' + str(cs['n1']) + ' analysts' if cs.get('n1') else ''}) and the model's growth from year 3. In tests on 2018-2025, analysts forecast "
                f"the next one to two years better than the model; further ahead the two were close. ")
    elif cs and mode == "fade":
        txt += (f"Year-1 growth follows the analysts' average estimate ({cs['g1']:.1%}) and then fades in a straight line to terminal growth. ")
    txt += (f"For companies whose growth changed by a similar amount last year, the 20th and 80th percentiles of earlier out-of-sample errors "
            f"were {meta['qg'][0][0]:+.1%} and {meta['qg'][0][1]:+.1%} around the year-1 forecast; these set the Bear and Bull scenarios "
            f"(which also shift WACC and terminal growth). Judged point in time, such revenue ranges held somewhat fewer than 60% of outcomes.")
    return txt

def why_margin(c, meta, base, score):
    m = meta["m_ml"]
    txt = (f"EBIT margin in year 1 is {base.m[0]:.1%} (last year {meta['last_margin']:.1%}) and the model's year-5 forecast is {m[4]:.1%}. "
           f"Margins are persistent, so the models forecast the change from last year's margin. ")
    if "m1_ml" in score:
        txt += (f"In tests the margin error was {score['m1_ml']:.1%} one year ahead against {score['m1_nfade']:.1%} for repeating last year's margin, "
                f"and {score['m5_ml']:.1%} against {score['m5_nfade']:.1%} five years ahead. ")
    txt += (f"The long-run margin used after the explicit years is {meta['m_lr']:.1%}, the average of the last three reported margins. "
            f"{'This company\'s margin has swung widely, so it may be cyclical: the 3-year average is a rough normalisation, not a mid-cycle estimate. ' if meta['cyclical'] else ''}"
            f"Bear and Bull shift the margin by {meta['qm'][0][0]:+.1%} and {meta['qm'][0][1]:+.1%} in year 1.")
    return txt

def why_wacc(c, meta, base):
    cov = "" if meta["coverage"] is None else f" (interest coverage {meta['coverage']:.1f}x gives a synthetic rating of {meta['rating']} and a spread of {meta['spread']:.1%})"
    if meta["coverage"] is None:
        cov = f" (no interest expense found, so a BBB-type spread of {meta['spread']:.1%} is assumed)"
    return (f"WACC is {base.wacc:.1%}. Cost of equity is the 10-year Treasury yield ({meta['rf']:.1%}) plus an adjusted beta ({meta['beta']:.2f}) times a "
            f"{meta['erp']:.1%} equity risk premium. Adjusted beta is 0.67 x the raw beta of {meta['beta_raw']:.2f} (five years of monthly returns against the S&P 500) "
            f"+ 0.33 x 1, limited to 0.6-1.8. Cost of debt is the Treasury yield plus a spread based on interest coverage{cov}, "
            f"giving {meta['kd']:.1%} before tax; the tax rate is {c.tax:.0%}. Weights use the market value of equity and the book value of debt ({meta['wd']:.0%} debt). "
            f"Bear adds 0.5 percentage points, Bull subtracts 0.5. The spread table is a rounded approximation, not a market quote."
            + (f" Beta itself is uncertain: its standard error is {meta['beta_se']:.2f}, which alone moves the cost of equity by about "
               f"{0.67 * meta['beta_se'] * meta['erp']:.1%} either way." if meta.get("beta_se") == meta.get("beta_se") and meta.get("beta_se") else ""))

def why_terminal(c, meta, base):
    roic = meta.get("roic_firm"); own = meta.get("g_own")
    roic_txt = "" if roic is None else f" {c.name}'s own return on invested capital has averaged {roic:.1%} (up to five years), "
    ronic_txt = (f"so after the explicit years it is assumed to earn {base.ronic:.1%} on new investment (WACC plus half of its excess return, "
                 f"as competition erodes part of it)." if roic is not None else f"so new investment is assumed to earn its cost of capital ({base.ronic:.1%}).")
    own_txt = ""
    if own == own and own is not None:
        own_txt = (f" For reference, its recent reinvestment (net capital spending, working capital and acquisitions) times that return would "
                   f"support about {own:.1%} growth a year" + (": well below the terminal rate, so check whether it can keep growing with the economy "
                   f"without investing more, or lower the terminal growth." if own < base.g_term - 0.015 else "."))
    return (f"Terminal growth is {base.g_term:.1%}, the same for every company: roughly 2% inflation plus a little real growth. No company can "
            f"outgrow the economy forever, and a company's own history (acquisitions, buy-backs, one-off swings) is too noisy to set a growth rate "
            f"for ever; our tests on past filings found that it barely predicts later growth.{roic_txt}{ronic_txt} Growing therefore costs money: "
            f"{base.g_term / base.ronic:.0%} of terminal profit is reinvested, and capital spending moves towards that level over the explicit years."
            f"{own_txt} The terminal value is {meta.get('tv_share_base', 0.8):.0%} of the total here, which is why the result is sensitive to WACC "
            f"and terminal growth (see the sensitivity table).")

def compare_text(c, res_ml, res_naive):
    a, b = res_ml["per_share_today"], res_naive["per_share_today"]
    if not b > 0:                                                   # baseline worth nothing: no relative comparison
        return (f"Using the machine-learning forecast gives {a:,.2f} per share; with last year's growth and margin fading to the same "
                f"end points the equity would be worth nothing per share. Everything else is identical, so this gap is the effect of the forecast alone.")
    rel = a / b - 1
    word = "lower" if rel < 0 else "higher"
    gap = "about the same as" if abs(rel) < 0.005 else f"{abs(rel):.0%} {word} than"
    return (f"Using the machine-learning forecast gives {a:,.2f} per share, {gap} the {b:,.2f} from last year's growth and margin fading to the same end points. "
            f"Everything else is identical, so this gap is the effect of the forecast alone.")

def reverse_text(c, rv, base):
    if rv is None:
        return "No share price is available, so the market-implied assumptions cannot be computed."
    def f(x, pct=True):
        return "no value in the tested range" if x is None else (f"{x:.1%}" if pct else f"{x:.2f}")
    return (f"At the current price of ${c.price:,.2f}, holding everything else as in the Base case, the market is pricing in: "
            f"revenue growth of {f(rv['growth'])} a year for five years (Base: {rv['base_growth5']:.1%}), "
            f"or an EBIT margin of {f(rv['margin'])} in every year (Base: {rv['base_margin']:.1%}), "
            f"or a discount rate of {f(rv['wacc'])} (Base: {base.wacc:.1%}). Each is a different way to reach the same price; "
            f"it describes what is priced in, not what will happen.")
