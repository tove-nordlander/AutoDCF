"""Builds the football-field demo figures for a few companies (needs internet for prices). Output: outputs/football_<T>.png"""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autodcf.panel import load_panel_ext, load_peer_pool
from autodcf import forecast as F
from autodcf import model as M, pipeline as PL, dcf as D, relative as R
panel = load_panel_ext(); models = M.train_models(panel, M.default_feats()); quant = json.load(open("data/error_quantiles.json"))
tk = PL.ticker_by_cik(); lines = []
for t in (sys.argv[1:] or ["WMT", "KO"]):
    c, sc, nv, meta = PL.build(t, panel, models, quant, n=5, mid_year=True)
    pe, how = R.select_peers(load_peer_pool(), meta["cik"], meta["sic"], c.revenue0, c.fy_end)
    pm = R.peer_multiples(pe, PL.peer_prices([tk[int(x)] for x in pe.cik if int(x) in tk]), tk)
    imp = R.implied_per_share(c, meta["ebitda0"], meta["ebit0"], meta["ni0"], R.multiple_ranges(pm))
    res = {k: D.run(c, s) for k, s in sc.items()}; _, _, grid = D.sensitivity(c, sc["Base"])
    ff = R.football(c, res, grid, imp, PL.range_52w(t))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(ff) + 1.2)); R.plot_football(ff, c.price, ax)
    ax.set_title(f"{c.name} ({t}): value per share, fiscal year {c.fy_end[:4]}, prices as of the run date", fontsize=9)
    fig.tight_layout(); fig.savefig(f"outputs/football_{t}.png", dpi=110); plt.close(fig)
    lines.append(R.ic_summary(c, res, imp, meta, D.reverse_dcf(c, sc["Base"])))
open("outputs/football_summary.txt", "w").write("\n\n".join(lines) + "\n")
print("\n\n".join(lines))
