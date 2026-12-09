"""The app's consensus summary must work with whatever horizons the consensus study produced."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _block():
    src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
    i = src.index("        if CON:\n"); j = src.index("        else:\n            con_txt", i)
    return "\n".join(l[8:] for l in src[i:j].split("\n"))


def test_consensus_text_with_partial_results():
    full = json.load(open(os.path.join(ROOT, "outputs", "study_consensus.json")))
    keep1 = {"growth_year1", "rows_without_consensus", "coverage", "tests_growth_year1"}
    variants = {"full": full,
                "no_fy3_5": {**full, "cumulative_revenue_by_horizon": {k: v for k, v in full["cumulative_revenue_by_horizon"].items() if k in ("1", "2")}},
                "year1_only": {k: v for k, v in full.items() if k in keep1}}
    for name, con in variants.items():
        ns = {"CON": con}
        exec(_block(), ns)
        assert ns["con_txt"].startswith("on the same"), name
        assert ("year 3" in ns["con_txt"]) == (name == "full"), name
