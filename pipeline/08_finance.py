"""Money questions: what would closing the product gap cost, and does targeting with satellite data make a fixed budget go further?
Prices are assumptions (finance_assumptions.json). The targeting test uses real survey results the model never saw."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from config import OPEN, RAW, SEED
Q = json.load(open(Path(__file__).with_name("finance_assumptions.json"))); B = {k: v["base"] for k, v in Q.items()}
rng = np.random.default_rng(SEED); N = 5000
lg = pd.read_csv(OPEN / "lga_features.csv"); e = pd.read_csv(OPEN / "megi_nigeria_lga_estimates.csv"); st = pd.read_csv(OPEN / "states_training.csv")
assert (lg.lga_id == e.lga_id).all()
MENS = st.n_product_gap.sum() / 39050                       # share of surveyed women with a period in the past year
# ---- 1. cost per LGA
f = e[["lga_id", "lga", "state", "zone", "product_gap", "product_gap_low", "product_gap_high", "confidence"]].copy()
f["women_menstruating"] = lg.women_15_49 * MENS
f["remoteness"] = lg.dist_major_road.rank(pct=True)          # 0 = closest to a major road, 1 = farthest
f["women_without"] = f.women_menstruating * f.product_gap / 100
over = 1 + B["delivery_share"] + B["remote_extra_share"] * f.remoteness
pads = B["pad_price_naira"] * B["pads_per_cycle"] * B["cycles_per_year"]
f["disposable_cost_per_woman_year"] = pads * over; f["reusable_cost_per_set"] = B["reusable_set_naira"] * over
f["cost_to_close_disposable_year"] = f.women_without * f.disposable_cost_per_woman_year
f["cost_to_close_reusable_year"] = f.women_without * f.reusable_cost_per_set / B["reusable_life_years"]
# The survey's own weights place more women in the north than WorldPop does, so totals are reported both ways.
nm = {x["CharacteristicLabel"].strip("."): x["Value"] for x in json.load(open(RAW / "dhs_WS_MHYG_W_NM1.json"))["Data"]}
dhsw = st.set_index("state").index.map(nm).values.astype(float); dhsw = dhsw / dhsw.sum() * f.women_menstruating.sum()
fix = dict(zip(st.state, dhsw / f.groupby("state").women_menstruating.sum()[st.state].values))      # state multiplier
alt = f.state.map(fix)
# ---- 2. national cost range: draw every uncertain input together
tri = lambda k: rng.triangular(Q[k]["low"], Q[k]["base"], Q[k]["high"], N)
sg = st.set_index("state"); w = f.groupby("state").women_menstruating.sum(); g = sg.product_gap[w.index].values; n = sg.n_product_gap[w.index].values
gd = np.clip(rng.normal(g, np.sqrt(2 * g * (100 - g) / n), (N, 37)), 0, 100) / 100
rem = f.groupby("state").apply(lambda d: np.average(d.remoteness, weights=d.women_without), include_groups=False)[w.index].values
D = {k: tri(k) for k in ("pad_price_naira", "pads_per_cycle", "reusable_set_naira", "reusable_life_years", "delivery_share", "remote_extra_share")}
women = (gd * w.values); load = (women * (1 + D["delivery_share"][:, None] + D["remote_extra_share"][:, None] * rem)).sum(1)
sim = {"disposable": load * D["pad_price_naira"] * D["pads_per_cycle"] * 12, "reusable": load * D["reusable_set_naira"] / D["reusable_life_years"]}
rk = lambda a: pd.Series(a).rank()
summary = {"menstruating_share": MENS, "women_menstruating": f.women_menstruating.sum(), "women_without": f.women_without.sum(), "women_without_survey_weights": float((f.women_without * alt).sum()), "gap_worldpop_weights": f.women_without.sum() / f.women_menstruating.sum() * 100,
    "cost_disposable_survey_weights": float((f.cost_to_close_disposable_year * alt).sum()), "cost_reusable_survey_weights": float((f.cost_to_close_reusable_year * alt).sum()),
    "pads_per_woman_year_naira": pads, "pads_share_of_minimum_wage": pads / (12 * B["minimum_wage_naira_month"]),
    **{k: {"base": float(f[f"cost_to_close_{k}_year"].sum()), "p5": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
           "drivers": {d: round(float(rk(D[d]).corr(rk(v))), 2) for d in D if (k == "disposable") != d.startswith("reusable") or d in ("delivery_share", "remote_extra_share")}} for k, v in sim.items()}}
# ---- 3. honest targeting test: know only zone results, choose which states get kits, score against each state's real survey result
h = pd.read_csv(OPEN / "heldout_predictions.csv").set_index("state").loc[st.state]; y = st.product_gap.values / 100; Z = st.zone.values
def test(W, label):
    def calibrate(p):
        out = np.empty(37)
        for z in set(Z):
            i = Z == z; t = np.average(y[i], weights=W[i]); a = np.clip(p[i] / 100, .01, .99); lo, hi = -12, 12
            for _ in range(60):
                m = (lo + hi) / 2; q = 1 / (1 + np.exp(-(np.log(a / (1 - a)) + m))); lo, hi = (m, hi) if np.average(q, weights=W[i]) < t else (lo, m)
            out[i] = q
        return out
    zone = np.array([np.average(y[Z == z], weights=W[Z == z]) for z in Z])
    score = {"even": None, "zone survey only": zone, "zone + wealth survey": calibrate(h["product_gap__wealth survey only"].values),
             "zone + satellite": calibrate(h["product_gap__all satellite, forest"].values), "perfect knowledge": y}
    def reached(s, budget, idx):                                 # share of kits that go to women without a product; ties share evenly
        ww, yy = W[idx], y[idx]
        if s is None: return np.average(yy, weights=ww)
        left = budget * ww.sum(); tot = left; hit = 0; ss = np.round(s[idx], 6)
        for v in np.unique(ss)[::-1]:
            i = ss == v; c = ww[i].sum(); take = min(left, c); hit += take * np.average(yy[i], weights=ww[i]); left -= take
            if left <= 0: break
        return hit / tot
    budgets = [.05, .1, .2, .3, .4]; allx = np.arange(37); rows = []
    boots = [rng.integers(0, 37, 37) for _ in range(1000)]
    for b in budgets:
        base = np.array([reached(score["zone survey only"], b, i) for i in boots])
        for k, s in score.items():
            d = np.array([reached(s, b, i) for i in boots]) - base
            rows.append(dict(budget_share=b, rule=k, hit_rate=reached(s, b, allx), gain_vs_zone=reached(s, b, allx) - reached(score["zone survey only"], b, allx), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), prob_better=(d > 0).mean()))
    return pd.DataFrame(rows).assign(population=label)
T = pd.concat([test(w[st.state].values, "WorldPop"), test(dhsw, "survey weights")])
if __name__ == "__main__":
    f.round(4).to_csv(OPEN / "finance_lga.csv", index=False); T.round(4).to_csv(OPEN / "targeting_test.csv", index=False)
    json.dump(dict(assumptions=Q, summary=summary), open(OPEN / "finance_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)); print(T.round(3).to_string())
