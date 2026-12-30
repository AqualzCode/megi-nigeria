"""Make the published estimates: LGA detail where the downscaling test passed, state survey values where it did not."""
import json, warnings
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from config import RAW, OPEN, SEED
warnings.filterwarnings("ignore")
st = pd.read_csv(OPEN / "states_training.csv"); lg = pd.read_csv(OPEN / "lga_features.csv"); F = json.load(open(RAW / "features.json"))
M = pd.read_csv(OPEN / "model_scores.csv").set_index(["layer", "model"]); C = pd.read_csv(OPEN / "model_comparisons.csv").set_index(["layer", "baseline", "model"])
LAYERS = ["product_gap", "privacy_gap", "toilet_gap", "handwash_gap"]; MODEL = "all satellite, forest"
logit = lambda p: np.log((p + .5) / (100.5 - p)); inv = lambda z: np.clip(101 / (1 + np.exp(-z)) - .5, 0, 100)
forest = lambda: RandomForestRegressor(600, min_samples_leaf=3, max_features=.4, random_state=SEED, n_jobs=-1)
def calibrate(z, w, target):                 # shift predictions so their population-weighted mean equals the survey value
    lo, hi = -12, 12
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if np.average(inv(z + m), weights=w) < target else (lo, m)
    return z + m
out = lg[["lga_id", "lga", "state", "zone", "population"]].copy(); info = {}; rng = np.random.default_rng(SEED)
hold = pd.read_csv(OPEN / "heldout_predictions.csv")
for l in LAYERS:
    y, n = st[l].values, st["n_" + l].values; row = M.loc[(l, MODEL)]; pb = C.loc[(l, "flat zone average", MODEL), "prob_better"]
    passed = bool(pb >= .95 and row.down_r2 >= .2)
    # replay the map procedure one level up: calibrate held-out state predictions to their zone average, measure the misses
    zp = logit(hold[f"{l}__{MODEL}"].values)
    err = np.zeros(37)
    for z in st.zone.unique():
        i = (st.zone == z).values; w = st.population.values[i]
        err[i] = logit(y[i]) - calibrate(zp[i], w, np.average(y[i], weights=w))
    q = np.quantile(np.abs(err), min(1, .9 * 38 / 37)); flat = np.zeros(37)
    for z in st.zone.unique():
        i = (st.zone == z).values; flat[i] = logit(y[i]) - logit(np.average(y[i], weights=st.population.values[i]))
    qf = np.quantile(np.abs(flat), min(1, .9 * 38 / 37))
    se = np.sqrt(2 * np.clip(y, 1, 99) * (100 - np.clip(y, 1, 99)) / n)    # survey sampling error, design effect 2
    selogit = se / (np.clip(y, 1, 99) * (100 - np.clip(y, 1, 99)) / 100)
    m = forest().fit(st[F], logit(y)); z = m.predict(lg[F]); c = np.zeros(len(lg))
    for s in st.state:
        i = (lg.state == s).values; k = (st.state == s).values
        c[i] = calibrate(z[i] if passed else np.zeros(i.sum()), lg.population.values[i], y[k][0])
    half = np.sqrt((q if passed else qf)**2 + (1.645 * lg.state.map(dict(zip(st.state, selogit))).values)**2)
    out[l], out[l + "_low"], out[l + "_high"] = inv(c), inv(c - half), inv(c + half)
    out[l + "_detail"] = "lga_model" if passed else "state_survey"
    m.n_jobs = 1                              # tiny inputs: per-call threading costs far more than it saves
    pi = permutation_importance(m, st[F], logit(y), n_repeats=30, random_state=SEED, n_jobs=4).importances_mean
    info[l] = dict(passed=passed, prob_better=float(pb), **{k: float(row[k]) for k in ("r2", "mae", "spearman", "down_r2", "down_mae", "down_mae_flat", "down_r")},
                   half_logit=float(q if passed else qf), top_features=[F[i] for i in np.argsort(-pi)[:5]])
out["combined_score"] = out[LAYERS].mean(axis=1)
lo, hi = st[F].min(), st[F].max(); span = hi - lo
out["unusual_share"] = ((lg[F] < lo - .1 * span) | (lg[F] > hi + .1 * span)).mean(axis=1)
out["confidence"] = np.where(out.unusual_share > .25, "low", np.where(out.unusual_share > .1, "medium", "standard"))
chk = max(abs(np.average(g[l], weights=g.population) - st.set_index("state")[l][s]) for s, g in out.groupby("state") for l in LAYERS)
assert chk < .05, chk
out.round(2).to_csv(OPEN / "megi_nigeria_lga_estimates.csv", index=False)
geo = gpd.read_file(RAW / "ADM2.geojson")[["shapeID", "geometry"]].rename(columns={"shapeID": "lga_id"}).merge(out.round(2), on="lga_id")
geo["geometry"] = geo.geometry.make_valid(); geo.to_file(OPEN / "megi_nigeria_lga_estimates.geojson", driver="GeoJSON", COORDINATE_PRECISION=4)
json.dump(info, open(OPEN / "layer_info.json", "w"), indent=1)
print(json.dumps(info, indent=0)); print("max calibration error", round(chk, 4)); print(out.confidence.value_counts().to_dict())
print(out.groupby("state")[["product_gap", "toilet_gap"]].agg(["min", "max"]).round(0).to_string())
print(out.sort_values("product_gap").iloc[[0, 1, 2, -3, -2, -1]][["lga", "state", "product_gap", "product_gap_low", "product_gap_high"]])
