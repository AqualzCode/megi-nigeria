"""Test the models honestly. Two questions:
A. Transfer: hide a whole zone, predict its states. Does satellite data beat wealth alone?
B. Downscaling: know only the zone average, predict how its states differ. This mirrors what the map does
   (know the state survey result, predict how its LGAs differ), so it decides whether a layer gets LGA detail."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from config import RAW, OPEN, SEED
warnings.filterwarnings("ignore")
st = pd.read_csv(OPEN / "states_training.csv"); F = json.load(open(RAW / "features.json"))
LAYERS = ["product_gap", "privacy_gap", "toilet_gap", "handwash_gap"]
logit = lambda p: np.log((p + .5) / (100.5 - p)); inv = lambda z: 101 / (1 + np.exp(-z)) - .5
A = np.logspace(-1, 4, 26)
ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=A))
forest = lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=.4, random_state=SEED)
MODELS = {"wealth survey only": (["wealth_index"], ridge), "nightlights only": (["nightlights"], ridge), "location only": (["lon", "lat"], ridge),
          "all satellite, ridge": (F, ridge), "all satellite, forest": (F, forest),
          "wealth + satellite, ridge": (["wealth_index"] + F, ridge),
          "wealth + satellite, forest": (["wealth_index"] + F, forest)}
Z = st.zone.values; zones = sorted(set(Z)); n = len(st)
def loo_zone(cols, mk, y):
    p = np.empty(n)
    for z in zones:
        tr = Z != z; p[~tr] = mk().fit(st.loc[tr, cols], y[tr]).predict(st.loc[~tr, cols])
    return p
def demean(v): return v - pd.Series(v).groupby(Z).transform("mean").values
def boot(e0, e1, B=4000):          # resample states: chance that model errors e1 beat baseline errors e0, with interval on MAE gain
    r = np.random.default_rng(SEED); i = r.integers(0, n, (B, n)); d = (np.abs(e0) - np.abs(e1))[i].mean(1)
    return np.percentile(d, [2.5, 97.5]), (d > 0).mean()
def run(layer, name):
    cols, mk = MODELS[name]; y = st[layer].values; p = inv(loo_zone(cols, mk, logit(y)))
    base = np.array([y[Z != z].mean() for z in Z])
    yd, pd_ = demean(y), demean(p)
    return dict(layer=layer, model=name, r2=1 - ((y - p)**2).sum() / ((y - base)**2).sum(), mae=np.abs(y - p).mean(), spearman=pd.Series(y).corr(pd.Series(p), method="spearman"),
                down_r2=1 - ((yd - pd_)**2).sum() / (yd**2).sum(), down_mae=np.abs(yd - pd_).mean(), down_mae_flat=np.abs(yd).mean(), down_r=np.corrcoef(yd, pd_)[0, 1]), p
res = Parallel(-1)(delayed(run)(l, m) for l in LAYERS for m in MODELS)
M = pd.DataFrame([r[0] for r in res]); pred = {(r["layer"], r["model"]): p for r, p in res}
cmp = []
for l in LAYERS:
    y = st[l].values
    for a, c in [("wealth survey only", "all satellite, ridge"), ("wealth survey only", "wealth + satellite, ridge"), ("nightlights only", "all satellite, forest"), ("location only", "all satellite, forest"),
                 ("wealth survey only", "all satellite, forest"), ("wealth survey only", "wealth + satellite, forest")]:
        ci, pr = boot(y - pred[l, a], y - pred[l, c]); cmp.append(dict(layer=l, baseline=a, model=c, mae_gain=np.abs(y - pred[l, a]).mean() - np.abs(y - pred[l, c]).mean(), lo=ci[0], hi=ci[1], prob_better=pr))
    ydem = demean(y)
    for c in MODELS:
        ci, pr = boot(ydem, ydem - demean(pred[l, c])); cmp.append(dict(layer=l, baseline="flat zone average", model=c, mae_gain=np.abs(ydem).mean() - np.abs(ydem - demean(pred[l, c])).mean(), lo=ci[0], hi=ci[1], prob_better=pr))
C = pd.DataFrame(cmp)
M.round(3).to_csv(OPEN / "model_scores.csv", index=False); C.round(3).to_csv(OPEN / "model_comparisons.csv", index=False)
pd.DataFrame({"state": st.state, "zone": Z, **{f"{l}__{m}": pred[l, m] for l in LAYERS for m in MODELS}}).round(2).to_csv(OPEN / "heldout_predictions.csv", index=False)
if __name__ == "__main__":
    print(M.round(2).to_string()); print(C.round(2).to_string())
