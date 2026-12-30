"""Does the 'passed' verdict survive different random seeds and dropping any single state from the scoring?"""
import json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed
from config import RAW, OPEN
st = pd.read_csv(OPEN / "states_training.csv"); F = json.load(open(RAW / "features.json")); Z = st.zone.values
logit = lambda p: np.log((p + .5) / (100.5 - p)); inv = lambda z: 101 / (1 + np.exp(-z)) - .5
dm = lambda v, k: v - pd.Series(v).groupby(Z[k]).transform("mean").values
def one(l, seed):
    y = st[l].values; p = np.empty(37)
    for z in set(Z):
        t = Z != z; p[~t] = inv(RandomForestRegressor(300, min_samples_leaf=3, max_features=.4, random_state=seed).fit(st.loc[t, F], logit(y[t])).predict(st.loc[~t, F]))
    def r2(k): a, b = dm(y[k], k), dm(p[k], k); return 1 - ((a - b)**2).sum() / (a**2).sum()
    k = np.arange(37); a, b = dm(y, k), dm(p, k); g = np.abs(a) - np.abs(a - b)
    pb = (g[np.random.default_rng(seed).integers(0, 37, (4000, 37))].mean(1) > 0).mean()
    return dict(layer=l, seed=seed, r2=r2(k), prob_better=pb, worst_drop_one=min(r2(np.delete(k, i)) for i in k))
D = pd.DataFrame(Parallel(8)(delayed(one)(l, s) for l in ["product_gap", "privacy_gap", "toilet_gap", "handwash_gap"] for s in range(8)))
S = D.groupby("layer")[["r2", "prob_better", "worst_drop_one"]].agg(["min", "median", "max"]).round(2); print(S.to_string())
D.round(3).to_csv(OPEN / "stability.csv", index=False)
