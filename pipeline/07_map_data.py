"""Pack estimates and light-weight outlines into docs/data.js for the map page."""
import json, numpy as np, pandas as pd, geopandas as gpd
from config import RAW, OPEN, DOCS
Q = 125                                         # snap to 1/125 degree (~0.9 km); shared borders snap identically, so no gaps
def path(geom, minpts=4):
    out = []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.geom_type != "Polygon": continue
        a = np.array(poly.exterior.coords)[:, :2]; a = np.c_[np.round((a[:, 0] - 2.5) * Q), np.round((14 - a[:, 1]) * Q)].astype(int)
        a = a[np.r_[True, (np.diff(a, axis=0) != 0).any(1)]]
        if len(a) < minpts: continue
        d = np.diff(a, axis=0)
        out.append(f"M{a[0,0]} {a[0,1]}l" + " ".join(f"{x} {y}" for x, y in d[:-1]) + "z")
    return "".join(out)
e = pd.read_csv(OPEN / "megi_nigeria_lga_estimates.csv").set_index("lga_id"); st = pd.read_csv(OPEN / "states_training.csv")
g2 = gpd.read_file(RAW / "ADM2.geojson").set_index("shapeID"); g1 = gpd.read_file(RAW / "ADM1.geojson")
L = ["product_gap", "privacy_gap", "toilet_gap", "handwash_gap"]; states = sorted(st.state)
rows = []
for i, r in e.iterrows():
    p = path(g2.geometry[i], 3); assert p, r.lga
    rows.append([r.lga, states.index(r.state), int(round(r.population, -2)), ["standard", "medium", "low"].index(r.confidence)] + [[round(float(r[l + s]), 1) for s in ("", "_low", "_high")] for l in L] + [p])
S = {r.state: dict(zone=r.zone, v=[round(float(r[l]), 1) for l in L], n=int(r.n_product_gap)) for r in st.itertuples(index=False) for r in [pd.Series(r._asdict())]}
g1["state"] = g1.shapeName.replace({"Abuja Federal Capital Territory": "FCT Abuja"})
def zv(i): return {x["CharacteristicLabel"]: x["Value"] for x in json.load(open(RAW / f"dhs_{i}.json"))["Data"] if not x["CharacteristicLabel"].startswith("..")}
used = [zv("WS_MHYG_W_" + k) for k in ("DSP", "RSP", "TAM", "CUP")]
ZS = {z: [round(100 - x, 1) for x in (sum(u.get(z, 0) for u in used), zv("WS_MHYG_W_PRV")[z], zv("WS_TLET_P_BAS")[z], zv("WS_HNDW_P_BAS")[z])] for z in used[0]}
print(ZS)
fin = pd.read_csv(OPEN / "finance_lga.csv").set_index("lga_id").loc[e.index]; T = pd.read_csv(OPEN / "targeting_test.csv"); sc = pd.read_csv(OPEN / "model_scores.csv").set_index(["layer", "model"]).r2
F = [[int(round(a, -1)), round(b, 3)] for a, b in zip(fin.women_menstruating, fin.remoteness)]
tt = {r.rule: round(r.hit_rate * 100, 1) for r in T[(T.budget_share == .1) & (T.population == "WorldPop")].itertuples()}
R2 = {l: [round(float(sc[l, m]), 2) for m in ("wealth survey only", "all satellite, forest", "nightlights only")] for l in L}
D = dict(F=F, fin=json.load(open(OPEN / "finance_summary.json")), test=tt, R2=R2, Z=ZS, states=states, info=json.load(open(OPEN / "layer_info.json")), S=S, SP={r.state: path(r.geometry) for r in g1.itertuples()}, lga=rows)
(DOCS / "data.js").write_text("window.MEGI=" + json.dumps(D, separators=(",", ":"), ensure_ascii=False))
print(len(rows), (DOCS / "data.js").stat().st_size / 1e6, "MB")
