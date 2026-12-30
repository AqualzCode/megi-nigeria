"""Join survey results and satellite layers into one row per state (training) and per LGA (prediction)."""
import json, warnings
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.features import rasterize
from rasterio.transform import from_origin
from config import RAW, OPEN
warnings.filterwarnings("ignore")
G = dict(np.load(RAW / "grid.npz")); G.update(np.load(RAW / "osm.npz"))
with_women = np.zeros(G["pop"].shape, "float32")     # women 15-49 on the same grid
for age in (15, 20, 25, 30, 35, 40, 45):
    with rasterio.open(RAW / f"women_{age}.tif") as s:
        a = s.read(1).astype("float32"); a[a < 0] = 0; o = np.zeros_like(with_women)
        reproject(a, o, src_transform=s.transform, src_crs=s.crs, dst_transform=from_origin(2, 14, 1/120, 1/120), dst_crs="EPSG:4326", resampling=Resampling.sum)
        with_women += np.nan_to_num(o)
H, W = G["pop"].shape; T = from_origin(2, 14, 1/120, 1/120)
b = {k: np.nan_to_num(v) for k, v in G.items()}
def nd(a, c): return np.where(a + c > 0, (a - c) / np.where(a + c > 0, a + c, 1), 0)
# WorldCover Sentinel-2 composites: rgbnir = B04,B03,B02,B08; swir = B11,B12; ndvi = 90th, 50th, 10th percentile
cell = {"nightlights": np.log1p(np.clip(b["ntl"], 0, None)), "built_up": np.sqrt(b["wc_built"]), "cropland": b["wc_crop"], "tree_cover": b["wc_tree"],
        "grass_shrub": b["wc_grass_shrub"], "bare_ground": b["wc_bare"], "wetland": b["wc_wetland"],
        "ndvi_median": b["s2_ndvi_2"], "ndvi_season": b["s2_ndvi_1"] - b["s2_ndvi_3"],
        "s2_builtup_index": nd(b["s2_swir_1"], b["s2_rgbnir_4"]), "s2_water_index": nd(b["s2_rgbnir_2"], b["s2_rgbnir_4"]), "s2_red": b["s2_rgbnir_1"],
        "surface_water": np.sqrt(b["water"]), "log_pop": np.log1p(b["pop"]),
        **{k: np.log1p(b[k]) for k in ("dist_major_road", "dist_any_road", "dist_pharmacy", "dist_health", "dist_school", "dist_market")}}
FEATURES = list(cell)
def zonal(gdf):
    z = rasterize([(g, i + 1) for i, g in enumerate(gdf.geometry)], (H, W), transform=T, all_touched=False).ravel()
    small = [i for i in range(len(gdf)) if not (z == i + 1).any()]
    if small: z = np.where(z == 0, rasterize([(gdf.geometry.iloc[i], i + 1) for i in small], (H, W), transform=T, all_touched=True).ravel(), z)
    n = len(gdf) + 1; w = b["pop"].ravel() + 1e-6           # weight by people, so empty land does not dominate
    d = {k: (np.bincount(z, w * v.ravel(), n) / np.bincount(z, w, n))[1:] for k, v in cell.items()}
    d["population"] = np.bincount(z, b["pop"].ravel(), n)[1:]
    d["women_15_49"] = np.bincount(z, with_women.ravel(), n)[1:]
    d["_z"] = z
    return d
adm1 = gpd.read_file(RAW / "ADM1.geojson")[["shapeName", "geometry"]]; adm2 = gpd.read_file(RAW / "ADM2.geojson")[["shapeName", "shapeID", "geometry"]]
for a in (adm1, adm2): a["geometry"] = a.geometry.make_valid()
adm1["state"] = adm1.shapeName.replace({"Abuja Federal Capital Territory": "FCT Abuja"})
z1, z2 = zonal(adm1), zonal(adm2); r1, r2 = z1.pop("_z"), z2.pop("_z")
st = pd.DataFrame(z1).assign(state=adm1.state)
lg = pd.DataFrame(z2).assign(lga=adm2.shapeName, lga_id=adm2.shapeID)
ov = pd.crosstab(r2, r1).drop(index=0, errors="ignore").drop(columns=0, errors="ignore")   # each LGA goes to the state it overlaps most
lg["state"] = [adm1.state[ov.loc[i + 1].idxmax() - 1] for i in range(len(lg))]
# labels
raw = {}
zone = None; zones = {}
for f in sorted(RAW.glob("dhs_*.json")):
    for x in json.loads(f.read_text())["Data"]:
        l = x["CharacteristicLabel"]
        raw.setdefault(l.strip("."), {})[f.stem[4:]] = x["Value"]
for x in sorted(json.loads((RAW / "dhs_WS_MHYG_W_PRV.json").read_text())["Data"], key=lambda x: x["CharacteristicOrder"]):
    l = x["CharacteristicLabel"]
    if l.startswith(".."): zones[l[2:]] = zone
    else: zone = l
L = pd.DataFrame(raw).T
pads = L[["WS_MHYG_W_DSP", "WS_MHYG_W_RSP", "WS_MHYG_W_TAM", "WS_MHYG_W_CUP"]].sum(axis=1).clip(upper=100)
Y = pd.DataFrame({"product_gap": 100 - pads, "privacy_gap": 100 - L.WS_MHYG_W_PRV, "toilet_gap": 100 - L.WS_TLET_P_BAS, "handwash_gap": 100 - L.WS_HNDW_P_BAS,
    "wealth_index": sum(L["HC_WIXQ_P_" + q] * i for i, q in enumerate(["LOW", "2ND", "MID", "4TH", "HGH"], 1)) / 100,
    "n_product_gap": L.WS_MHYG_W_UN1, "n_privacy_gap": L.WS_MHYG_W_UN2, "n_toilet_gap": L.WS_TLET_P_UNW / 5, "n_handwash_gap": L.WS_HNDW_P_UN1 / 5})  # person counts to rough household counts
Y["zone"] = pd.Series(zones); Y = Y[Y.zone.notna()]
st = st.merge(Y, left_on="state", right_index=True, how="left"); lg["zone"] = lg.state.map(zones)
c = adm1.geometry.representative_point(); st["lon"], st["lat"] = c.x, c.y
assert len(st) == 37 and st.notna().all().all(), st.isna().sum()[lambda s: s > 0]
assert len(lg) == 774 and lg.notna().all().all(), lg.isna().sum()[lambda s: s > 0]
st.to_csv(OPEN / "states_training.csv", index=False, float_format="%.5g"); lg.to_csv(OPEN / "lga_features.csv", index=False, float_format="%.5g")
json.dump(FEATURES, open(RAW / "features.json", "w"))
print("population: states %.1fm, LGAs %.1fm" % (st.population.sum() / 1e6, lg.population.sum() / 1e6)); print("LGAs per state", lg.state.value_counts().describe()[["min", "max"]].to_dict(), "Kano", (lg.state == "Kano").sum(), "Lagos", (lg.state == "Lagos").sum(), "Bayelsa", (lg.state == "Bayelsa").sum())
print(st[["state", "zone", "product_gap", "privacy_gap", "toilet_gap", "handwash_gap", "wealth_index", "nightlights", "built_up"]].round(2).to_string())
print(st[FEATURES].corrwith(st.product_gap, method="spearman").round(2).to_dict())
