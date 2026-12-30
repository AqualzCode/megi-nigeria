"""Pull roads and services out of the OpenStreetMap extract and turn them into distance layers (km)."""
import numpy as np, osmium
from scipy.ndimage import distance_transform_edt
from config import RAW
N0, W0, R, H, W = 14, 2, 120, 1200, 1560
KINDS = {"pharmacy": {"amenity": {"pharmacy"}, "shop": {"chemist"}, "healthcare": {"pharmacy"}},
         "health": {"amenity": {"clinic", "hospital", "doctors"}, "healthcare": {"clinic", "hospital", "centre"}},
         "school": {"amenity": {"school"}},
         "market": {"amenity": {"marketplace"}, "shop": {"supermarket", "convenience", "general"}},
         "toilet_water": {"amenity": {"toilets", "drinking_water", "water_point"}, "man_made": {"water_well", "borehole", "water_tap"}}}
MAJOR = {"motorway", "trunk", "primary", "secondary"}
g = {k: np.zeros((H, W), "int32") for k in list(KINDS) + ["major_road", "any_road"]}
def add(k, lon, lat):
    r, c = int((N0 - lat) * R), int((lon - W0) * R)
    if 0 <= r < H and 0 <= c < W: g[k][r, c] += 1
fp = osmium.FileProcessor(str(RAW / "nigeria.osm.pbf")).with_locations().with_filter(
    osmium.filter.KeyFilter("amenity", "shop", "healthcare", "man_made", "highway"))
for o in fp:
    if o.is_relation(): continue
    t = o.tags; hw = t.get("highway")
    if o.is_way():
        pts = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
        if not pts: continue
        if hw:
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] or pts):      # walk along each segment so long straight roads leave no gaps
                m = int(max(abs(x1 - x0), abs(y1 - y0)) * R * 1.5) + 1
                for i in range(m):
                    x, y = x0 + (x1 - x0) * i / m, y0 + (y1 - y0) * i / m
                    add("any_road", x, y)
                    if hw in MAJOR: add("major_road", x, y)
            continue
        lon, lat = np.mean(pts, 0)
    else: lon, lat = o.location.lon, o.location.lat
    for k, rule in KINDS.items():
        if any(t.get(a) in v for a, v in rule.items()): add(k, lon, lat)
out = {}
for k, a in g.items():
    # rows are 0.925 km; columns shrink with latitude (cos 9 deg = 0.988 at mid-country)
    out["dist_" + k] = distance_transform_edt(a == 0, sampling=(0.925, 0.925 * 0.988)).astype("float32")
    if k in KINDS: out["n_" + k] = a.astype("float32")
    print(k, int(a.sum()))
np.savez_compressed(RAW / "osm.npz", **out)
