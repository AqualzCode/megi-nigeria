"""Put every satellite layer on one ~1 km grid (1/120 degree) covering Nigeria.
Cloud-hosted tiles are read remotely at reduced resolution, so only a small part of each file is downloaded."""
import warnings, concurrent.futures as cf
import numpy as np, geopandas as gpd, rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from shapely.geometry import box
from config import RAW
warnings.filterwarnings("ignore")
W0, N0, W1, S1, R = 2, 14, 15, 4, 120           # degrees; 120 cells per degree
H, W = (N0 - S1) * R, (W1 - W0) * R
T = from_origin(W0, N0, 1 / R, 1 / R)
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIPLEX="YES",
           GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", AWS_NO_SIGN_REQUEST="YES")
country = gpd.read_file(RAW / "ADM1.geojson").union_all()
WC = {"tree": (10, 95), "grass_shrub": (20, 30), "crop": (40,), "built": (50,), "bare": (60,), "wetland": (90,)}
layers = {}
def blank(): return np.full((H, W), np.nan, "float32")
def put(name, lat, lon, a):                       # a = tile whose lower-left corner is (lat, lon)
    n = a.shape[0]; r = (N0 - lat) * R - n; c = (lon - W0) * R
    r0, c0 = max(r, 0), max(c, 0); r1, c1 = min(r + n, H), min(c + n, W)
    if r1 > r0 and c1 > c0:
        layers.setdefault(name, blank())[r0:r1, c0:c1] = a[r0 - r:r1 - r, c0 - c:c1 - c]
ns = lambda la: f"{'N' if la >= 0 else 'S'}{abs(la):02d}"
def worldcover(la, lo):
    u = f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns(la)}E{lo:03d}_Map.tif"
    with rasterio.Env(**ENV), rasterio.open(u) as s: a = s.read(1, out_shape=(3600, 3600), resampling=Resampling.nearest)
    f = lambda m: m.reshape(360, 10, 360, 10).mean((1, 3)).astype("float32")
    return [("wc_" + k, la, lo, f(np.isin(a, v))) for k, v in WC.items()]
NAME = {"ndvi": "NDVI", "rgbnir": "S2RGBNIR", "swir": "SWIR"}
def s2(kind, la, lo):
    u = f"/vsicurl/https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/{kind}/2021/{ns(la)}/ESA_WorldCover_10m_2021_v200_{ns(la)}E{lo:03d}_{NAME[kind]}.tif"
    with rasterio.Env(**ENV), rasterio.open(u) as s:
        a = s.read(out_shape=(s.count, 120, 120), resampling=Resampling.average, masked=True).astype("float32").filled(np.nan)
        a = a * np.array(s.scales)[:, None, None] + np.array(s.offsets)[:, None, None]      # stored integers -> reflectance / NDVI
    return [(f"s2_{kind}_{i+1}", la, lo, b) for i, b in enumerate(a)]
tasks = [(worldcover, la, lo) for la in range(3, 15, 3) for lo in range(0, 15, 3) if box(lo, la, lo + 3, la + 3).intersects(country)]
tasks += [(s2, k, la, lo) for k in ("ndvi", "rgbnir", "swir") for la in range(4, 14) for lo in range(2, 15) if box(lo, la, lo + 1, la + 1).intersects(country)]
fail = []
with cf.ThreadPoolExecutor(24) as ex:
    fs = {ex.submit(t[0], *t[1:]): t[1:] for t in tasks}
    for f in cf.as_completed(fs):
        try:
            for x in f.result(): put(*x)
        except Exception as e: fail.append((fs[f], str(e)[:120]))
print(len(tasks), "tiles requested;", len(fail), "failed", fail[:6])

def warp(path, how, band=1, fn=None):
    with rasterio.open(path) as s:
        w = rasterio.windows.from_bounds(W0, S1, W1, N0, s.transform).round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, s.width, s.height))
        a = s.read(band, window=w).astype("float32")
        if s.nodata is not None: a[a == s.nodata] = np.nan
        if fn: a = fn(a)
        out = blank(); reproject(a, out, src_transform=s.window_transform(w), src_crs=s.crs, dst_transform=T, dst_crs="EPSG:4326", src_nodata=np.nan, dst_nodata=np.nan, resampling=how)
    return out
layers["pop"] = np.nan_to_num(warp(RAW / "pop.tif", Resampling.sum))
layers["ntl"] = np.nan_to_num(warp(RAW / "ntl.tif", Resampling.average))
gsw = [warp(RAW / f"water_{t}.tif", Resampling.average, fn=lambda a: np.where(a > 100, 0, a)) for t in ("0E_10N", "10E_10N", "0E_20N", "10E_20N")]
layers["water"] = np.nan_to_num(np.nanmax(gsw, 0))
if fail: raise SystemExit("some tiles failed; rerun")
np.savez_compressed(RAW / "grid.npz", **layers)
for k, v in sorted(layers.items()): print(f"{k:14s} nan={np.isnan(v).mean():.2f} min={np.nanmin(v):.3g} mean={np.nanmean(v):.3g} max={np.nanmax(v):.3g}")
print("population on grid (m):", layers["pop"].sum() / 1e6)
