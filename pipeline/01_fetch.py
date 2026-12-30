"""Download survey indicators (DHS public API) and open geodata. Re-running skips finished files."""
import json, sys, concurrent.futures as cf
import requests
from config import RAW, SURVEY, ISO3

S = requests.Session(); S.headers["User-Agent"] = "megi-pipeline/0.1"
DHS = "https://api.dhsprogram.com/rest/dhs/data?indicatorIds={}&surveyIds=" + SURVEY + "&breakdown=subnational&f=json&perpage=1000"
IND = ["WS_MHYG_W_DSP","WS_MHYG_W_RSP","WS_MHYG_W_TAM","WS_MHYG_W_CUP","WS_MHYG_W_CLT","WS_MHYG_W_NON",
       "WS_MHYG_W_PRV","WS_MHYG_W_PRA","WS_MHYG_W_NM1","WS_MHYG_W_UN1","WS_MHYG_W_UN2",
       "WS_TLET_P_BAS","WS_TLET_P_NFC","WS_TLET_P_UNW","WS_HNDW_P_BAS","WS_HNDW_P_UN1",
       "HC_WIXQ_P_LOW","HC_WIXQ_P_2ND","HC_WIXQ_P_MID","HC_WIXQ_P_4TH","HC_WIXQ_P_HGH"]
GSW = "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/occurrence_{}v1_4_2021.tif"
jobs = {f"dhs_{i}.json": DHS.format(i) for i in IND}
jobs["pop.tif"] = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2024/NGA/v1/1km_ua/constrained/nga_pop_2024_CN_1km_R2025A_UA_v1.tif"
jobs["nigeria.osm.pbf"] = "https://download.geofabrik.de/africa/nigeria-latest.osm.pbf"
jobs["ntl.tif"] = "https://zenodo.org/api/records/17294744/files/nightlights.average_viirs.v21_m_500m_s_20240101_20241231_go_epsg4326_v20250904.tif/content"
for t in ("0E_10N", "10E_10N", "0E_20N", "10E_20N"):
    jobs[f"water_{t}.tif"] = GSW.format(t)
for age in (15, 20, 25, 30, 35, 40, 45):          # women by five-year age group, 1 km
    jobs[f"women_{age}.tif"] = f"https://data.worldpop.org/GIS/AgeSex_structures/Global_2015_2030/R2025A/2024/NGA/v1/1km_ua/constrained/nga_f_{age}_2024_CN_1km_R2025A_UA_v1.tif"
for lvl in ("ADM1", "ADM2"):
    m = S.get(f"https://www.geoboundaries.org/api/current/gbOpen/{ISO3}/{lvl}/", timeout=60).json()
    jobs[f"{lvl}.geojson"] = m["gjDownloadURL"]

def get(kv):
    name, url = kv; out = RAW / name
    if out.exists() and out.stat().st_size: return name, "cached"
    tmp = out.with_suffix(out.suffix + ".part")
    with S.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for c in r.iter_content(1 << 20): f.write(c)
    tmp.rename(out)
    return name, f"{out.stat().st_size/1e6:.1f} MB"

bad = 0
with cf.ThreadPoolExecutor(8) as ex:
    futs = {ex.submit(get, kv): kv[0] for kv in jobs.items()}
    for f in cf.as_completed(futs):
        try: print(*f.result(), flush=True)
        except Exception as e: bad += 1; print("FAILED", futs[f], e, flush=True)
sys.exit(bool(bad))
