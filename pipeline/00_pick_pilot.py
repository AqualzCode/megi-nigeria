"""Score every DHS survey with menstrual hygiene questions: how much do regions really differ, beyond survey noise?"""
import collections, concurrent.futures as cf
import numpy as np, pandas as pd, requests
from config import OPEN
U = "https://api.dhsprogram.com/rest/dhs/"
ids = ["DSP", "RSP", "TAM", "CUP", "PRV", "UN1", "UN2"]
get = lambda i: requests.get(U + f"data?indicatorIds=WS_MHYG_W_{i}&breakdown=subnational&f=json&perpage=5000", timeout=90).json()["Data"]
T = collections.defaultdict(lambda: collections.defaultdict(dict)); name = {}
with cf.ThreadPoolExecutor(4) as ex:
    for i, d in zip(ids, ex.map(get, ids)):
        for x in d: T[x["SurveyId"]][x["CharacteristicLabel"]][i] = x["Value"]; name[x["SurveyId"]] = x["CountryName"]
S = {s["SurveyId"]: s for s in requests.get(U + "surveys?surveyYearStart=2021&f=json&perpage=500", timeout=60).json()["Data"]}
def stats(p, n):
    p, n = np.array(p, float), np.array(n, float); noise = np.mean(np.clip(p * (100 - p), 50, None) * 2 / n); v = p.var(ddof=1)   # design effect 2
    return round(p.mean(), 1), round(v**.5, 1), round(max(0, 1 - noise / v), 2) if v else 0
rows = []
for s, t in T.items():
    sub = {k: v for k, v in t.items() if k.startswith("..")}; t = sub if len(sub) > 5 else t
    a = [(100 - min(100, sum(v.get(k, 0) for k in ids[:4])), v["UN1"]) for v in t.values() if v.get("UN1")]; b = [(100 - v["PRV"], v["UN2"]) for v in t.values() if "PRV" in v and v.get("UN2")]
    if len(a) < 4 or len(b) < 4: continue
    m, sd, r = stats(*zip(*a)); m2, sd2, r2 = stats(*zip(*b))
    rows.append(dict(country=name[s], survey=s, clusters=S.get(s, {}).get("NumberOfSamplePoints"), regions=len(a), product_gap_mean=m, product_gap_sd=sd, product_signal_share=r, privacy_gap_mean=m2, privacy_gap_sd=sd2, privacy_signal_share=r2))
d = pd.DataFrame(rows).sort_values("product_gap_sd", ascending=False); d.to_csv(OPEN / "pilot_country_scores.csv", index=False); print(d.to_string(index=False))
