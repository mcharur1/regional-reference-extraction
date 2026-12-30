"""
src/production/geocode/geocode_google.py -- Google Geocoding for the strings in <c>_geocode_to_send_v2.csv (one row per send_id).
Query = address=<string>, components=country:<ISO2> (the country filter does what "Victoria Australia" did by hand); key from .env G_GEOCODE_API_KEY (never printed).
Resumable: answers are appended to <c>_geocode_results_v2.csv, finished send_ids are skipped.  Flags mark answers that need a second look (they go to the next step, never silently into the State column).
  python src/production/geocode/geocode_google.py --test                        one call, checks the key and billing
  python src/production/geocode/geocode_google.py --country aus --pilot 150     random sample (+ --include "kiwanis,plastic collective,catalan,zeughaus")
  python src/production/geocode/geocode_google.py --country aus                 everything not done yet
  --variant filter|bare|text   filter (default) = country filter; bare = no country; text = string + ", <Country>" (pilot comparison only, written to <c>_geocode_pilot_<variant>.csv)
"""
import os, sys, time, json, argparse, threading, csv
from concurrent.futures import ThreadPoolExecutor
import requests, pandas as pd
from dotenv import load_dotenv
from prepare_geocode import RUNS, nk
load_dotenv()
URL = "https://maps.googleapis.com/maps/api/geocode/json"
ISO = {"aus": "AU", "can": "CA", "che": "CH", "esp": "ES", "mex": "MX", "por": "PT", "tur": "TR", "usa": "US"}
NAME = {"aus": "Australia", "can": "Canada", "che": "Switzerland", "esp": "Spain", "mex": "Mexico", "por": "Portugal", "tur": "Turkey", "usa": "United States"}
COLS = ["send_id", "query", "variant", "status", "n_results", "formatted_address", "admin1", "country_code", "types", "place_id", "partial_match", "location_type", "lat", "lng", "n_admin1", "admin1_all", "flags"]
_lock = threading.Lock(); _last = [0.0]

def pace(qps):
    with _lock:
        w = _last[0] + 1.0 / qps - time.time()
        if w > 0: time.sleep(w)
        _last[0] = time.time()

def comp(res, t):
    for x in res.get("address_components", []):
        if t in x["types"]: return x["long_name"], x["short_name"]
    return "", ""

def call(key, q, cc, variant):
    p = {"key": key, "address": q + (", " + NAME[cc] if variant == "text" else "")}
    if variant == "filter": p["components"] = "country:" + ISO[cc]
    for k in range(4):
        try:
            j = requests.get(URL, params=p, timeout=30).json()
            if j.get("status") in ("OVER_QUERY_LIMIT", "UNKNOWN_ERROR"): time.sleep(2 ** k); continue
            return j
        except Exception as e:
            time.sleep(2 ** k)
    return {"status": "ERROR", "results": []}

def row(r, key, cc, variant, qps):
    pace(qps); j = call(key, r.geocode_query, cc, variant); res = j.get("results", []); st = j.get("status", "")
    o = {k: "" for k in COLS}; o.update(send_id=r.send_id, query=r.geocode_query, variant=variant, status=st, n_results=len(res)); fl = []
    if res:
        a = res[0]; o.update(formatted_address=a["formatted_address"], admin1=comp(a, "administrative_area_level_1")[0], country_code=comp(a, "country")[1],
                             types="|".join(a["types"]), place_id=a["place_id"], partial_match=str(a.get("partial_match", False)),
                             location_type=a["geometry"]["location_type"], lat=a["geometry"]["location"]["lat"], lng=a["geometry"]["location"]["lng"])
        ad = {comp(x, "administrative_area_level_1")[0] for x in res} - {""}; o["n_admin1"] = len(ad); o["admin1_all"] = "|".join(sorted(ad))
        if o["country_code"] != ISO[cc]: fl.append("other_country")
        if o["partial_match"] == "True": fl.append("partial_match")
        if len(ad) > 1: fl.append("spread")
        if not o["admin1"]: fl.append("no_state")
        if set(a["types"]) & {"country"} or (not set(a["types"]) - {"political", "administrative_area_level_1"} and nk(r.geocode_query) != nk(o["admin1"])): fl.append("coarse")
        qw = [w for w in nk(r.geocode_query).split() if len(w) >= 4]
        if qw and not any(w in nk(o["formatted_address"]) for w in qw): fl.append("name_mismatch")
        if getattr(r, "hint_state", "") and o["admin1"]:
            h, g = nk(r.hint_state), nk(o["admin1"])
            if not (h == g or h in g or g in h): fl.append("hint_mismatch")        # "Región de Murcia" vs "Murcia" is the same state
    elif st == "ZERO_RESULTS": fl.append("no_result")
    else: fl.append("api_" + st)
    o["flags"] = "|".join(fl); return o

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--country"); ap.add_argument("--test", action="store_true"); ap.add_argument("--pilot", type=int); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--include", default=""); ap.add_argument("--qtype", default=""); ap.add_argument("--variant", default="filter", choices=["filter", "bare", "text"]); ap.add_argument("--qps", type=float, default=30); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); key = os.getenv("G_GEOCODE_API_KEY")
    if not key: sys.exit("G_GEOCODE_API_KEY is not set in .env")
    if a.test:
        j = call(key, "Victoria", "aus", "filter"); r = j.get("results", [{}])[0]
        print("status:", j.get("status"), "|", r.get("formatted_address"), "|", j.get("error_message", "")); return
    cc = a.country; d = RUNS / f"{cc}_geocode"; t = pd.read_csv(d / f"{cc}_geocode_to_send_v2.csv", dtype=str, keep_default_na=False)
    if a.qtype: t = t[t.qtype == a.qtype]
    pilot = a.pilot is not None
    out = d / (f"{cc}_geocode_pilot_{a.variant}.csv" if pilot else f"{cc}_geocode_results_v2.csv")
    if pilot:
        t["n_references"] = t.n_references.astype(int); inc = [x.strip().lower() for x in a.include.split(",") if x.strip()]
        forced = t[t.geocode_query.str.lower().map(lambda q: any(i in q for i in inc))] if inc else t.iloc[:0]
        rest = t.drop(forced.index); half = a.pilot // 2
        t = pd.concat([forced, rest.sample(min(half, len(rest)), random_state=a.seed), rest.sort_values("n_references", ascending=False).head(half)]).drop_duplicates("send_id")
    done = set(pd.read_csv(out, dtype=str, keep_default_na=False).send_id) if out.exists() else set()
    todo = list(t[~t.send_id.isin(done)].itertuples()); print(f"{cc}: {len(t)} strings, {len(done)} already done, {len(todo)} to send ({a.variant})")
    new = not out.exists(); f = open(out, "a", newline="", encoding="utf-8-sig"); w = csv.DictWriter(f, COLS)
    if new: w.writeheader()
    n = 0; t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for o in ex.map(lambda r: row(r, key, cc, a.variant, a.qps), todo):
            w.writerow(o); n += 1
            if n % 500 == 0: f.flush(); print(f"  {n}/{len(todo)}  {n / (time.time() - t0):.1f}/s", flush=True)
    f.close(); print("done", n)

if __name__ == "__main__": main()
