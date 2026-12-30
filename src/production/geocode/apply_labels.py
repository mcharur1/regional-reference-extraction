"""Decide, for every string that prepare_geocode.py marked send_to_google, what really goes to Google (labels v2 + AMB context decisions). Nothing is modified in place.
Inputs  (src/production/runs/<c>_geocode/): <c>_geocode_mapping.csv, <c>_string_labels_v2.csv, <c>_amb_strings.csv (from amb_judge.py)
Outputs (same folder):
  <c>_geocode_mapping_v2.csv   the mapping with new columns: route, label, lookup_query, send_id, hint_state, confidence  (resolution is updated: local_state / country_level / not_geographic / not_geocoded:<label> / send_to_google)
  <c>_geocode_to_send_v2.csv   what goes to Google: send_id, geocode_query, region, hint_state, qtype, confidence, n_strings, n_references   (strings with the same lookup query share one send_id)
  <c>_geocode_summary_v2.json  counts
Routes:  SP/SI -> lookup form (or the string if empty);  AMB with context judge: domestic reading -> send (state hint), foreign / national government / other / unclear -> not geocoded,
         mixed readings or too few references for the judge -> send, flagged;  NAT, MR, FP, FI, SUP, NP -> not geocoded.
  python src/production/geocode/apply_labels.py --country can"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from prepare_geocode import resolve, tokenize, nk, canonical_state, REGION, RUNS, MAX_QUERY_WORDS, words_only

NOT_GEO = {"NAT", "MR", "FP", "FI", "SUP", "NP"}
DOMESTIC = {"domestic_place", "domestic_institution"}
NONDOM = {"foreign": "amb_foreign", "national_government": "amb_national_government", "other": "amb_other", "unclear": "amb_unclear"}

def cost(n, free=10000):
    """Geocoding API tiers per month (my formula): first 10k free, then $5 /1k to 100k, $4 to 500k, $3 to 1M, $1.5 to 5M."""
    tiers = [(100000, 5.0), (500000, 4.0), (1000000, 3.0), (5000000, 1.5)]; tot, prev = 0.0, 0
    for top, p in tiers:
        k = max(0, min(n, top) - max(prev, free)); tot += k / 1000 * p; prev = top
    return tot

import local_state as LS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--country", required=True); a = ap.parse_args(); c = a.country; d = RUNS / f"{c}_geocode"
    m = pd.read_csv(d / f"{c}_geocode_mapping.csv", dtype=str, keep_default_na=False); m["n_references"] = m.n_references.astype(int)
    lab = pd.read_csv(d / f"{c}_string_labels_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("query_id")
    amb = pd.read_csv(d / f"{c}_amb_strings.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("query_id") if (d / f"{c}_amb_strings.csv").exists() else pd.DataFrame()
    cols = {k: [] for k in ["route", "label", "lookup_query", "hint_state", "qtype", "confidence"]}
    res, rule, state = [], [], []
    for r in m.itertuples():
        route = label = q = hint = qt = conf = ""; rs, ru, st = r.resolution, r.rule, r.State
        if r.resolution == "send_to_google":
            L = lab.loc[r.query_id] if r.query_id in lab.index else None
            label = L.label if L is not None else "MISSING"
            if label in ("SP", "SI"):
                route, q, qt, conf = "send", (L.lookup or r.geocode_query), (L.lookup_type or "I"), "normal"
            elif label == "AMB":
                A = amb.loc[r.query_id] if (len(amb) and r.query_id in amb.index) else None
                if A is None or A.top_reading in ("error", ""):
                    route, q, conf = "send_flagged_amb_tail", r.geocode_query, "amb_tail"
                elif A.top_reading in NONDOM and float(A.share) >= 0.5:
                    route, rs = "not_geocoded:" + NONDOM[A.top_reading], "not_geocoded:" + NONDOM[A.top_reading]
                elif A.top_reading in DOMESTIC and float(A.share) >= 0.5:
                    hint = canonical_state(A.top_state) if (A.top_state and float(A.state_share) >= 0.5) else ""
                    route, q, conf, qt = "send_amb_context", (r.geocode_query + (", " + hint if hint else "")), "amb_context", "P"
                else:
                    route, q, conf = "send_flagged_amb_mixed", r.geocode_query, "amb_mixed"
            elif label in NOT_GEO:
                route, rs = "not_geocoded:" + label, "not_geocoded:" + label
            else:
                route, q, conf = "send_flagged_unlabelled", r.geocode_query, "unlabelled"
            if route == "send":                       # explicit place name in the string (hospital of Zurich -> Zurich): resolve locally, no Google
                lst = (LS.scan(c, r.geocode_query) if label == "SI" else None) or LS.exact(c, q) or LS.scan(c, q)
                if lst: rs, ru, st, route, q = "local_state", "local_table|" + label, lst, "local_state", ""
                elif label == "SI": q, qt = (L.lookup if (L.lookup and L.lookup_type == "I") else r.geocode_query), "I"   # no place named: keep the organisation, never the bare state
            if q:                                     # the lookup form may be fully explained by the gazetteer: no Google needed
                t = tokenize(q); g = resolve(t, r.country, r.categories.split("|")[0]) if len(words_only(t)) <= MAX_QUERY_WORDS else None
                if g and conf == "normal":
                    if g[0] == "state": rs, ru, st, route = "local_state", "lookup_form|" + g[2], g[1], "local_state"
                    elif g[0] in ("country", "supra"): rs, ru, route = "country_level", f"lookup_form|{g[0]}:{g[1]}", "country_level"
                    else: rs, ru, route = "not_geographic", "lookup_form|" + g[2], "not_geographic"
                    q = ""
        for k, v in zip(cols, [route, label, q, hint, qt, conf]): cols[k].append(v)
        res.append(rs); rule.append(ru); state.append(st)
    m["resolution_v1"] = m.resolution; m["resolution"], m["rule"], m["State"] = res, rule, state
    for k, v in cols.items(): m[k] = v
    CW = {"aus": ["australia"], "che": ["switzerland", "schweiz", "suisse", "svizzera", "swiss"], "esp": ["spain", "espana"], "por": ["portugal"], "tur": ["turkey", "turkiye"],
          "can": ["canada"], "mex": ["mexico"], "usa": ["usa", "us", "united states", "america"]}.get(c, [])
    def drop_cn(q):                                   # the country filter does the job: "Victoria Australia" -> "Victoria"
        t = [x.strip() for x in q.replace(",", " , ").split(" ") if x]; k = nk(q).split()
        for w in CW:
            n = len(w.split())
            if len(k) > n and k[-n:] == w.split():
                t2 = q.rstrip(" ,")
                return t2[: len(t2) - len(w)].rstrip(" ,") if t2.lower().endswith(w) else q
        return q
    m["lookup_query"] = m.lookup_query.map(lambda q: drop_cn(q) if q else q)
    s = m[m.lookup_query != ""].copy(); s["nkq"] = s.lookup_query.map(nk)
    s["send_id"] = [f"{c}_s_{hashlib.sha1(k.encode()).hexdigest()[:10]}" for k in s.nkq]
    m["send_id"] = m.query_id.map(dict(zip(s.query_id, s.send_id))).fillna("")
    ts = (s.groupby("send_id").agg(geocode_query=("lookup_query", lambda x: x.value_counts().index[0]), hint_state=("hint_state", lambda x: x[x != ""].mode().iloc[0] if (x != "").any() else ""),
          qtype=("qtype", lambda x: x.mode().iloc[0]), confidence=("confidence", lambda x: "normal" if (x == "normal").any() else x.mode().iloc[0]),
          n_strings=("query_id", "size"), n_references=("n_references", "sum")).reset_index())
    ts["region"] = REGION.get(c, ""); ts = ts[["send_id", "geocode_query", "region", "hint_state", "qtype", "confidence", "n_strings", "n_references"]]
    m.to_csv(d / f"{c}_geocode_mapping_v2.csv", index=False, encoding="utf-8-sig"); ts.to_csv(d / f"{c}_geocode_to_send_v2.csv", index=False, encoding="utf-8-sig")
    by = m.groupby("resolution").n_references.agg(["count", "sum"]); summ = {"google_queries": int(len(ts)), "est_cost_usd_alone": round(cost(len(ts)), 0),
           "by_resolution": {k: {"strings": int(v["count"]), "references": int(v["sum"])} for k, v in by.iterrows()},
           "send_by_confidence": ts.groupby("confidence").agg(queries=("send_id", "size"), refs=("n_references", "sum")).to_dict("index")}
    json.dump(summ, open(d / f"{c}_geocode_summary_v2.json", "w"), indent=1, default=int)
    print(f"{c}: Google queries {len(ts):,} (before: {int((m.resolution_v1 == 'send_to_google').sum()):,})"); print(by.to_string())
    print(ts.groupby("confidence").agg(queries=("send_id", "size"), refs=("n_references", "sum")).to_string())
if __name__ == "__main__": main()
