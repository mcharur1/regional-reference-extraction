"""Label every unique string that would be sent to Google, BEFORE geocoding (option C). Finals are never modified.
Each string gets ONE label from the judge (string + country + category only, no speech):
  SP  subnational place in the country (state, province, region, city, town, county, canton, river, park, street, building ... and their adjectives: 'Victorian')
  SI  institution, company, school, hospital, organisation, event venue located in the country (national ones too: they are geocoded to their seat)
  NAT the country itself, its nationality / people / language adjective, or 'nationwide' ('Switzerland', 'Schweizer', 'española')
  MR  multi-state / multi-province region ('Midwest', 'Northeast', 'Appalachia', 'Atlantic region') -> not geocodable to one state
  FP  place outside the country (a foreign country, city or region)
  FI  institution or company based outside the country
  SUP supranational or international body or world region (EU, UN, NATO, 'Europe', 'Middle East')
  NP  not a place or institution (person, event, group of people, concept, fragment, OCR noise)
  AMB could be a domestic place or a well-known foreign one ('Washington', 'Moscow', 'Paris' in the USA): needs the speech context
Only SP and SI go to Google. AMB goes to the context judge. The rest are not geocoded.
  python src/production/geocode/label_strings.py prompts  --country usa [--subset N --tag run2] [--batch submit]   # dry run without --batch
  python src/production/geocode/label_strings.py collect  --country usa [--tag run2]
  python src/production/geocode/label_strings.py sample   [--n 60]       # blind validation sheet (480 strings) to code by hand; needs no labels, can be done now
  python src/production/geocode/label_strings.py score                  # accuracy / kappa of the judge against your coding
Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env."""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd

RUNS = Path(__file__).resolve().parent.parent / "runs"
CODES = ["SP", "SI", "NAT", "MR", "FP", "FI", "SUP", "NP", "AMB"]
COUNTRY = dict(aus="Australia", can="Canada", che="Switzerland", esp="Spain", mex="Mexico", por="Portugal", tur="Turkey", usa="the United States")
INSTR = """You label search strings that were extracted from parliamentary speeches of {country}. Each string will be sent to a geocoder to find the state/province/region it belongs to. [C_1] = the speech talks about a regional place, [C_2] = an institution that is not the national government.
Give each numbered string exactly one code:
SP = a place inside {country} below national level (state, province, region, city, town, county, river, park, street, building...), also the adjective or people of such a place ('Victorian', 'Catalan').
SI = an institution, company, school, hospital, club or organisation located in {country} (national ones too: they are geocoded to their seat).
NAT = the country {country} itself, its nationality / people / language adjective, or 'nationwide' ('Swiss', 'española').
MR = a region spanning several states/provinces ('Midwest', 'Northeast', 'Appalachia', 'Atlantic region').
FP = a country, city or region outside {country}.
FI = an institution or company based outside {country}.
SUP = a supranational or international body, or a world region (EU, UN, NATO, 'Europe', 'Middle East').
NP = not a place or institution (a person, event, group of people, concept, fragment of a name, OCR noise).
AMB = could equally be a place in {country} or a well-known place abroad, so the string alone cannot decide ('Washington', 'Moscow', 'Paris' for the USA).
Strings may be in the national language(s) of {country}. Answer JSON only: {{"labels":["SP","NP",...]}} with exactly one code per string, in order."""

INSTR2 = """You label search strings extracted from parliamentary speeches of {country}. Each string will be sent to a geocoder to find the state/province/region it belongs to. [C_1] = the speech talks about a regional place, [C_2] = an institution that is not the national government.
For each numbered string give a code AND a lookup form.
CODES (exactly one):
SP = a place inside {country} below national level (state, province, region, canton, city, town, county, district, river, park, street, building...). Also a demonym or adjective of such a place ('Victorian', 'catalan', 'catalanes'), and a fragment, group or body that is clearly tied to ONE such place ('Florida congressional delegation', 'Lausanner Modell', 'Phoenicians' for Phoenix, 'Angeles' for Los Angeles).
SI = an institution, company, school, hospital, club or organisation of {country} that has ONE clear headquarters or seat that can easily be found in {country} (national bodies, banks, broadcasters, airlines, universities, a named local institution...). It MUST be an institution of {country}; one based abroad is FI.
NAT = {country} itself, its nationality / people / language adjective, or 'nationwide' ('Swiss', 'española').
MR = a region spanning several states/provinces ('Midwest', 'Appalachia', 'Atlantic region').
FP = a country, city or region outside {country}.
FI = an institution or company based outside {country}.
SUP = a supranational or international body, or a world region (EU, UN, NATO, 'Europe', 'Middle East').
NP = not a place or institution: a person, event, concept, OCR noise, or a generic or very small local group / club / choir / home whose seat could not be found on a map without more information.
AMB = the string alone does NOT tell the state/province: (a) several places of that name exist in different states/provinces of {country} ('Juarez', 'Cocula', 'San Jeronimo', 'Saint-Bernard'); (b) an organisation with no single headquarters (many local branches or one per state: 'Rural Fire Service', 'Community Living', 'Registro Civil'); (c) it could be a domestic place or a well-known foreign one ('Washington', 'Paris' in the USA); (d) a nickname or epithet for a place ('Rhonestadt').
LOOKUP FORM q and type t:
- SP: q = the place in its standard local form, in the language of the country ('catalanes' -> 'Cataluña', 'Angeles' -> 'Los Angeles', 'Lausanner Modell' -> 'Lausanne'). t = "P".
- SI whose text contains a place of {country} ('des ehemaligen Zeughauses Bern', 'Merrillville Kiwanis Club', 'Gobierno de Andalucía'): q = that place (with its state/province if you are sure: 'Merrillville, Indiana'). t = "P".
- SI with no place in the string: q = the institution's name, cleaned. t = "I".
- every other code: q = "" and t = "".
Use only what you know about the string, do not invent. If you are not sure of a place, use AMB.
Answer JSON only: {{"items":[{{"l":"SP","q":"Cataluña","t":"P"}}, ...]}} with exactly one item per string, in order."""

def mapping(c):
    m = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_mapping.csv", dtype=str, keep_default_na=False)
    m["n_references"] = m.n_references.astype(int)
    return m[m.resolution == "send_to_google"].reset_index(drop=True)

def paths(c, tag):
    d = RUNS / f"{c}_geocode"
    return d / f"{c}_labels_{tag}_meta.json", d / f"{c}_labels_{tag}_batch.json", d / f"{c}_labels_{tag}_input.jsonl", d / f"{c}_string_labels_{tag}.csv"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect", "sample", "score", "merge"])
    ap.add_argument("--country"); ap.add_argument("--model"); ap.add_argument("--tag", default="main"); ap.add_argument("--subset", type=int)
    ap.add_argument("--per-request", type=int, default=25); ap.add_argument("--batch", choices=["submit"]); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--sheet", action="store_true", help="only the strings of the validation sheet"); ap.add_argument("--errors-of", help="prompts: only the strings that came back ERR in this tag"); ap.add_argument("--into", help="merge: tag whose ERR rows are replaced by --tag"); ap.add_argument("--test", action="store_true", help="sample: fresh held-out test sheet (excludes the validation sheet)"); ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args()
    from dotenv import load_dotenv; load_dotenv(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE")
    if a.cmd == "sample": return sample(a)
    if a.cmd == "score": return score(a)
    if a.cmd == "merge":   # python label_strings.py merge --country c --tag v2r --into v2
        c = a.country; new = pd.read_csv(paths(c, a.tag)[3], dtype=str, keep_default_na=False, encoding="utf-8-sig"); op = paths(c, a.into)[3]
        old = pd.read_csv(op, dtype=str, keep_default_na=False, encoding="utf-8-sig"); nl = new.set_index("query_id"); fix = old.label.eq("ERR") & old.query_id.isin(nl.index[nl.label != "ERR"])
        for col in ["label", "lookup", "lookup_type"]: old.loc[fix, col] = old.loc[fix, "query_id"].map(nl[col])
        old.to_csv(op, index=False, encoding="utf-8-sig"); print(f"{c}: {fix.sum()} ERR rows replaced; {old.label.eq('ERR').sum()} still ERR"); return
    c = a.country; meta_p, bj, inp, out = paths(c, a.tag)
    if a.cmd == "prompts":
        m = mapping(c)
        if a.sheet:
            h = pd.read_csv(RUNS / "label_validation_sheet.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
            m = m[m.query_id.isin(h[h.country == c].query_id)].reset_index(drop=True)
        if a.errors_of:
            e = pd.read_csv(paths(c, a.errors_of)[3], dtype=str, keep_default_na=False, encoding="utf-8-sig"); m = m[m.query_id.isin(e[e.label == "ERR"].query_id)].reset_index(drop=True)
        if a.subset: m = m.sample(min(a.subset, len(m)), random_state=1).reset_index(drop=True)
        v2 = a.tag.startswith("v2"); ins = (INSTR2 if v2 else INSTR).format(country=COUNTRY[c]); reqs, meta = [], []
        for i in range(0, len(m), a.per_request):
            ch = m.iloc[i:i + a.per_request]
            body = "\n".join(f"{j+1}. [{cat.split('|')[0] if '|' not in cat else 'C_1/C_2'}] {q}" for j, (q, cat) in enumerate(zip(ch.geocode_query, ch.categories)))
            reqs.append(ins + "\n\nStrings:\n" + body); meta.append(list(ch.query_id))
        tin = sum(len(r) for r in reqs) / 4; tout = len(m) * (16 if v2 else 3)
        est = (tin * a.price_in + tout * a.price_out) / 1e6 * 0.5
        print(f"{c}: {len(m):,} strings, {len(reqs):,} requests, ~{tin/1e6:.1f}M input tokens, ~{tout/1e6:.1f}M output tokens, model {a.model}; "
              f"est. batch cost ~${est:,.0f} (at ${a.price_in}/${a.price_out} per M tokens, batch = half price; estimate)")
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
        with open(inp, "w", encoding="utf-8") as f:
            for i, r in enumerate(reqs):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model,
                        "messages": [{"role": "user", "content": r}], "response_format": {"type": "json_object"}}}) + "\n")
        json.dump({"ids": meta, "q": dict(zip(m.query_id, m.geocode_query)), "cat": dict(zip(m.query_id, m.categories)), "n": dict(zip(m.query_id, m.n_references))}, open(meta_p, "w"))
        b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id, "model": a.model}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(reqs):,} requests)."); return
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
    print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
    if b.status != "completed": print("Not finished yet. Run this command again later."); return
    meta = json.load(open(meta_p)); res = {}
    for line in cl.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        try:
            js = json.loads(o["response"]["body"]["choices"][0]["message"]["content"])
            res[int(o["custom_id"])] = js["items"] if "items" in js else [{"l": x, "q": "", "t": ""} for x in js["labels"]]
        except Exception: pass
    rows, bad = [], 0
    for i, ids in enumerate(meta["ids"]):
        lab = res.get(i)
        if not lab or len(lab) != len(ids) or any((not isinstance(x, dict)) or x.get("l") not in CODES for x in lab): lab = [{"l": "ERR", "q": "", "t": ""}] * len(ids); bad += len(ids)
        for q, l in zip(ids, lab): rows.append((q, meta["q"][q], meta["cat"][q], int(meta["n"][q]), l["l"], str(l.get("q", "") or ""), str(l.get("t", "") or "")))
    d = pd.DataFrame(rows, columns=["query_id", "geocode_query", "categories", "n_references", "label", "lookup", "lookup_type"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{c}: {len(d):,} strings labelled, {bad} unusable (label ERR; re-run those)")
    print(d.groupby("label").n_references.agg(["count", "sum"]).rename(columns={"count": "strings", "sum": "refs"}).to_string())

def sample(a):
    """Blind validation sheet drawn from the mapping files (no labels needed): per country half random strings, half drawn in proportion to references."""
    rows = []; off = 10 if a.test else 0
    used = pd.read_csv(RUNS / "label_validation_sheet.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig") if a.test else None
    for c in COUNTRY:
        m = mapping(c)[["query_id", "geocode_query", "categories", "n_references", "variants"]]
        if a.test: m = m[~m.query_id.isin(used[used.country == c].query_id)].reset_index(drop=True)
        s1 = m.sample(a.n // 2, random_state=5 + off); rest = m.drop(s1.index)
        key = np.random.default_rng(6 + off).random(len(rest)) ** (1.0 / rest.n_references.clip(lower=1).to_numpy())   # weighted draw without replacement (Efraimidis-Spirakis)
        s2 = rest.iloc[np.argsort(-key)[:a.n - a.n // 2]]
        x = pd.concat([s1.assign(draw="random"), s2.assign(draw="by_references")]); x["country"] = c; rows.append(x)
    x = pd.concat(rows).sample(frac=1, random_state=9 + off); fn = "label_test_sheet.csv" if a.test else "label_validation_sheet.csv"
    x[["country", "query_id", "geocode_query", "categories", "n_references", "variants", "draw"]].assign(human_label="", note="").to_csv(RUNS / fn, index=False, encoding="utf-8-sig")   # BOM so Excel/Numbers open it as UTF-8
    print(f"Wrote {len(x)} strings to {RUNS / fn}. Fill human_label with one of {CODES}. (Model labels are not in this file.)")

def score(a):
    h = pd.read_csv(RUNS / "label_validation_sheet.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    mo = pd.concat([pd.read_csv(paths(c, a.tag)[3], dtype=str, keep_default_na=False)[[x for x in ["query_id", "label", "lookup", "lookup_type"] if x in pd.read_csv(paths(c, a.tag)[3], nrows=0).columns]].assign(country=c) for c in COUNTRY if paths(c, a.tag)[3].exists()])
    d = h.merge(mo, on=["country", "query_id"]); d = d[d.human_label.str.strip() != ""]; d["human_label"] = d.human_label.str.strip().str.upper()
    print(f"{len(d)} coded strings"); acc = (d.human_label == d.label).mean(); print(f"accuracy {acc:.3f}")
    pe = sum((d.human_label == k).mean() * (d.label == k).mean() for k in CODES); print(f"Cohen's kappa {(acc - pe) / (1 - pe):.3f}")
    geo = lambda s: s.isin(["SP", "SI"]); print(f"geocode / do-not-geocode agreement {(geo(d.human_label) == geo(d.label)).mean():.3f}")
    print(pd.crosstab(d.human_label, d.label).to_string())
    d[d.human_label != d.label][[x for x in ["country", "geocode_query", "categories", "n_references", "human_label", "label", "lookup", "note"] if x in d.columns]].sort_values("n_references", key=lambda x: x.astype(int), ascending=False).to_csv(RUNS / f"label_validation_disagreements_{a.tag}.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__": main()
