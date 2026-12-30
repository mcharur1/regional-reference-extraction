"""
src/production/geocode/sol_multi.py -- multi-state references: macro-regions (label MR: "South", "Anadolu"...) and multi-state features (rivers, bays, basins that Google spreads over several states).
The State of such a reference is a LIST of the first-level units it covers (written "A, B, C"); a speaker's own-constituency mention counts +1 if the constituency is in the list.
US Census regions (South, Midwest, Northeast, West) are fixed tables (deterministic); everything else comes from Sol, accepted only at conf H (list must use the country's valid unit names).
  python src/production/geocode/sol_multi.py prompts [--country usa] [--batch submit]   (dry run by default)
  python src/production/geocode/sol_multi.py collect [--country usa]                    -> runs/sol_multi[_<c>].csv  (country, query_id, geocode_query, states, n_states, conf, note, source)
"""
import os, json, argparse, re, pandas as pd
from dotenv import load_dotenv
from prepare_geocode import RUNS
from sol_hq import states, CN
load_dotenv(); PER = 20
CENSUS = {  # US Census Bureau regions (DC counted in South)
 "south": "Delaware|District of Columbia|Florida|Georgia|Maryland|North Carolina|South Carolina|Virginia|West Virginia|Alabama|Kentucky|Mississippi|Tennessee|Arkansas|Louisiana|Oklahoma|Texas",
 "midwest": "Illinois|Indiana|Michigan|Ohio|Wisconsin|Iowa|Kansas|Minnesota|Missouri|Nebraska|North Dakota|South Dakota",
 "northeast": "Connecticut|Maine|Massachusetts|New Hampshire|Rhode Island|Vermont|New Jersey|New York|Pennsylvania",
 "west": "Arizona|Colorado|Idaho|Montana|Nevada|New Mexico|Utah|Wyoming|Alaska|California|Hawaii|Oregon|Washington"}
def census(c, q):
    if c != "usa": return None
    k = re.sub(r"^(the|u\.?s\.?|american)\s+", "", q.strip().lower()); return CENSUS.get(k)
def prompt(c, items):
    return (f"You are given {len(items)} names of geographic regions or geographic features (regions, rivers, bays, basins, mountain ranges...) mentioned in {CN[c]}'s national parliament (exactly as extracted; may be in the local language).\n"
            f"For each, list EVERY first-level administrative unit of {CN[c]} that the region or feature lies in, wholly or partly, using its standard geographic extent. "
            "If it is vague, has no standard extent, is foreign or international, or you are not sure, answer an empty list. Never guess.\n"
            f"Use only these names (copy the spelling): {'; '.join(states(c))}.\n"
            'Return JSON only: {"items":[{"s":["<unit>","<unit>"],"c":"H|M|L"}]} with one item per string, in the same order (H = certain, M = fairly sure, L = unsure).\n\n'
            + "\n".join(f"{i+1}. {x}" for i, x in enumerate(items)))
def load(cs):
    rows = []
    for c in cs:
        d = RUNS / f"{c}_geocode"; lab = pd.read_csv(d / f"{c}_string_labels_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        q = set(lab[lab.label == "MR"].query_id)
        sp = d / f"{c}_string_state_v2.csv"
        if sp.exists():
            s = pd.read_csv(sp, dtype=str, keep_default_na=False, encoding="utf-8-sig"); q |= set(s[(s.status == "no_state") & s.detail.str.contains("spread")].query_id)
        m = lab[lab.query_id.isin(q)]; rows += [(c, r.query_id, r.geocode_query, int(r.n_references)) for r in m.itertuples()]
    return rows
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country"); ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--effort", default="low")
    ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); tag = "multi" + ("_" + a.country if a.country else "")
    inp, meta_p, bj, out = RUNS / f"sol_{tag}_in.jsonl", RUNS / f"sol_{tag}_meta.json", RUNS / f"sol_{tag}_batch.json", RUNS / f"sol_{tag}.csv"
    rows = load([a.country] if a.country else list(CN)); fixed = [r for r in rows if census(r[0], r[2])]; send = [r for r in rows if not census(r[0], r[2])]
    reqs, ids = [], []
    for c in dict.fromkeys(r[0] for r in send):
        rc = [r for r in send if r[0] == c]
        for i in range(0, len(rc), PER): ch = rc[i:i + PER]; reqs.append(prompt(c, [x[2] for x in ch])); ids.append([x[:3] for x in ch])
    if a.cmd == "prompts":
        print(f"{len(rows):,} strings ({sum(r[3] for r in rows):,} references): {len(fixed)} fixed Census-region strings, {len(send):,} to Sol in {len(reqs):,} requests; est. batch cost ~${(sum(len(r) for r in reqs)/4*a.price_in + len(send)*40*a.price_out)/1e6*0.5:,.2f}")
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
        with open(inp, "w", encoding="utf-8") as f:
            for i, r in enumerate(reqs): f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort, "messages": [{"role": "user", "content": r}], "response_format": {"type": "json_object"}}}) + "\n")
        json.dump(ids, open(meta_p, "w")); b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(reqs):,} requests)."); return
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
    print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
    if b.status != "completed": print("Not finished yet. Run this command again later."); return
    meta = json.load(open(meta_p)); res = {}; tin = tout = 0
    for line in cl.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        try:
            body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0); res[int(o["custom_id"])] = json.loads(body["choices"][0]["message"]["content"])["items"]
        except Exception: pass
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*a.price_in+tout*a.price_out)/1e6*0.5:,.2f}")
    o_rows = [(c, qid, q, ", ".join(census(c, q).split("|")), len(census(c, q).split("|")), "H", "", "census_table") for c, qid, q, n in fixed]
    for i, ch in enumerate(meta):
        lab = res.get(i)
        if not lab or len(lab) != len(ch): lab = [{"s": [], "c": ""}] * len(ch)
        for (c, qid, q), l in zip(ch, lab):
            ok = set(states(c)); s = [x for x in (l.get("s") or []) if isinstance(x, str)]; bad = [x for x in s if x not in ok]; s = [x for x in s if x in ok]
            o_rows.append((c, qid, q, ", ".join(s), len(s), str(l.get("c", "")), ("off_list:" + ";".join(bad)) if bad else "", "sol_multi"))
    d = pd.DataFrame(o_rows, columns=["country", "query_id", "geocode_query", "states", "n_states", "conf", "note", "source"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(d):,} strings: with list {(d.n_states > 0).sum():,}, empty {(d.n_states == 0).sum():,}; conf {d.groupby('conf').size().to_dict()}; list length median {d[d.n_states>0].n_states.median()}")
if __name__ == "__main__": main()
