"""
src/production/geocode/sol_hq.py -- headquarters state for institutions (and other strings Google cannot place), by the OpenAI judge model, via the Batch API (half price).
Rule (codebook, 28 Dec): an institution of the speech country with ONE clear headquarters that is easily found -> that state/province/canton; no single HQ or not sure -> "" (never guessed).
The model must answer from the list of valid state names of the country (so the column is consistent with the rest).
  python src/production/geocode/sol_hq.py prompts --scope pilot [--batch submit]       dry run: tokens + cost estimate;  --batch submit sends it
  python src/production/geocode/sol_hq.py collect --scope pilot                         when the batch is finished: writes runs/sol_hq_pilot.csv (+ hand-check sheet sol_hq_pilot_check.xlsx)
  --scope institutions|amb_tail --country c    the full runs (qtype I / qtype '') ;  Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env (never printed).
"""
import os, json, argparse, sys
import pandas as pd
from dotenv import load_dotenv
from prepare_geocode import RUNS
import geocode_gazetteer as G, geocode_gazetteer_local as L
load_dotenv()
CN = {"aus": "Australia", "can": "Canada", "che": "Switzerland", "esp": "Spain", "mex": "Mexico", "por": "Portugal", "tur": "Turkey", "usa": "the United States"}
def states(c): return list(L.STATES_LOCAL[c].keys()) if c in L.STATES_LOCAL else list(G.STATES[c].keys()) + (["Georgia"] if c == "usa" else [])   # US Georgia is missing from the gazetteer on purpose (alias clash with the country)
PER = 20
def prompt_place(c, items):
    return (f"You are given {len(items)} place names or places-with-context mentioned in {CN[c]}'s national parliament (exactly as extracted; may be in the local language, an adjective or a fragment).\n"
            f"For each, give the first-level administrative unit of {CN[c]} where the place is. If the place exists in several units and nothing in the string tells which, is not in {CN[c]}, or you are not sure, answer \"\". Never guess.\n"
            f"Answer with exactly one of these names (copy the spelling) or \"\": {'; '.join(states(c))}.\n"
            'Return JSON only: {"items":[{"s":"<state or empty>","c":"H|M|L"}]} with one item per string, in the same order.\n\n'
            + "\n".join(f"{i+1}. {x}" for i, x in enumerate(items)))
def prompt(c, items):
    return (f"You are given {len(items)} names of organisations, institutions or other entities mentioned in {CN[c]}'s national parliament (the string is exactly as extracted; it may be an abbreviation, in the local language).\n"
            f"For each, give the first-level administrative unit of {CN[c]} where its headquarters (or its single seat) is, but ONLY if all of this holds: it is an organisation of {CN[c]} itself (not foreign or international), "
            "it has ONE clear headquarters that is easy to find, and you are confident. If it has no single seat (e.g. a loose movement, a generic term, an organisation with several equal seats), "
            "is foreign or supranational, or you do not know it, answer \"\". Never guess.\n"
            f"Answer with exactly one of these names (copy the spelling) or \"\": {'; '.join(states(c))}.\n"
            'Return JSON only: {"items":[{"s":"<state or empty>","c":"H|M|L"}]} with one item per string, in the same order (H = certain, M = fairly sure, L = unsure).\n\n'
            + "\n".join(f"{i+1}. {x}" for i, x in enumerate(items)))
def load(a):
    rows = []
    if a.scope == "pilot":
        p = pd.read_csv(RUNS / "pilot_all_countries.csv", dtype=str, keep_default_na=False); p = p[p.qtype != "P"]
        rows = [(r.country, r.send_id, r.geocode_query) for r in p.itertuples()]
    else:
        cs = [a.country] if a.country else list(CN)
        for c in cs:
            t = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_to_send_v2.csv", dtype=str, keep_default_na=False)
            if a.scope == "flagged_places":
                rp = RUNS / f"{c}_geocode" / f"{c}_geocode_results_v2.csv"; g = pd.read_csv(rp, dtype=str, keep_default_na=False, encoding="utf-8-sig").drop_duplicates("send_id").set_index("send_id")
                t = t[t.qtype == "P"]; t = t[t.send_id.map(lambda i: (i not in g.index) or (not g.loc[i].admin1) or (not set(filter(None, g.loc[i]["flags"].split("|"))) <= {"partial_match"}))]
            else: t = t[t.qtype == ("I" if a.scope == "institutions" else "")]
            rows += [(c, r.send_id, r.geocode_query) for r in t.itertuples()]
    return rows
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--scope", required=True, choices=["pilot", "institutions", "amb_tail", "flagged_places"]); ap.add_argument("--country")
    ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0); ap.add_argument("--effort", default="low")
    a = ap.parse_args(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); tag = a.scope + ("_" + a.country if a.country else "")
    inp, meta_p, bj, out = RUNS / f"sol_hq_{tag}_in.jsonl", RUNS / f"sol_hq_{tag}_meta.json", RUNS / f"sol_hq_{tag}_batch.json", RUNS / f"sol_hq_{tag}.csv"
    rows = load(a); reqs, ids = [], []
    for c in dict.fromkeys(r[0] for r in rows):
        rc = [r for r in rows if r[0] == c]
        for i in range(0, len(rc), PER): ch = rc[i:i + PER]; reqs.append((prompt_place if a.scope == "flagged_places" else prompt)(c, [x[2] for x in ch])); ids.append([(x[0], x[1], x[2]) for x in ch])
    if a.cmd == "prompts":
        tin = sum(len(r) for r in reqs) / 4; tout = len(rows) * 12 * 1.5
        print(f"{len(rows):,} strings, {len(reqs):,} requests, ~{tin/1e6:.2f}M input tokens, ~{tout/1e6:.2f}M output tokens (+ reasoning, unknown), model {a.model}; est. batch cost ~${(tin*a.price_in+tout*a.price_out)/1e6*0.5:,.0f} (estimate, half price)")
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
        with open(inp, "w", encoding="utf-8") as f:
            for i, r in enumerate(reqs):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort,
                        "messages": [{"role": "user", "content": r}], "response_format": {"type": "json_object"}}}) + "\n")
        json.dump(ids, open(meta_p, "w"))
        b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id, "model": a.model}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(reqs):,} requests)."); return
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
    print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
    if b.status != "completed": print("Not finished yet. Run this command again later."); return
    meta = json.load(open(meta_p)); res = {}; tin = tout = 0
    for line in cl.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        try:
            body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
            res[int(o["custom_id"])] = json.loads(body["choices"][0]["message"]["content"])["items"]
        except Exception: pass
    print(f"tokens used: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*a.price_in+tout*a.price_out)/1e6*0.5:,.2f} for {sum(len(x) for x in meta):,} strings")
    out_rows, bad = [], 0
    for i, ch in enumerate(meta):
        lab = res.get(i)
        if not lab or len(lab) != len(ch): lab = [{"s": "ERR", "c": ""}] * len(ch); bad += len(ch)
        for (c, sid, q), l in zip(ch, lab):
            s = str(l.get("s", "") or "").strip(); ok = s == "" or s in states(c)
            out_rows.append((c, sid, q, s if ok else "", str(l.get("c", "")), "" if ok else "off_list:" + s))
    d = pd.DataFrame(out_rows, columns=["country", "send_id", "geocode_query", "state_sol", "conf", "note"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(d):,} strings: with state {(d.state_sol != '').sum():,}, empty {(d.state_sol == '').sum():,}, ERR {bad}, off-list {(d.note != '').sum()}"); print(d.groupby("conf").size().to_dict())
    if a.scope == "pilot":
        p = pd.read_csv(RUNS / "pilot_all_countries.csv", dtype=str, keep_default_na=False)[["send_id", "formatted_address", "admin1", "flags", "qtype"]]
        x = d.merge(p, on="send_id", how="left").rename(columns={"admin1": "google_state", "formatted_address": "google_address"})
        chk = pd.concat([g.sample(min(len(g), 8), random_state=1) for _, g in x.groupby("country")]); chk["OK_or_correction"] = ""; chk["Note"] = ""
        chk.to_excel(RUNS / "sol_hq_pilot_check.xlsx", index=False); print(f"hand-check sheet: {len(chk)} rows -> runs/sol_hq_pilot_check.xlsx")
if __name__ == "__main__": main()
