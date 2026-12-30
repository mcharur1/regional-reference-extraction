"""
src/production/geocode/sol_hq_year.py -- did an institution's headquarters change State during the years of the corpus?
For institution strings whose State came from headquarters (state_method == sol_hq in <c>_string_state_v2.csv) Sol is told today's State and the corpus years and answers:
moved true/false/unsure, and the periods (State, from, to) when it moved.  Always an OpenAI BATCH.
  python src/production/geocode/sol_hq_year.py prompts --pilot 200 [--batch submit]    pilot: strings drawn in proportion to their number of references (dry run without --batch submit)
  python src/production/geocode/sol_hq_year.py collect --pilot 200                      -> runs/sol_hq_year_pilot.csv + 50-row check sheet (the 25 largest moved cases + 25 random ones)
  (full run: omit --pilot)
"""
import os, json, argparse
import numpy as np, pandas as pd
from dotenv import load_dotenv
import amb_judge as AJ
from sol_hq import states
from prepare_geocode import RUNS
load_dotenv()
COUNTRIES = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]
PROMPT = """Institution: {name!r}, named in speeches of the national parliament of {country} between {y0} and {y1}.
Today its headquarters are in {today} (a first-level administrative unit of {country}).
Question: was its headquarters in a DIFFERENT first-level unit of {country} at any time between {y0} and {y1}? Answer true only if you are sure of the move and of the years. If the institution did not move, answer false. If you are not sure, answer "unsure".
Allowed units (copy the spelling): {sts}.
Return JSON only: {{"moved":"true|false|unsure","periods":[{{"s":"<unit>","from":<year>,"to":<year>}}],"c":"H|M|L","why":"<one short sentence>"}}
"periods" lists where the headquarters were during {y0}-{y1}, in order, each with the first and last year (empty list unless moved is true)."""

def years(c):   # first and last year of the speeches, from the final reference file (column date, "YYYY-MM-DD"); None when the country has no real dates (tur: all 1970-01-01)
    y = pd.to_numeric(pd.read_parquet(AJ.W / f"{c}.parquet", columns=["date"]).date.astype(str).str[:4], errors="coerce"); y = y[(y > 1900) & (y < 2027) & (y != 1970)]
    return (int(y.min()), int(y.max())) if len(y) else None

def build(a):
    reqs = []
    for c in COUNTRIES:
        d = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        d = d[(d.state_method == "sol_hq") & (d.State != "") & ~d.State.str.contains(",")].drop_duplicates("send_id"); d["n"] = d.n_references.astype(int)
        if a.pilot: d = d.assign(_k=np.random.default_rng(3).random(len(d)) ** (1.0 / d.n.clip(lower=1))).nlargest(min(a.pilot // 7, len(d)), "_k")   # weighted sample without replacement (probability ~ number of references)
        yy = years(c)
        if yy is None: print(f"{c}: no real speech dates, skipped (keeps today's headquarters)"); continue
        y0, y1 = yy; sts = "; ".join(states(c)); print(f"{c}: {len(d):,} institution strings, corpus years {y0}-{y1}", flush=True)
        for r in d.itertuples(): reqs.append((c, r.send_id, r.geocode_query, r.State, r.n, y0, y1, PROMPT.format(name=r.geocode_query, country=AJ.NAME[c], y0=y0, y1=y1, today=r.State, sts=sts)))
    tin = sum(len(x[7]) for x in reqs) / 4; print(f"{len(reqs):,} requests, ~{tin/1e6:.2f}M input tokens; est. batch cost ~${(tin*2 + len(reqs)*80*10)/1e6*0.5:,.2f} (estimate)"); return reqs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--pilot", type=int, default=0); ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--effort", default="low"); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); tag = ("pilot" if a.pilot else "full")
    bj, meta_p, out = RUNS / f"sol_hq_year_{tag}_batches.json", RUNS / f"sol_hq_year_{tag}_meta.json", RUNS / f"sol_hq_year_{tag}.csv"
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
    if a.cmd == "prompts":
        reqs = build(a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        ids, meta, CH = [], {}, 20000
        for k in range(0, len(reqs), CH):
            part = reqs[k:k + CH]; p = RUNS / f"sol_hq_year_{tag}_in{k // CH}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for i, x in enumerate(part):
                    cid = f"{k // CH}_{i}"; meta[cid] = x[:7]
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort, "messages": [{"role": "user", "content": x[7]}], "response_format": {"type": "json_object"}}}) + "\n")
            b = cl.batches.create(input_file_id=cl.files.create(file=open(p, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
            ids.append(b.id); json.dump(ids, open(bj, "w")); json.dump(meta, open(meta_p, "w")); print(f"Submitted batch {b.id} ({len(part):,} requests)")
        return
    ids = json.load(open(bj)); meta = json.load(open(meta_p)); rows = []; tin = tout = 0
    for bid in ids:
        b = cl.batches.retrieve(bid); print(f"batch {bid}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line); c, sid, q, today, n, y0, y1 = meta[o["custom_id"]]
            try:
                body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
                j = json.loads(body["choices"][0]["message"]["content"]); mv = str(j.get("moved", "")).lower(); per = json.dumps(j.get("periods", []), ensure_ascii=False); cf = str(j.get("c", "")); why = str(j.get("why", ""))
            except Exception: mv, per, cf, why = "ERR", "", "", ""
            rows.append((c, sid, q, today, n, y0, y1, mv, cf, per, why))
    d = pd.DataFrame(rows, columns=["country", "send_id", "string", "state_today", "n_references", "y0", "y1", "moved", "conf", "periods", "why"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    mv = d[(d.moved == "true") & (d.conf == "H")]
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*2 + tout*10)/1e6*0.5:,.2f}")
    print(f"{len(d)} institution strings: {d.moved.value_counts().to_dict()}; moved at H: {len(mv)} strings = {mv.n_references.sum()/d.n_references.sum():.1%} of the sampled references")
    mv = mv.assign(n=mv.n_references.astype(int)).sort_values("n", ascending=False); x = pd.concat([mv.head(25), mv.iloc[25:].sample(min(25, max(len(mv) - 25, 0)), random_state=1)])[["country", "string", "state_today", "periods", "why", "n_references"]].assign(OK_or_correction="", Note=""); x.to_excel(RUNS / f"sol_hq_year_{tag}_check.xlsx", index=False); print(f"check sheet: {len(x)} rows -> runs/sol_hq_year_{tag}_check.xlsx")
if __name__ == "__main__": main()
