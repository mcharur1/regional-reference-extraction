"""
src/production/geocode/sol_ctx.py -- second pass for strings where the first Sol pass (sol_hq.py) gave no state although it was unsure (conf L/M) or failed (ERR):
the model now sees up to 3 passages from the speeches (+-70 words, one per speech) where the phrase was extracted.  Only the text of the speeches is used (never the speaker or the constituency).
  python src/production/geocode/sol_ctx.py prompts --country usa [--limit 300] [--batch submit]     dry run: counts, tokens, cost estimate;  --limit N = random pilot of N strings
  python src/production/geocode/sol_ctx.py collect --country usa [--limit 300]                      -> runs/sol_ctx_<country>[_pilot].csv
Batches are cut into files of at most 40,000 requests (OpenAI limit 50,000). Needs OPENAI_API_KEY_JUDGE / OPENAI_MODEL_JUDGE in .env.
"""
import os, json, argparse
import pandas as pd
from dotenv import load_dotenv
import amb_judge as AJ
from sol_hq import states
from prepare_geocode import RUNS
load_dotenv(); CH = 8000
PROMPT = """You are given up to {k} passages from the national parliament of {country}. In each, the same phrase {phrase!r} was extracted as a reference (C_1 = a claim about a regional place, C_2 = an institution that is not the national government).

{passages}

Question: in which first-level administrative unit of {country} is this phrase located - the place it denotes, or where the organisation is based? Answer ONLY if the passages or well-known facts make it clear and it is the same unit in all passages. If it is in several units, is not in {country}, is not a place or organisation, or you are not sure, answer "". Never guess.
Answer with exactly one of these names (copy the spelling) or "": {sts}.
Return JSON only: {{"s":"<unit or empty>","c":"H|M|L"}}"""

def targets(c, scope="amb"):
    if scope in ("fill", "verify"):   # fill: places still empty after Google + Sol (Google flagged);  verify: places whose State came from Google or the place pass (checked without showing the answer)
        d = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        d = d[(d.status == "no_state") & d.detail.str.contains("google flagged")] if scope == "fill" else d[(d.status == "resolved") & d.state_method.isin(["google", "sol_place"])]
        d = d[d.send_id != ""]; d = d.assign(conf="")
        return d[["send_id", "geocode_query", "conf"]].drop_duplicates("send_id")
    s = pd.concat([pd.read_csv(RUNS / f"sol_hq_{t}.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig") for t in ("institutions", "amb_tail")])
    s = s[(s.country == c) & (s.state_sol == "") & (s.conf.isin(["L", "M", ""]))]
    return s[["send_id", "geocode_query", "conf"]].drop_duplicates("send_id")

def build(c, a):
    t = targets(c, a.scope)
    if a.limit: t = t.sample(min(a.limit, len(t)), random_state=5)
    m = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_mapping_v2.csv", dtype=str, keep_default_na=False, usecols=["send_id", "query_id"])
    qids = m[m.send_id.isin(set(t.send_id))].groupby("send_id").query_id.apply(set).to_dict()
    rm = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_reference_map.csv", dtype=str, keep_default_na=False, usecols=["speech_id", "category", "extracted_text", "query_id"])
    q2s = {q: s for s, qs in qids.items() for q in qs}; rm = rm[rm.query_id.isin(q2s)]; rm["send_id"] = rm.query_id.map(q2s)
    pick = {}
    for sid, g in rm.groupby("send_id"):
        g = g.drop_duplicates("speech_id").sample(frac=1, random_state=42).head(3); pick[sid] = [(r.speech_id, r.extracted_text) for r in g.itertuples()]
    need = {x for v in pick.values() for x, _ in v}; txt = {}
    for f in AJ.corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        sel = cor.k.isin(need); txt.update(zip(cor.k[sel], cor.text[sel])); del cor
    reqs = []
    for r in t.itertuples():
        ps = []
        for sid_sp, et in pick.get(r.send_id, []):
            w = AJ.window(txt.get(sid_sp, ""), et) or AJ.window(txt.get(sid_sp, ""), r.geocode_query)
            if w: ps.append(f'{len(ps)+1}. "...{w}..."')
        if ps: reqs.append((r.send_id, r.geocode_query, PROMPT.format(k=len(ps), country=AJ.NAME[c], phrase=r.geocode_query, passages="\n\n".join(ps), sts="; ".join(states(c)))))
    tin = sum(len(x[2]) for x in reqs) / 4
    print(f"{c}: {len(t):,} strings to retry, {len(reqs):,} with passages found, ~{tin/1e6:.1f}M input tokens; est. batch cost ~${(tin*2 + len(reqs)*30*10)/1e6*0.5:,.0f} (estimate, before reasoning tokens)")
    return reqs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country", required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--effort", default="low"); ap.add_argument("--suffix", default=""); ap.add_argument("--resume", action="store_true"); ap.add_argument("--scope", default="amb", choices=["amb", "fill", "verify"]); ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(); c = a.country; a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); tag = c + ("_pilot" if a.limit else "") + ("" if a.scope == "amb" else "_" + a.scope) + a.suffix
    bj, meta_p, out = RUNS / f"sol_ctx_{tag}_batches.json", RUNS / f"sol_ctx_{tag}_meta.json", RUNS / f"sol_ctx_{tag}.csv"
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
    if a.cmd == "prompts":
        reqs = build(c, a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        ids = json.load(open(bj)) if (a.resume and bj.exists()) else []; meta = json.load(open(meta_p)) if (a.resume and meta_p.exists()) else {}
        start = len(ids)
        for k in range(start * CH, len(reqs), CH):
            part = reqs[k:k + CH]; p = RUNS / f"sol_ctx_{tag}_in{k // CH}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for i, (sid, q, pr) in enumerate(part):
                    cid = f"{k // CH}_{i}"; meta[cid] = (sid, q)
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort,
                            "messages": [{"role": "user", "content": pr}], "response_format": {"type": "json_object"}}}) + "\n")
            try:
                b = cl.batches.create(input_file_id=cl.files.create(file=open(p, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
            except Exception as e:
                print(f"STOPPED at part {k // CH} ({len(ids)} parts already submitted and saved): {str(e)[:300]}\nRun the same command again with --resume to continue."); break
            ids.append(b.id); json.dump(ids, open(bj, "w")); json.dump(meta, open(meta_p, "w"))
            print(f"Submitted batch {b.id} ({len(part):,} requests), part {k // CH + 1} of {-(-len(reqs) // CH)}")
        return
    ids = json.load(open(bj)); meta = json.load(open(meta_p)); rows = []; tin = tout = 0; ok_list = set(states(c))
    for bid in ids:
        b = cl.batches.retrieve(bid); print(f"batch {bid}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line); sid, q = meta[o["custom_id"]]
            try:
                body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
                j = json.loads(body["choices"][0]["message"]["content"]); s = str(j.get("s", "") or "").strip(); cf = str(j.get("c", ""))
            except Exception: s, cf = "ERR", ""
            rows.append((c, sid, q, s if s in ok_list else "", cf, "" if (s == "" or s in ok_list) else "off_list:" + s))
    d = pd.DataFrame(rows, columns=["country", "send_id", "geocode_query", "state_ctx", "conf", "note"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*a.price_in + tout*a.price_out)/1e6*0.5:,.2f}")
    print(f"{len(d):,} strings: with state {(d.state_ctx != '').sum():,}, empty {(d.state_ctx == '').sum():,}; conf {d.groupby('conf').size().to_dict()}")
    if a.limit and not a.suffix:
        x = d[d.state_ctx != ""].sample(min(30, (d.state_ctx != "").sum()), random_state=1).assign(OK_or_correction="", Note=""); x.to_excel(RUNS / f"sol_ctx_{tag}_check.xlsx", index=False); print(f"check sheet: {len(x)} rows -> runs/sol_ctx_{tag}_check.xlsx")
if __name__ == "__main__": main()
