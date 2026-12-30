"""
src/production/geocode/sol_ctx_mention.py -- per-mention reading of the strings the full read could not settle (decision == not_settled in runs/sol_ctx_<c>_full.csv;
for che: check == unconfirmed in sol_ctx_che_verify_full.csv).  Sol reads the ONE passage (+-70 words) around each reference and gives that reference its own State
(same prompt as sol_ctx.py, plus a one-sentence "why").  Only the speech text is used (never the speaker or the constituency).  Always sent as an OpenAI BATCH.
  python src/production/geocode/sol_ctx_mention.py prompts --pilot 300 --effort low  [--batch submit]   dry run (counts, estimate);  --batch submit sends it
  python src/production/geocode/sol_ctx_mention.py collect --pilot 300 --effort low                     -> runs/sol_ctx_mention_pilot_<effort>.csv + 50-row check sheet
  python src/production/geocode/sol_ctx_mention.py prompts --effort low [--batch submit]                full run: every reference of every unsettled string (all countries with a full-read result)
  python src/production/geocode/sol_ctx_mention.py collect --effort low
"""
import os, json, argparse
import pandas as pd
from dotenv import load_dotenv
import amb_judge as AJ
from sol_hq import states
from sol_ctx import PROMPT
from prepare_geocode import RUNS
load_dotenv(); CH = 20000
OLD = 'Return JSON only: {"s":"<unit or empty>","c":"H|M|L"}'
NEW = ('If the evidence for the unit is who the SPEAKER is (the speaker’s own/home state, district, region, riding or constituency, the unit the speaker represents, or a roll-call or introduction naming the speaker’s State), set "basis" to "speaker_own", even if the passage also names the unit.\n'
       'Return JSON only: {"s":"<unit or empty>","c":"H|M|L","basis":"passage|knowledge|speaker_own","why":"<one short sentence: what decided it, or why you left it empty>"}\n'
       '(basis: passage = the passage itself names or locates the place; knowledge = you know where the place is; speaker_own = the answer depends on who the speaker is or what they represent)')
import re
SPK = re.compile(r"speaker|home (state|district|region|province)|represents|roll call|(his|her|their|my|our) (own )?(riding|district|constituency|state|province|region)", re.I)   # backup check on Sol's own reason
COUNTRIES = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]

SET = "unsettled"   # "unsettled" = strings the full read could not settle;  "replaced" = strings where the full read CHANGED the old State (each new State is re-read per mention to confirm it)
def unsettled(c):
    p = RUNS / ("sol_ctx_che_verify_full.csv" if c == "che" else f"sol_ctx_{c}_full.csv")
    if not p.exists(): return None
    d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if SET == "replaced": return d[d.check == "full_read_replaced"]
    return d[d.check == "unconfirmed"] if c == "che" else d[d.decision == "not_settled"]

def build(a):
    reqs = []; cs = [c for c in COUNTRIES if unsettled(c) is not None]; print("countries with a full-read result:", cs)
    for c in cs:
        u = unsettled(c); sc = RUNS / f"{c}_geocode"
        st = pd.read_csv(sc / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").drop_duplicates("send_id").set_index("send_id")
        m = pd.read_csv(sc / f"{c}_geocode_mapping_v2.csv", dtype=str, keep_default_na=False, usecols=["send_id", "query_id"]); m = m[m.send_id.isin(set(u.send_id))]
        rm = pd.read_csv(sc / f"{c}_geocode_reference_map.csv", dtype=str, keep_default_na=False, usecols=["speech_id", "reference_id", "extracted_text", "query_id"]).merge(m, on="query_id")
        if a.pilot: rm = rm.sample(frac=1, random_state=11).head(a.pilot // len(cs))
        need = set(rm.speech_id); txt = {}
        for f in AJ.corpus_files(c):
            cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str); sel = cor.k.isin(need); txt.update(zip(cor.k[sel], cor.text[sel])); del cor
        name = u.set_index("send_id").geocode_query; ok = set(states(c)); sts = "; ".join(states(c)); n0 = len(reqs)
        for r in rm.itertuples():
            w = AJ.window(txt.get(r.speech_id, ""), r.extracted_text) or AJ.window(txt.get(r.speech_id, ""), name[r.send_id])
            if w: reqs.append((c, r.send_id, name[r.send_id], r.speech_id, r.reference_id, st.State.get(r.send_id, ""), w, PROMPT.format(k=1, country=AJ.NAME[c], phrase=name[r.send_id], passages=f'1. "...{w}..."', sts=sts).replace(OLD, NEW)))
        print(f"{c}: {len(rm):,} references, {len(reqs) - n0:,} with a passage", flush=True)
    tin = sum(len(x[7]) for x in reqs) / 4
    print(f"{len(reqs):,} requests, ~{tin/1e6:.1f}M input tokens; est. batch cost ~${(tin*2 + len(reqs)*(40 if a.effort == 'low' else 300)*10)/1e6*0.5:,.0f} (estimate)")
    return reqs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--pilot", type=int, default=0, help="total references for a pilot (0 = full run)")
    ap.add_argument("--effort", default="low", choices=["low", "medium"]); ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--set", default="unsettled", choices=["unsettled", "replaced"])
    ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); globals()["SET"] = a.set; tag = ("replaced_" if a.set == "replaced" else "") + ("pilot_" if a.pilot else "") + a.effort
    bj, meta_p, out = RUNS / f"sol_ctx_mention_{tag}_batches.json", RUNS / f"sol_ctx_mention_{tag}_meta.json", RUNS / f"sol_ctx_mention_{tag}.csv"
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
    if a.cmd == "prompts":
        reqs = build(a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        ids = json.load(open(bj)) if (a.resume and bj.exists()) else []; meta = json.load(open(meta_p)) if (a.resume and meta_p.exists()) else {}
        for k in range(len(ids) * CH, len(reqs), CH):
            part = reqs[k:k + CH]; p = RUNS / f"sol_ctx_mention_{tag}_in{k // CH}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for i, x in enumerate(part):
                    cid = f"{k // CH}_{i}"; meta[cid] = x[:7]
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort,
                            "messages": [{"role": "user", "content": x[7]}], "response_format": {"type": "json_object"}}}) + "\n")
            try: b = cl.batches.create(input_file_id=cl.files.create(file=open(p, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
            except Exception as e: print(f"STOPPED at part {k // CH} ({len(ids)} parts already submitted and saved): {str(e)[:300]}\nRun the same command again with --resume to continue."); break
            ids.append(b.id); json.dump(ids, open(bj, "w")); json.dump(meta, open(meta_p, "w")); print(f"Submitted batch {b.id} ({len(part):,} requests), part {k // CH + 1} of {-(-len(reqs) // CH)}")
        return
    ids = json.load(open(bj)); meta = json.load(open(meta_p)); rows = []; tin = tout = 0; oks = {c: set(states(c)) for c in COUNTRIES}
    for bid in ids:
        b = cl.batches.retrieve(bid); print(f"batch {bid}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line); c, sid, q, sp, ref, old, w = meta[o["custom_id"]]
            try:
                body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
                j = json.loads(body["choices"][0]["message"]["content"]); s = str(j.get("s", "") or "").strip(); cf = str(j.get("c", "")); why = str(j.get("why", "")); bas = str(j.get("basis", ""))
            except Exception: s, cf, why, bas = "ERR", "", "", ""
            rows.append((c, sid, q, sp, ref, old, s if s in oks[c] else "", cf, bas, why, w))
    d = pd.DataFrame(rows, columns=["country", "send_id", "string", "speech_id", "reference_id", "state_old", "state_mention", "conf", "basis", "why", "passage"]); d["speaker_flag"] = (d.basis == "speaker_own") | d.why.str.contains(SPK); d.to_csv(out, index=False, encoding="utf-8-sig")
    ans = d[(d.state_mention != "") & (d.conf == "H") & ~d.speaker_flag]   # answers that depend on who the speaker is are excluded (column speaker_flag = basis speaker_own OR the reason mentions the speaker)
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*a.price_in + tout*a.price_out)/1e6*0.5:,.2f}")
    print(f"{len(d):,} mentions read: answered at H {len(ans):,} ({len(ans)/len(d):.0%}); same as old {int((ans.state_mention == ans.state_old).sum()):,}, different {int((ans.state_mention != ans.state_old).sum()):,}; blank {int((d.state_mention == '').sum()):,}; flagged speaker (excluded) {int((d.speaker_flag & (d.state_mention != '')).sum()):,}")
    if a.pilot:
        x = ans.sample(min(50, len(ans)), random_state=2)[["country", "string", "state_old", "state_mention", "basis", "speaker_flag", "why", "passage"]].assign(OK_or_correction="", Note="")
        x.to_excel(RUNS / f"sol_ctx_mention_{tag}_check.xlsx", index=False); print(f"check sheet: {len(x)} rows -> runs/sol_ctx_mention_{tag}_check.xlsx")
if __name__ == "__main__": main()
